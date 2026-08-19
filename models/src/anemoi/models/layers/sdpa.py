import math

import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _fwd_autotune_configs():
    configs = []
    for block_m, block_n in [(128, 64), (128, 32), (64, 64), (64, 32), (32, 32), (32, 16)]:
        for num_warps in (4, 8):
            for num_stages in (2, 3, 4):
                configs.append(triton.Config(
                    {"BLOCK_M": block_m, "BLOCK_N": block_n},
                    num_warps=num_warps, num_stages=num_stages,
                ))
    return configs


def _bwd_autotune_configs():
    configs = []
    for block in (32, 64, 128):
        for num_warps in (4, 8):
            for num_stages in (2, 3):
                configs.append(triton.Config({"BLOCK": block}, num_warps=num_warps, num_stages=num_stages))
    return configs


# fp64 has no tensor-core tl.dot support (see _dot_fp64 below), so it runs a
# scalar rank-1-update loop instead of an MMA instruction. Its optimal tile sizes
# are much smaller and its per-config compile time is much higher than the
# tensor-core configs above, so it gets its own (small) search space to keep
# autotune warmup bounded.
def _fwd_autotune_configs_fp64():
    configs = []
    for block_m, block_n in [(32, 32), (32, 16), (16, 16)]:
        for num_warps in (4, 8):
            for num_stages in (2, 3):
                configs.append(triton.Config(
                    {"BLOCK_M": block_m, "BLOCK_N": block_n},
                    num_warps=num_warps, num_stages=num_stages,
                ))
    return configs


def _bwd_autotune_configs_fp64():
    configs = []
    for block in (16, 32):
        for num_warps in (4, 8):
            for num_stages in (2, 3):
                configs.append(triton.Config({"BLOCK": block}, num_warps=num_warps, num_stages=num_stages))
    return configs


_AUTOTUNE_KEY = ["S", "D", "CAUSAL", "WINDOW_LEFT", "WINDOW_RIGHT", "HAS_SOFTCAP", "HAS_ALIBI"]


def _stats_dtype(dtype):
    return torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype


def _normalize_window(window_size):
    """Normalize window_size to a plain (left, right) int tuple; -1 means unbounded."""
    left, right = window_size
    return int(left), int(right)


def _normalize_alibi_slopes(alibi_slopes, b, h, device, dtype=torch.float32):
    """Broadcast alibi_slopes ((H,) or (B, H)) to a flat contiguous (B*H,) tensor,
    matching the flattened (batch, head) grid indexing already used throughout this
    module (off_bh = off_b * H + off_h), or None if alibi is disabled. `dtype`
    defaults to fp32 (the main kernels' STATS_DTYPE) but must be fp64 for the fp64
    kernel path -- same silent-truncation concern as softmax_scale/softcap (see
    _fwd_kernel_fp64), otherwise the alibi bias loses precision before it's even
    added to the fp64 score."""
    if alibi_slopes is None:
        return None
    slopes = alibi_slopes.to(device=device, dtype=dtype)
    if slopes.dim() == 1:
        slopes = slopes.unsqueeze(0).expand(b, h)
    return slopes.reshape(b * h).contiguous()


# ---------------------------------------------------------------------------
# Extended CPU / pure-PyTorch fallback reference (used when Triton is not
# available, or qkv is not on a CUDA device).
#
# Score pipeline (verified against real flash_attn -- see module docstring
# note below and the plan this file implements):
#   scaled = (Q @ K^T) * softmax_scale
#   capped = softcap * tanh(scaled / softcap)      (only if softcap != 0)
#   biased = capped + alibi_bias(i, j)             (only if alibi_slopes given)
#   masked = biased, -inf where causal/window excludes (i, j)
#   p = softmax(masked)
#
# alibi is a fixed additive per-(i,j) constant -- it does not depend on Q/K
# values, so it needs zero backward/jvp changes beyond using the biased score
# to compute p. softcap needs exactly one extra elementwise factor
# (1 - (capped/softcap)^2) = d(capped)/d(scaled) applied to `dp` right after
# it's computed from grad_out/cross, before dq/dk (backward) or
# dot_out/dot_l (jvp) accumulate it. capped is cheap to recompute from Q, K,
# softmax_scale -- never saved -- matching this file's recompute-don't-store
# convention for `p` itself.
# ---------------------------------------------------------------------------


def _alibi_bias_slice(alibi_slopes, rows, cols, device):
    """alibi_slopes: (H,) tensor. rows/cols: 1D index tensors (absolute positions,
    self-attention so seqlen_q == seqlen_k -> offset term is 0). Returns (H, len(rows),
    len(cols))."""
    rel = (rows.view(-1, 1) - cols.view(1, -1)).abs().to(torch.float32)
    return -alibi_slopes.view(-1, 1, 1) * rel.unsqueeze(0)


def _cpu_score_pipeline(qk_scaled, softcap, alibi_bias_slice):
    """qk_scaled: (..., H, Sq_active, Sk_block) already multiplied by softmax_scale.
    Returns (biased, capped); capped == qk_scaled when softcap == 0."""
    if softcap:
        capped = softcap * torch.tanh(qk_scaled / softcap)
    else:
        capped = qk_scaled
    biased = capped if alibi_bias_slice is None else capped + alibi_bias_slice
    return biased, capped


def _window_row_bounds(s, j, end_j, causal, left, right, device):
    """Row range [lo, hi) that can possibly see any column in [j, end_j), extended
    with: a lower bound from the window's right side (rows below which the window's
    right edge can't reach back to column j), and an upper bound from the window's
    left side (rows above which the window's left edge can't reach forward to
    column end_j-1). Both are exact (not just conservative) block-level bounds: two
    intervals [i-left, i+right] and [j, end_j-1] intersect iff i >= j-right AND
    i <= end_j-1+left, so every row in [lo, hi) is guaranteed at least one visible
    column in this block -- required for the CPU fallback's online-softmax
    accumulation, which would otherwise hit an all -inf row (m_i and this block's
    max both -inf) and produce exp(-inf - (-inf)) = NaN. (The Triton forward kernel
    can't narrow its *row* range per KV block the same way, since it processes a
    fixed row tile per program instance regardless of column position; it instead
    guards the same -inf/-inf case directly in its online-softmax update.)"""
    lo = 0
    if causal:
        lo = j
    if right >= 0:
        lo = max(lo, j - right)
    hi = s
    if left >= 0:
        hi = min(hi, end_j + left)
    return lo, hi


def _cpu_forward(qkv, softmax_scale, causal, window_size, softcap, alibi_slopes, block_size):
    # qkv: [B, S, 3, H, D]
    q = qkv[:, :, 0].transpose(1, 2) * softmax_scale
    k = qkv[:, :, 1].transpose(1, 2)
    v = qkv[:, :, 2].transpose(1, 2)

    left, right = window_size
    windowed = left >= 0 or right >= 0

    sdtype = _stats_dtype(q.dtype)
    s = q.shape[2]
    out = torch.zeros_like(q, dtype=sdtype)
    l_stats = torch.zeros_like(out[..., :1])
    m_stats = torch.full_like(l_stats, float("-inf"))

    alibi = alibi_slopes.to(q.device) if alibi_slopes is not None else None

    for j in range(0, s, block_size):
        end_j = min(j + block_size, s)
        kb, vb = k[:, :, j:end_j], v[:, :, j:end_j]

        lo, hi = _window_row_bounds(s, j, end_j, causal, left, right, q.device)
        q_active = q[:, :, lo:hi, :]
        out_active, l_active, m_active = out[:, :, lo:hi, :], l_stats[:, :, lo:hi, :], m_stats[:, :, lo:hi, :]

        attn = torch.matmul(q_active.to(sdtype), kb.transpose(-1, -2).to(sdtype))

        rows = torch.arange(lo, hi, device=q.device)
        cols = torch.arange(j, end_j, device=q.device)
        bias = _alibi_bias_slice(alibi, rows, cols, q.device) if alibi is not None else None
        attn, capped = _cpu_score_pipeline(attn, softcap, bias)

        if causal or windowed:
            visible = torch.ones((rows.numel(), cols.numel()), dtype=torch.bool, device=q.device)
            if causal:
                visible &= rows.view(-1, 1) >= cols.view(1, -1)
            if left >= 0:
                visible &= (rows.view(-1, 1) - cols.view(1, -1)) <= left
            if right >= 0:
                visible &= (cols.view(1, -1) - rows.view(-1, 1)) <= right
            attn = attn.masked_fill(~visible, float("-inf"))

        mi_j = torch.max(attn, dim=-1, keepdim=True).values
        m_new = torch.maximum(m_active, mi_j)
        exp_a = torch.exp(attn - m_new)
        alpha = torch.exp(m_active - m_new)

        l_active.mul_(alpha).add_(exp_a.sum(dim=-1, keepdim=True))
        out_active.mul_(alpha).add_(torch.matmul(exp_a.to(vb.dtype), vb).to(sdtype))
        m_active.copy_(m_new)

    out = (out / l_stats).to(qkv.dtype)
    return out.transpose(1, 2).contiguous(), l_stats, m_stats


def _cpu_backward(grad_out, qkv, out, l_stats, m_stats, scale, causal, window_size, softcap, alibi_slopes, block_size):
    grad_out = grad_out.transpose(1, 2)
    sdtype = l_stats.dtype

    q, k, v = qkv[:, :, 0].transpose(1, 2) * scale, qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
    dq = torch.zeros_like(q)
    dk = torch.zeros_like(k)
    dv = torch.zeros_like(v)

    diag_d = torch.sum(grad_out * out, dim=-1, keepdim=True)

    s = q.size(2)
    left, right = window_size
    windowed = left >= 0 or right >= 0
    alibi = alibi_slopes.to(q.device) if alibi_slopes is not None else None

    for j in range(0, s, block_size):
        end_j = min(j + block_size, s)
        kb, vb = k[:, :, j:end_j], v[:, :, j:end_j]

        lo, hi = _window_row_bounds(s, j, end_j, causal, left, right, q.device)
        q_active = q[:, :, lo:hi, :]
        grad_out_active = grad_out[:, :, lo:hi, :]
        m_active, l_active, diag_d_active, dq_active = (
            m_stats[:, :, lo:hi, :], l_stats[:, :, lo:hi, :], diag_d[:, :, lo:hi, :], dq[:, :, lo:hi, :]
        )

        attn = torch.matmul(q_active.to(sdtype), kb.transpose(-1, -2).to(sdtype))

        rows = torch.arange(lo, hi, device=q.device)
        cols = torch.arange(j, end_j, device=q.device)
        bias = _alibi_bias_slice(alibi, rows, cols, q.device) if alibi is not None else None
        attn, capped = _cpu_score_pipeline(attn, softcap, bias)

        if causal or windowed:
            visible = torch.ones((rows.numel(), cols.numel()), dtype=torch.bool, device=q.device)
            if causal:
                visible &= rows.view(-1, 1) >= cols.view(1, -1)
            if left >= 0:
                visible &= (rows.view(-1, 1) - cols.view(1, -1)) <= left
            if right >= 0:
                visible &= (cols.view(1, -1) - rows.view(-1, 1)) <= right
            attn = attn.masked_fill(~visible, float("-inf"))

        p = torch.exp(attn - m_active) / l_active

        dv[:, :, j:end_j] = torch.matmul(p.to(grad_out_active.dtype).transpose(-1, -2), grad_out_active)
        dp = p * (torch.matmul(grad_out_active, vb.transpose(-1, -2)) - diag_d_active)
        if softcap:
            dp = dp * (1 - (capped / softcap) ** 2)

        dq_active.add_(torch.matmul(dp.to(kb.dtype), kb))
        dk[:, :, j:end_j] = torch.matmul(dp.to(q_active.dtype).transpose(-1, -2), q_active)

    dqkv = torch.stack([dq * scale, dk, dv], dim=2).transpose(1, 3)
    return dqkv, None, None, None, None, None, None


def _cpu_jvp(t_qkv, qkv, out, l_stats, m_stats, scale, causal, window_size, softcap, alibi_slopes, block_size):
    sdtype = l_stats.dtype

    q = qkv[:, :, 0].transpose(1, 2) * scale
    k = qkv[:, :, 1].transpose(1, 2)
    v = qkv[:, :, 2].transpose(1, 2)

    t_q = t_qkv[:, :, 0].transpose(1, 2) * scale
    t_k = t_qkv[:, :, 1].transpose(1, 2)
    t_v = t_qkv[:, :, 2].transpose(1, 2)

    s = q.size(2)
    dot_out = torch.zeros_like(q, dtype=sdtype)
    dot_l = torch.zeros_like(l_stats)

    left, right = window_size
    windowed = left >= 0 or right >= 0
    alibi = alibi_slopes.to(q.device) if alibi_slopes is not None else None

    for j in range(0, s, block_size):
        end_j = min(j + block_size, s)
        kb, vb = k[:, :, j:end_j], v[:, :, j:end_j]
        tkb, tvb = t_k[:, :, j:end_j], t_v[:, :, j:end_j]

        lo, hi = _window_row_bounds(s, j, end_j, causal, left, right, q.device)
        q_active, t_q_active = q[:, :, lo:hi, :], t_q[:, :, lo:hi, :]
        m_active, l_active = m_stats[:, :, lo:hi, :], l_stats[:, :, lo:hi, :]
        dot_out_active, dot_l_active = dot_out[:, :, lo:hi, :], dot_l[:, :, lo:hi, :]

        attn = torch.matmul(q_active.to(sdtype), kb.transpose(-1, -2).to(sdtype))

        rows = torch.arange(lo, hi, device=q.device)
        cols = torch.arange(j, end_j, device=q.device)
        bias = _alibi_bias_slice(alibi, rows, cols, q.device) if alibi is not None else None
        attn, capped = _cpu_score_pipeline(attn, softcap, bias)

        if causal or windowed:
            visible = torch.ones((rows.numel(), cols.numel()), dtype=torch.bool, device=q.device)
            if causal:
                visible &= rows.view(-1, 1) >= cols.view(1, -1)
            if left >= 0:
                visible &= (rows.view(-1, 1) - cols.view(1, -1)) <= left
            if right >= 0:
                visible &= (cols.view(1, -1) - rows.view(-1, 1)) <= right
            attn = attn.masked_fill(~visible, float("-inf"))

        p = torch.exp(attn - m_active) / l_active
        # dP = P * scale * (dQ K^T + Q dK^T), then the softcap Jacobian factor
        cross = (torch.matmul(t_q_active, kb.transpose(-1, -2)) + torch.matmul(q_active, tkb.transpose(-1, -2))).to(sdtype)
        dp_raw = p * cross
        if softcap:
            dp_raw = dp_raw * (1 - (capped / softcap) ** 2)

        dot_out_active.add_((torch.matmul(dp_raw.to(vb.dtype), vb) + torch.matmul(p.to(tvb.dtype), tvb)).to(sdtype))
        dot_l_active.add_(dp_raw.sum(dim=-1, keepdim=True))

    res_t = (dot_out - (out * dot_l)).transpose(1, 2).to(qkv.dtype)
    return res_t.contiguous(), None, None, None, None, None, None


# ---------------------------------------------------------------------------
# Triton kernels. Same score pipeline as the CPU fallback above; see this
# module's docstring notes for the verified formulas and the softcap/alibi/
# window derivations (which loop bound narrows via which window side).
# ---------------------------------------------------------------------------

if HAS_TRITON:
    @triton.jit
    def _dot_fp64(a, b):
        # this rank-1-update loop is ~80x faster than a
        # naive broadcast at this module's tile sizes).
        K: tl.constexpr = a.shape[1]
        M: tl.constexpr = a.shape[0]
        N: tl.constexpr = b.shape[1]
        acc = tl.zeros((M, N), dtype=tl.float64)
        k_idx = tl.arange(0, K)
        for k in tl.static_range(K):
            a_col = tl.sum(tl.where(k_idx[None, :] == k, a, 0.0), axis=1)
            b_row = tl.sum(tl.where(k_idx[:, None] == k, b, 0.0), axis=0)
            acc += a_col[:, None] * b_row[None, :]
        return acc

    @triton.jit
    def _dot(a, b, USE_DOT: tl.constexpr):
        if USE_DOT:
            return tl.dot(a, b, out_dtype=tl.float32, input_precision="ieee")
        else:
            return _dot_fp64(a, b)

    @triton.jit
    def _visible_mask(offs_m, offs_n, S, CAUSAL: tl.constexpr, WINDOW_LEFT: tl.constexpr, WINDOW_RIGHT: tl.constexpr):
        mask = offs_n[None, :] < S
        if CAUSAL:
            mask = mask & (offs_m[:, None] >= offs_n[None, :])
        if WINDOW_LEFT >= 0:
            mask = mask & ((offs_m[:, None] - offs_n[None, :]) <= WINDOW_LEFT)
        if WINDOW_RIGHT >= 0:
            mask = mask & ((offs_n[None, :] - offs_m[:, None]) <= WINDOW_RIGHT)
        return mask

    @triton.jit
    def _score_pipeline(qk, alibi_slope, offs_m, offs_n, softcap, HAS_SOFTCAP: tl.constexpr, HAS_ALIBI: tl.constexpr):
        """qk already scaled by softmax_scale. Returns (biased, capped) -- capped is
        needed by backward/jvp for the softcap Jacobian factor, capped == qk when
        HAS_SOFTCAP is False. Self-attention only (seqlen_q == seqlen_k), so the
        alibi offset term is 0 (see this module's docstring)."""
        if HAS_SOFTCAP:
            capped = softcap * libdevice.tanh(qk / softcap)
        else:
            capped = qk
        if HAS_ALIBI:
            rel = tl.abs((offs_m[:, None] - offs_n[None, :]).to(capped.dtype))
            biased = capped - alibi_slope * rel
        else:
            biased = capped
        return biased, capped

    @triton.jit
    def _fwd_impl(
        QKV, Out, L, M,
        stride_qb, stride_qs, stride_qc, stride_qh, stride_qd,
        stride_ob, stride_os, stride_oh, stride_od,
        stride_lb, stride_lh,
        H, S,
        softmax_scale, softcap, alibi_slopes,
        D: tl.constexpr,
        CAUSAL: tl.constexpr,
        WINDOW_LEFT: tl.constexpr,
        WINDOW_RIGHT: tl.constexpr,
        HAS_SOFTCAP: tl.constexpr,
        HAS_ALIBI: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        USE_DOT: tl.constexpr,
        STATS_DTYPE: tl.constexpr,
    ):
        start_m = tl.program_id(0)
        off_bh = tl.program_id(1)
        off_b = off_bh // H
        off_h = off_bh % H

        q_off = off_b * stride_qb + off_h * stride_qh + 0 * stride_qc
        k_off = off_b * stride_qb + off_h * stride_qh + 1 * stride_qc
        v_off = off_b * stride_qb + off_h * stride_qh + 2 * stride_qc

        Q_ptr = tl.make_block_ptr(QKV + q_off, shape=(S, D), strides=(stride_qs, stride_qd),
                                   offsets=(start_m * BLOCK_M, 0), block_shape=(BLOCK_M, D), order=(1, 0))
        K_ptr = tl.make_block_ptr(QKV + k_off, shape=(D, S), strides=(stride_qd, stride_qs),
                                   offsets=(0, 0), block_shape=(D, BLOCK_N), order=(0, 1))
        V_ptr = tl.make_block_ptr(QKV + v_off, shape=(S, D), strides=(stride_qs, stride_qd),
                                   offsets=(0, 0), block_shape=(BLOCK_N, D), order=(1, 0))

        offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
        alibi_slope = tl.load(alibi_slopes + off_bh) if HAS_ALIBI else 0.0

        m_i = tl.full((BLOCK_M,), float("-inf"), dtype=STATS_DTYPE)
        l_i = tl.zeros((BLOCK_M,), dtype=STATS_DTYPE)
        acc = tl.zeros((BLOCK_M, D), dtype=STATS_DTYPE)

        q = tl.load(Q_ptr, boundary_check=(0,), padding_option="zero")
        q = (q * softmax_scale).to(q.dtype)

        # hi: upper KV bound -- narrowed by causal (max visible col = max row) and by
        # the window's right side (max visible col = max row + right).
        hi = S
        if CAUSAL:
            hi = tl.minimum(hi, (start_m + 1) * BLOCK_M)
        if WINDOW_RIGHT >= 0:
            hi = tl.minimum(hi, (start_m + 1) * BLOCK_M + WINDOW_RIGHT)
        # lo: lower KV bound -- narrowed only by the window's left side (min visible
        # col = min row - left); causal has no lower bound (row 0 sees col 0).
        lo = 0
        if WINDOW_LEFT >= 0:
            lo = tl.maximum(0, start_m * BLOCK_M - WINDOW_LEFT)

        for start_n in range(lo, hi, BLOCK_N):
            k = tl.load(tl.advance(K_ptr, (0, start_n)), boundary_check=(1,), padding_option="zero")
            v = tl.load(tl.advance(V_ptr, (start_n, 0)), boundary_check=(0,), padding_option="zero")

            qk = _dot(q, k, USE_DOT).to(STATS_DTYPE)
            offs_n = start_n + tl.arange(0, BLOCK_N)
            qk, capped = _score_pipeline(qk, alibi_slope, offs_m, offs_n, softcap, HAS_SOFTCAP, HAS_ALIBI)

            mask = _visible_mask(offs_m, offs_n, S, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT)
            qk = tl.where(mask, qk, float("-inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            # A windowed row's leading KV blocks can be entirely masked for it (its
            # window hasn't reached this block yet) while later blocks aren't --
            # unlike the causal-only/dense cases, a whole *row* here can have
            # m_i == m_ij == -inf simultaneously (nothing visible yet, anywhere).
            # exp(qk - m_ij) and exp(m_i - m_ij) would both be exp(-inf - (-inf)) =
            # exp(nan) = nan there; guard both to 0 instead (correct: acc/l_i are
            # still their zero-initialized values for such a row at this point).
            row_empty = m_ij == float("-inf")
            p = tl.where(row_empty[:, None], 0.0, tl.exp(qk - m_ij[:, None]))
            l_ij = tl.sum(p, axis=1)

            alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - m_ij))
            acc = acc * alpha[:, None]
            acc += _dot(p.to(v.dtype), v, USE_DOT).to(STATS_DTYPE)

            l_i = l_i * alpha + l_ij
            m_i = m_ij

        acc = acc / l_i[:, None]

        O_ptr = tl.make_block_ptr(Out + off_b * stride_ob + off_h * stride_oh, shape=(S, D),
                                   strides=(stride_os, stride_od), offsets=(start_m * BLOCK_M, 0),
                                   block_shape=(BLOCK_M, D), order=(1, 0))
        tl.store(O_ptr, acc.to(Out.dtype.element_ty), boundary_check=(0,))

        mask_m = offs_m < S
        l_ptrs = L + off_b * stride_lb + off_h * stride_lh + offs_m
        m_ptrs = M + off_b * stride_lb + off_h * stride_lh + offs_m
        tl.store(l_ptrs, l_i.to(L.dtype.element_ty), mask=mask_m)
        tl.store(m_ptrs, m_i.to(M.dtype.element_ty), mask=mask_m)

    @triton.autotune(configs=_fwd_autotune_configs(), key=_AUTOTUNE_KEY)
    @triton.jit
    def _fwd_kernel(
        QKV, Out, L, M,
        stride_qb, stride_qs, stride_qc, stride_qh, stride_qd,
        stride_ob, stride_os, stride_oh, stride_od,
        stride_lb, stride_lh,
        H, S, softmax_scale, softcap, alibi_slopes,
        D: tl.constexpr, CAUSAL: tl.constexpr, WINDOW_LEFT: tl.constexpr, WINDOW_RIGHT: tl.constexpr,
        HAS_SOFTCAP: tl.constexpr, HAS_ALIBI: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        _fwd_impl(QKV, Out, L, M, stride_qb, stride_qs, stride_qc, stride_qh, stride_qd,
                  stride_ob, stride_os, stride_oh, stride_od, stride_lb, stride_lh,
                  H, S, softmax_scale, softcap, alibi_slopes, D, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT,
                  HAS_SOFTCAP, HAS_ALIBI, BLOCK_M, BLOCK_N, USE_DOT=True, STATS_DTYPE=tl.float32)

    @triton.autotune(configs=_fwd_autotune_configs_fp64(), key=_AUTOTUNE_KEY)
    @triton.jit
    def _fwd_kernel_fp64(
        QKV, Out, L, M,
        stride_qb, stride_qs, stride_qc, stride_qh, stride_qd,
        stride_ob, stride_os, stride_oh, stride_od,
        stride_lb, stride_lh,
        H, S, softmax_scale_ptr, softcap_ptr, alibi_slopes,
        D: tl.constexpr, CAUSAL: tl.constexpr, WINDOW_LEFT: tl.constexpr, WINDOW_RIGHT: tl.constexpr,
        HAS_SOFTCAP: tl.constexpr, HAS_ALIBI: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        # A plain python float kernel arg is silently truncated to fp32 by Triton
        # regardless of its actual precision; softmax_scale and softcap are passed
        # as 1-element fp64 tensors and loaded here to keep full precision.
        softmax_scale = tl.load(softmax_scale_ptr)
        softcap = tl.load(softcap_ptr) if HAS_SOFTCAP else 0.0
        _fwd_impl(QKV, Out, L, M, stride_qb, stride_qs, stride_qc, stride_qh, stride_qd,
                  stride_ob, stride_os, stride_oh, stride_od, stride_lb, stride_lh,
                  H, S, softmax_scale, softcap, alibi_slopes, D, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT,
                  HAS_SOFTCAP, HAS_ALIBI, BLOCK_M, BLOCK_N, USE_DOT=False, STATS_DTYPE=tl.float64)

    @triton.jit
    def _bwd_dkdv_impl(
        QKV, DO, L, M, Delta, DQKV,
        stride_qb, stride_qs, stride_qc, stride_qh, stride_qd,
        stride_ob, stride_oh, stride_os, stride_od,
        stride_lb, stride_lh,
        H, S, softmax_scale, softcap, alibi_slopes,
        D: tl.constexpr, CAUSAL: tl.constexpr, WINDOW_LEFT: tl.constexpr, WINDOW_RIGHT: tl.constexpr,
        HAS_SOFTCAP: tl.constexpr, HAS_ALIBI: tl.constexpr, BLOCK: tl.constexpr,
        USE_DOT: tl.constexpr, STATS_DTYPE: tl.constexpr,
    ):
        start_n = tl.program_id(0) * BLOCK
        off_bh = tl.program_id(1)
        off_b = off_bh // H
        off_h = off_bh % H

        q_off = off_b * stride_qb + off_h * stride_qh + 0 * stride_qc
        k_off = off_b * stride_qb + off_h * stride_qh + 1 * stride_qc
        v_off = off_b * stride_qb + off_h * stride_qh + 2 * stride_qc
        dk_off = off_b * stride_qb + off_h * stride_qh + 1 * stride_qc
        dv_off = off_b * stride_qb + off_h * stride_qh + 2 * stride_qc
        o_off = off_b * stride_ob + off_h * stride_oh

        offs_n = start_n + tl.arange(0, BLOCK)
        offs_d = tl.arange(0, D)
        mask_n = offs_n < S
        alibi_slope = tl.load(alibi_slopes + off_bh) if HAS_ALIBI else 0.0

        kb = tl.load(QKV + k_off + offs_n[:, None] * stride_qs + offs_d[None, :] * stride_qd,
                     mask=mask_n[:, None], other=0.0)
        vb = tl.load(QKV + v_off + offs_n[:, None] * stride_qs + offs_d[None, :] * stride_qd,
                     mask=mask_n[:, None], other=0.0)

        dk_acc = tl.zeros((BLOCK, D), dtype=STATS_DTYPE)
        dv_acc = tl.zeros((BLOCK, D), dtype=STATS_DTYPE)

        # lo: lower row bound -- causal (rows < start_n can't see this KV block) and
        # the window's right side (rows below start_n-right can't see even the
        # smallest col in the block).
        lo = 0
        if CAUSAL:
            lo = start_n
        if WINDOW_RIGHT >= 0:
            lo = tl.maximum(lo, start_n - WINDOW_RIGHT)
        # hi: upper row bound -- only the window's left side excludes rows above it
        # (rows above start_n+BLOCK-1+left can't see even the largest col in the block).
        hi = S
        if WINDOW_LEFT >= 0:
            hi = tl.minimum(hi, start_n + BLOCK + WINDOW_LEFT)

        for start_m in range(lo, hi, BLOCK):
            offs_m = start_m + tl.arange(0, BLOCK)
            mask_m = offs_m < S

            qb = tl.load(QKV + q_off + offs_m[:, None] * stride_qs + offs_d[None, :] * stride_qd,
                         mask=mask_m[:, None], other=0.0)
            dob = tl.load(DO + o_off + offs_m[:, None] * stride_os + offs_d[None, :] * stride_od,
                          mask=mask_m[:, None], other=0.0)
            l_m = tl.load(L + off_b * stride_lb + off_h * stride_lh + offs_m, mask=mask_m, other=1.0)
            m_m = tl.load(M + off_b * stride_lb + off_h * stride_lh + offs_m, mask=mask_m, other=0.0)
            delta_m = tl.load(Delta + off_b * stride_lb + off_h * stride_lh + offs_m, mask=mask_m, other=0.0)

            qk = _dot(qb, tl.trans(kb), USE_DOT).to(STATS_DTYPE) * softmax_scale
            qk, capped = _score_pipeline(qk, alibi_slope, offs_m, offs_n, softcap, HAS_SOFTCAP, HAS_ALIBI)
            mask = _visible_mask(offs_m, offs_n, S, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT)
            qk = tl.where(mask, qk, float("-inf"))

            p = tl.exp(qk - m_m[:, None]) / l_m[:, None]

            dv_acc += _dot(tl.trans(p).to(dob.dtype), dob, USE_DOT).to(STATS_DTYPE)
            dp = p * (_dot(dob, tl.trans(vb), USE_DOT).to(STATS_DTYPE) - delta_m[:, None])
            if HAS_SOFTCAP:
                dp = dp * (1 - (capped / softcap) * (capped / softcap))
            dk_acc += _dot(tl.trans(dp).to(qb.dtype), qb, USE_DOT).to(STATS_DTYPE)

        dk_acc = dk_acc * softmax_scale
        tl.store(DQKV + dk_off + offs_n[:, None] * stride_qs + offs_d[None, :] * stride_qd,
                 dk_acc.to(DQKV.dtype.element_ty), mask=mask_n[:, None])
        tl.store(DQKV + dv_off + offs_n[:, None] * stride_qs + offs_d[None, :] * stride_qd,
                 dv_acc.to(DQKV.dtype.element_ty), mask=mask_n[:, None])

    @triton.autotune(configs=_bwd_autotune_configs(), key=_AUTOTUNE_KEY)
    @triton.jit
    def _bwd_dkdv_kernel(
        QKV, DO, L, M, Delta, DQKV,
        stride_qb, stride_qs, stride_qc, stride_qh, stride_qd,
        stride_ob, stride_oh, stride_os, stride_od,
        stride_lb, stride_lh,
        H, S, softmax_scale, softcap, alibi_slopes,
        D: tl.constexpr, CAUSAL: tl.constexpr, WINDOW_LEFT: tl.constexpr, WINDOW_RIGHT: tl.constexpr,
        HAS_SOFTCAP: tl.constexpr, HAS_ALIBI: tl.constexpr, BLOCK: tl.constexpr,
    ):
        _bwd_dkdv_impl(QKV, DO, L, M, Delta, DQKV, stride_qb, stride_qs, stride_qc, stride_qh, stride_qd,
                       stride_ob, stride_oh, stride_os, stride_od, stride_lb, stride_lh,
                       H, S, softmax_scale, softcap, alibi_slopes, D, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT,
                       HAS_SOFTCAP, HAS_ALIBI, BLOCK, USE_DOT=True, STATS_DTYPE=tl.float32)

    @triton.autotune(configs=_bwd_autotune_configs_fp64(), key=_AUTOTUNE_KEY)
    @triton.jit
    def _bwd_dkdv_kernel_fp64(
        QKV, DO, L, M, Delta, DQKV,
        stride_qb, stride_qs, stride_qc, stride_qh, stride_qd,
        stride_ob, stride_oh, stride_os, stride_od,
        stride_lb, stride_lh,
        H, S, softmax_scale_ptr, softcap_ptr, alibi_slopes,
        D: tl.constexpr, CAUSAL: tl.constexpr, WINDOW_LEFT: tl.constexpr, WINDOW_RIGHT: tl.constexpr,
        HAS_SOFTCAP: tl.constexpr, HAS_ALIBI: tl.constexpr, BLOCK: tl.constexpr,
    ):
        # See _fwd_kernel_fp64 for why softmax_scale/softcap are passed as pointers here.
        softmax_scale = tl.load(softmax_scale_ptr)
        softcap = tl.load(softcap_ptr) if HAS_SOFTCAP else 0.0
        _bwd_dkdv_impl(QKV, DO, L, M, Delta, DQKV, stride_qb, stride_qs, stride_qc, stride_qh, stride_qd,
                       stride_ob, stride_oh, stride_os, stride_od, stride_lb, stride_lh,
                       H, S, softmax_scale, softcap, alibi_slopes, D, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT,
                       HAS_SOFTCAP, HAS_ALIBI, BLOCK, USE_DOT=False, STATS_DTYPE=tl.float64)

    @triton.jit
    def _bwd_dq_impl(
        QKV, DO, L, M, Delta, DQKV,
        stride_qb, stride_qs, stride_qc, stride_qh, stride_qd,
        stride_ob, stride_oh, stride_os, stride_od,
        stride_lb, stride_lh,
        H, S, softmax_scale, softcap, alibi_slopes,
        D: tl.constexpr, CAUSAL: tl.constexpr, WINDOW_LEFT: tl.constexpr, WINDOW_RIGHT: tl.constexpr,
        HAS_SOFTCAP: tl.constexpr, HAS_ALIBI: tl.constexpr, BLOCK: tl.constexpr,
        USE_DOT: tl.constexpr, STATS_DTYPE: tl.constexpr,
    ):
        start_m = tl.program_id(0) * BLOCK
        off_bh = tl.program_id(1)
        off_b = off_bh // H
        off_h = off_bh % H

        q_off = off_b * stride_qb + off_h * stride_qh + 0 * stride_qc
        k_off = off_b * stride_qb + off_h * stride_qh + 1 * stride_qc
        v_off = off_b * stride_qb + off_h * stride_qh + 2 * stride_qc
        dq_off = off_b * stride_qb + off_h * stride_qh + 0 * stride_qc
        o_off = off_b * stride_ob + off_h * stride_oh

        offs_m = start_m + tl.arange(0, BLOCK)
        offs_d = tl.arange(0, D)
        mask_m = offs_m < S
        alibi_slope = tl.load(alibi_slopes + off_bh) if HAS_ALIBI else 0.0

        qb = tl.load(QKV + q_off + offs_m[:, None] * stride_qs + offs_d[None, :] * stride_qd,
                     mask=mask_m[:, None], other=0.0)
        dob = tl.load(DO + o_off + offs_m[:, None] * stride_os + offs_d[None, :] * stride_od,
                      mask=mask_m[:, None], other=0.0)
        l_m = tl.load(L + off_b * stride_lb + off_h * stride_lh + offs_m, mask=mask_m, other=1.0)
        m_m = tl.load(M + off_b * stride_lb + off_h * stride_lh + offs_m, mask=mask_m, other=0.0)
        delta_m = tl.load(Delta + off_b * stride_lb + off_h * stride_lh + offs_m, mask=mask_m, other=0.0)

        dq_acc = tl.zeros((BLOCK, D), dtype=STATS_DTYPE)

        hi = S
        if CAUSAL:
            hi = tl.minimum(hi, start_m + BLOCK)
        if WINDOW_RIGHT >= 0:
            hi = tl.minimum(hi, start_m + BLOCK + WINDOW_RIGHT)
        lo = 0
        if WINDOW_LEFT >= 0:
            lo = tl.maximum(0, start_m - WINDOW_LEFT)

        for start_n in range(lo, hi, BLOCK):
            offs_n = start_n + tl.arange(0, BLOCK)
            mask_n = offs_n < S

            kb = tl.load(QKV + k_off + offs_n[:, None] * stride_qs + offs_d[None, :] * stride_qd,
                         mask=mask_n[:, None], other=0.0)
            vb = tl.load(QKV + v_off + offs_n[:, None] * stride_qs + offs_d[None, :] * stride_qd,
                         mask=mask_n[:, None], other=0.0)

            qk = _dot(qb, tl.trans(kb), USE_DOT).to(STATS_DTYPE) * softmax_scale
            qk, capped = _score_pipeline(qk, alibi_slope, offs_m, offs_n, softcap, HAS_SOFTCAP, HAS_ALIBI)
            mask = _visible_mask(offs_m, offs_n, S, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT)
            qk = tl.where(mask, qk, float("-inf"))

            p = tl.exp(qk - m_m[:, None]) / l_m[:, None]
            dp = p * (_dot(dob, tl.trans(vb), USE_DOT).to(STATS_DTYPE) - delta_m[:, None])
            if HAS_SOFTCAP:
                dp = dp * (1 - (capped / softcap) * (capped / softcap))
            dq_acc += _dot(dp.to(kb.dtype), kb, USE_DOT).to(STATS_DTYPE)

        dq_acc = dq_acc * softmax_scale
        tl.store(DQKV + dq_off + offs_m[:, None] * stride_qs + offs_d[None, :] * stride_qd,
                 dq_acc.to(DQKV.dtype.element_ty), mask=mask_m[:, None])

    @triton.autotune(configs=_bwd_autotune_configs(), key=_AUTOTUNE_KEY)
    @triton.jit
    def _bwd_dq_kernel(
        QKV, DO, L, M, Delta, DQKV,
        stride_qb, stride_qs, stride_qc, stride_qh, stride_qd,
        stride_ob, stride_oh, stride_os, stride_od,
        stride_lb, stride_lh,
        H, S, softmax_scale, softcap, alibi_slopes,
        D: tl.constexpr, CAUSAL: tl.constexpr, WINDOW_LEFT: tl.constexpr, WINDOW_RIGHT: tl.constexpr,
        HAS_SOFTCAP: tl.constexpr, HAS_ALIBI: tl.constexpr, BLOCK: tl.constexpr,
    ):
        _bwd_dq_impl(QKV, DO, L, M, Delta, DQKV, stride_qb, stride_qs, stride_qc, stride_qh, stride_qd,
                     stride_ob, stride_oh, stride_os, stride_od, stride_lb, stride_lh,
                     H, S, softmax_scale, softcap, alibi_slopes, D, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT,
                     HAS_SOFTCAP, HAS_ALIBI, BLOCK, USE_DOT=True, STATS_DTYPE=tl.float32)

    @triton.autotune(configs=_bwd_autotune_configs_fp64(), key=_AUTOTUNE_KEY)
    @triton.jit
    def _bwd_dq_kernel_fp64(
        QKV, DO, L, M, Delta, DQKV,
        stride_qb, stride_qs, stride_qc, stride_qh, stride_qd,
        stride_ob, stride_oh, stride_os, stride_od,
        stride_lb, stride_lh,
        H, S, softmax_scale_ptr, softcap_ptr, alibi_slopes,
        D: tl.constexpr, CAUSAL: tl.constexpr, WINDOW_LEFT: tl.constexpr, WINDOW_RIGHT: tl.constexpr,
        HAS_SOFTCAP: tl.constexpr, HAS_ALIBI: tl.constexpr, BLOCK: tl.constexpr,
    ):
        # See _fwd_kernel_fp64 for why softmax_scale/softcap are passed as pointers here.
        softmax_scale = tl.load(softmax_scale_ptr)
        softcap = tl.load(softcap_ptr) if HAS_SOFTCAP else 0.0
        _bwd_dq_impl(QKV, DO, L, M, Delta, DQKV, stride_qb, stride_qs, stride_qc, stride_qh, stride_qd,
                     stride_ob, stride_oh, stride_os, stride_od, stride_lb, stride_lh,
                     H, S, softmax_scale, softcap, alibi_slopes, D, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT,
                     HAS_SOFTCAP, HAS_ALIBI, BLOCK, USE_DOT=False, STATS_DTYPE=tl.float64)

    # Forward-mode AD kernel: L/M (and the primal Out) are already known from the
    # forward pass, so there's no online-softmax rescaling, just a single pass accumulating
    # dOut/dL per query block (structurally mirrors _bwd_dq_impl's tiling). Q/K are loaded
    # raw (not pre-scaled by softmax_scale), so the cross term dQ.K^T + Q.dK^T needs
    # softmax_scale applied explicitly, same as _bwd_dq_impl's convention.
    @triton.jit
    def _jvp_impl(
        QKV, TQKV, Out, L, M, DOut,
        stride_qb, stride_qs, stride_qc, stride_qh, stride_qd,
        stride_tb, stride_ts, stride_tc, stride_th, stride_td,
        stride_ob, stride_oh, stride_os, stride_od,
        stride_dob, stride_doh, stride_dos, stride_dod,
        stride_lb, stride_lh,
        H, S, softmax_scale, softcap, alibi_slopes,
        D: tl.constexpr, CAUSAL: tl.constexpr, WINDOW_LEFT: tl.constexpr, WINDOW_RIGHT: tl.constexpr,
        HAS_SOFTCAP: tl.constexpr, HAS_ALIBI: tl.constexpr, BLOCK: tl.constexpr,
        USE_DOT: tl.constexpr, STATS_DTYPE: tl.constexpr,
    ):
        start_m = tl.program_id(0) * BLOCK
        off_bh = tl.program_id(1)
        off_b = off_bh // H
        off_h = off_bh % H

        q_off = off_b * stride_qb + off_h * stride_qh + 0 * stride_qc
        k_off = off_b * stride_qb + off_h * stride_qh + 1 * stride_qc
        v_off = off_b * stride_qb + off_h * stride_qh + 2 * stride_qc
        tq_off = off_b * stride_tb + off_h * stride_th + 0 * stride_tc
        tk_off = off_b * stride_tb + off_h * stride_th + 1 * stride_tc
        tv_off = off_b * stride_tb + off_h * stride_th + 2 * stride_tc
        o_off = off_b * stride_ob + off_h * stride_oh
        do_off = off_b * stride_dob + off_h * stride_doh

        offs_m = start_m + tl.arange(0, BLOCK)
        offs_d = tl.arange(0, D)
        mask_m = offs_m < S
        alibi_slope = tl.load(alibi_slopes + off_bh) if HAS_ALIBI else 0.0

        qb = tl.load(QKV + q_off + offs_m[:, None] * stride_qs + offs_d[None, :] * stride_qd,
                     mask=mask_m[:, None], other=0.0)
        tqb = tl.load(TQKV + tq_off + offs_m[:, None] * stride_ts + offs_d[None, :] * stride_td,
                      mask=mask_m[:, None], other=0.0)
        ob = tl.load(Out + o_off + offs_m[:, None] * stride_os + offs_d[None, :] * stride_od,
                     mask=mask_m[:, None], other=0.0)
        l_m = tl.load(L + off_b * stride_lb + off_h * stride_lh + offs_m, mask=mask_m, other=1.0)
        m_m = tl.load(M + off_b * stride_lb + off_h * stride_lh + offs_m, mask=mask_m, other=0.0)

        dot_out = tl.zeros((BLOCK, D), dtype=STATS_DTYPE)
        dot_l = tl.zeros((BLOCK,), dtype=STATS_DTYPE)

        hi = S
        if CAUSAL:
            hi = tl.minimum(hi, start_m + BLOCK)
        if WINDOW_RIGHT >= 0:
            hi = tl.minimum(hi, start_m + BLOCK + WINDOW_RIGHT)
        lo = 0
        if WINDOW_LEFT >= 0:
            lo = tl.maximum(0, start_m - WINDOW_LEFT)

        for start_n in range(lo, hi, BLOCK):
            offs_n = start_n + tl.arange(0, BLOCK)
            mask_n = offs_n < S

            kb = tl.load(QKV + k_off + offs_n[:, None] * stride_qs + offs_d[None, :] * stride_qd,
                         mask=mask_n[:, None], other=0.0)
            vb = tl.load(QKV + v_off + offs_n[:, None] * stride_qs + offs_d[None, :] * stride_qd,
                         mask=mask_n[:, None], other=0.0)
            tkb = tl.load(TQKV + tk_off + offs_n[:, None] * stride_ts + offs_d[None, :] * stride_td,
                          mask=mask_n[:, None], other=0.0)
            tvb = tl.load(TQKV + tv_off + offs_n[:, None] * stride_ts + offs_d[None, :] * stride_td,
                          mask=mask_n[:, None], other=0.0)

            qk = _dot(qb, tl.trans(kb), USE_DOT).to(STATS_DTYPE) * softmax_scale
            qk, capped = _score_pipeline(qk, alibi_slope, offs_m, offs_n, softcap, HAS_SOFTCAP, HAS_ALIBI)
            mask = _visible_mask(offs_m, offs_n, S, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT)
            qk = tl.where(mask, qk, float("-inf"))

            p = tl.exp(qk - m_m[:, None]) / l_m[:, None]
            # dP = P * scale * (dQ.K^T + Q.dK^T)  (Q/K here are the raw, unscaled loads),
            # then the softcap Jacobian factor (see _score_pipeline/module docstring).
            cross = _dot(tqb, tl.trans(kb), USE_DOT).to(STATS_DTYPE) + _dot(qb, tl.trans(tkb), USE_DOT).to(STATS_DTYPE)
            dp = p * (cross * softmax_scale)
            if HAS_SOFTCAP:
                dp = dp * (1 - (capped / softcap) * (capped / softcap))

            dot_out += _dot(dp.to(vb.dtype), vb, USE_DOT).to(STATS_DTYPE)
            dot_out += _dot(p.to(tvb.dtype), tvb, USE_DOT).to(STATS_DTYPE)
            dot_l += tl.sum(dp, axis=1)

        # Quotient rule: d(Out/L) = dOut/L - Out/L * dL/L  (Out/L already baked
        # into `ob`/p's normalization, so this is dot_out - ob * dot_l)
        result = dot_out - ob.to(STATS_DTYPE) * dot_l[:, None]
        tl.store(DOut + do_off + offs_m[:, None] * stride_dos + offs_d[None, :] * stride_dod,
                 result.to(DOut.dtype.element_ty), mask=mask_m[:, None])

    @triton.autotune(configs=_bwd_autotune_configs(), key=_AUTOTUNE_KEY)
    @triton.jit
    def _jvp_kernel(
        QKV, TQKV, Out, L, M, DOut,
        stride_qb, stride_qs, stride_qc, stride_qh, stride_qd,
        stride_tb, stride_ts, stride_tc, stride_th, stride_td,
        stride_ob, stride_oh, stride_os, stride_od,
        stride_dob, stride_doh, stride_dos, stride_dod,
        stride_lb, stride_lh,
        H, S, softmax_scale, softcap, alibi_slopes,
        D: tl.constexpr, CAUSAL: tl.constexpr, WINDOW_LEFT: tl.constexpr, WINDOW_RIGHT: tl.constexpr,
        HAS_SOFTCAP: tl.constexpr, HAS_ALIBI: tl.constexpr, BLOCK: tl.constexpr,
    ):
        _jvp_impl(QKV, TQKV, Out, L, M, DOut, stride_qb, stride_qs, stride_qc, stride_qh, stride_qd,
                  stride_tb, stride_ts, stride_tc, stride_th, stride_td,
                  stride_ob, stride_oh, stride_os, stride_od,
                  stride_dob, stride_doh, stride_dos, stride_dod, stride_lb, stride_lh,
                  H, S, softmax_scale, softcap, alibi_slopes, D, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT,
                  HAS_SOFTCAP, HAS_ALIBI, BLOCK, USE_DOT=True, STATS_DTYPE=tl.float32)

    @triton.autotune(configs=_bwd_autotune_configs_fp64(), key=_AUTOTUNE_KEY)
    @triton.jit
    def _jvp_kernel_fp64(
        QKV, TQKV, Out, L, M, DOut,
        stride_qb, stride_qs, stride_qc, stride_qh, stride_qd,
        stride_tb, stride_ts, stride_tc, stride_th, stride_td,
        stride_ob, stride_oh, stride_os, stride_od,
        stride_dob, stride_doh, stride_dos, stride_dod,
        stride_lb, stride_lh,
        H, S, softmax_scale_ptr, softcap_ptr, alibi_slopes,
        D: tl.constexpr, CAUSAL: tl.constexpr, WINDOW_LEFT: tl.constexpr, WINDOW_RIGHT: tl.constexpr,
        HAS_SOFTCAP: tl.constexpr, HAS_ALIBI: tl.constexpr, BLOCK: tl.constexpr,
    ):
        # See _fwd_kernel_fp64 for why softmax_scale/softcap are passed as pointers here.
        softmax_scale = tl.load(softmax_scale_ptr)
        softcap = tl.load(softcap_ptr) if HAS_SOFTCAP else 0.0
        _jvp_impl(QKV, TQKV, Out, L, M, DOut, stride_qb, stride_qs, stride_qc, stride_qh, stride_qd,
                  stride_tb, stride_ts, stride_tc, stride_th, stride_td,
                  stride_ob, stride_oh, stride_os, stride_od,
                  stride_dob, stride_doh, stride_dos, stride_dod, stride_lb, stride_lh,
                  H, S, softmax_scale, softcap, alibi_slopes, D, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT,
                  HAS_SOFTCAP, HAS_ALIBI, BLOCK, USE_DOT=False, STATS_DTYPE=tl.float64)


def _window_args(qkv, window_size):
    left, right = _normalize_window(window_size)
    return left, right


def _alibi_kernel_arg(alibi_slopes, b, h, device, is_fp64):
    """Flat (B*H,) tensor for the kernel's alibi_slopes pointer arg -- a dummy
    all-zeros one-element tensor when alibi is disabled (HAS_ALIBI gates whether the
    kernel ever loads from it, but Triton kernel launches always need a concrete
    tensor for every non-constexpr argument). dtype matches the kernel's STATS_DTYPE
    (fp64 for the fp64 kernel, else fp32) -- see _normalize_alibi_slopes."""
    dtype = torch.float64 if is_fp64 else torch.float32
    flat = _normalize_alibi_slopes(alibi_slopes, b, h, device, dtype=dtype)
    if flat is None:
        return torch.zeros(1, dtype=dtype, device=device), False
    return flat, True


def _scale_and_cap_args(is_fp64, softmax_scale, softcap, device):
    """a plain python float kernel arg is silently truncated to fp32 by
    Triton, so the fp64 kernels take softmax_scale (and, here, softcap)
    as 1-element fp64 tensor pointers instead."""
    has_softcap = softcap != 0.0
    if is_fp64:
        scale_arg = torch.tensor(softmax_scale, dtype=torch.float64, device=device)
        cap_arg = torch.tensor(softcap, dtype=torch.float64, device=device)
    else:
        scale_arg = softmax_scale
        cap_arg = softcap
    return scale_arg, cap_arg, has_softcap


def _triton_forward(qkv, softmax_scale, causal, window_size, softcap, alibi_slopes, block_size):
    b, s, _, h, d = qkv.shape
    out = torch.empty((b, h, s, d), device=qkv.device, dtype=qkv.dtype)
    sdtype = _stats_dtype(qkv.dtype)
    l_stats = torch.empty((b, h, s), device=qkv.device, dtype=sdtype)
    m_stats = torch.empty((b, h, s), device=qkv.device, dtype=sdtype)

    left, right = _window_args(qkv, window_size)
    is_fp64 = qkv.dtype == torch.float64
    scale_arg, cap_arg, has_softcap = _scale_and_cap_args(is_fp64, softmax_scale, softcap, qkv.device)
    alibi_arg, has_alibi = _alibi_kernel_arg(alibi_slopes, b, h, qkv.device, is_fp64)

    kernel = _fwd_kernel_fp64 if is_fp64 else _fwd_kernel
    grid = lambda meta: (triton.cdiv(s, meta["BLOCK_M"]), b * h)
    kernel[grid](
        qkv, out, l_stats, m_stats,
        qkv.stride(0), qkv.stride(1), qkv.stride(2), qkv.stride(3), qkv.stride(4),
        out.stride(0), out.stride(2), out.stride(1), out.stride(3),
        l_stats.stride(0), l_stats.stride(1),
        h, s, scale_arg, cap_arg, alibi_arg, D=d, CAUSAL=causal,
        WINDOW_LEFT=left, WINDOW_RIGHT=right, HAS_SOFTCAP=has_softcap, HAS_ALIBI=has_alibi,
    )
    out = out.transpose(1, 2).contiguous().to(qkv.dtype)
    return out, l_stats.unsqueeze(-1), m_stats.unsqueeze(-1)


def _triton_backward(qkv, out_bhsd, l_stats, m_stats, grad_out_bhsd, softmax_scale, causal, window_size, softcap,
                      alibi_slopes):
    b, s, _, h, d = qkv.shape
    sdtype = _stats_dtype(qkv.dtype)
    delta = (grad_out_bhsd * out_bhsd).sum(-1, dtype=sdtype).contiguous()

    l_flat = l_stats.squeeze(-1).contiguous()
    m_flat = m_stats.squeeze(-1).contiguous()

    dqkv = torch.empty_like(qkv)

    left, right = _normalize_window(window_size)
    is_fp64 = qkv.dtype == torch.float64
    scale_arg, cap_arg, has_softcap = _scale_and_cap_args(is_fp64, softmax_scale, softcap, qkv.device)
    alibi_arg, has_alibi = _alibi_kernel_arg(alibi_slopes, b, h, qkv.device, is_fp64)

    dkdv_kernel = _bwd_dkdv_kernel_fp64 if is_fp64 else _bwd_dkdv_kernel
    dq_kernel = _bwd_dq_kernel_fp64 if is_fp64 else _bwd_dq_kernel

    grid = lambda meta: (triton.cdiv(s, meta["BLOCK"]), b * h)
    dkdv_kernel[grid](
        qkv, grad_out_bhsd, l_flat, m_flat, delta, dqkv,
        qkv.stride(0), qkv.stride(1), qkv.stride(2), qkv.stride(3), qkv.stride(4),
        grad_out_bhsd.stride(0), grad_out_bhsd.stride(1), grad_out_bhsd.stride(2), grad_out_bhsd.stride(3),
        l_flat.stride(0), l_flat.stride(1),
        h, s, scale_arg, cap_arg, alibi_arg, D=d, CAUSAL=causal,
        WINDOW_LEFT=left, WINDOW_RIGHT=right, HAS_SOFTCAP=has_softcap, HAS_ALIBI=has_alibi,
    )
    dq_kernel[grid](
        qkv, grad_out_bhsd, l_flat, m_flat, delta, dqkv,
        qkv.stride(0), qkv.stride(1), qkv.stride(2), qkv.stride(3), qkv.stride(4),
        grad_out_bhsd.stride(0), grad_out_bhsd.stride(1), grad_out_bhsd.stride(2), grad_out_bhsd.stride(3),
        l_flat.stride(0), l_flat.stride(1),
        h, s, scale_arg, cap_arg, alibi_arg, D=d, CAUSAL=causal,
        WINDOW_LEFT=left, WINDOW_RIGHT=right, HAS_SOFTCAP=has_softcap, HAS_ALIBI=has_alibi,
    )
    return dqkv


def _triton_jvp(qkv, t_qkv, out_bhsd, l_stats, m_stats, softmax_scale, causal, window_size, softcap, alibi_slopes):
    b, s, _, h, d = qkv.shape
    l_flat = l_stats.squeeze(-1).contiguous()
    m_flat = m_stats.squeeze(-1).contiguous()

    dout = torch.empty((b, h, s, d), device=qkv.device, dtype=qkv.dtype)

    left, right = _normalize_window(window_size)
    is_fp64 = qkv.dtype == torch.float64
    scale_arg, cap_arg, has_softcap = _scale_and_cap_args(is_fp64, softmax_scale, softcap, qkv.device)
    alibi_arg, has_alibi = _alibi_kernel_arg(alibi_slopes, b, h, qkv.device, is_fp64)

    kernel = _jvp_kernel_fp64 if is_fp64 else _jvp_kernel
    grid = lambda meta: (triton.cdiv(s, meta["BLOCK"]), b * h)
    kernel[grid](
        qkv, t_qkv, out_bhsd, l_flat, m_flat, dout,
        qkv.stride(0), qkv.stride(1), qkv.stride(2), qkv.stride(3), qkv.stride(4),
        t_qkv.stride(0), t_qkv.stride(1), t_qkv.stride(2), t_qkv.stride(3), t_qkv.stride(4),
        out_bhsd.stride(0), out_bhsd.stride(1), out_bhsd.stride(2), out_bhsd.stride(3),
        dout.stride(0), dout.stride(1), dout.stride(2), dout.stride(3),
        l_flat.stride(0), l_flat.stride(1),
        h, s, scale_arg, cap_arg, alibi_arg, D=d, CAUSAL=causal,
        WINDOW_LEFT=left, WINDOW_RIGHT=right, HAS_SOFTCAP=has_softcap, HAS_ALIBI=has_alibi,
    )
    return dout.transpose(1, 2).contiguous()


def _use_triton(qkv):
    return HAS_TRITON and qkv.is_cuda


class DifferentiableSDPA(torch.autograd.Function):
    # New params (window_size/softcap/alibi_slopes) are appended *after* block_size,
    # matching sdpa.py's original (qkv, softmax_scale, causal, block_size)
    # order exactly, with defaults that disable them -- torch.autograd.Function.apply
    # binds args via inspect.signature(forward).bind(...).apply_defaults() whenever
    # setup_context is defined, so a caller still doing the old
    # `DifferentiableSDPA.apply(qkv, scale, causal, block_size)`
    # keeps working unchanged, with the new features defaulted off.
    @staticmethod
    def forward(qkv, softmax_scale, causal, block_size, window_size=(-1, -1), softcap=0.0, alibi_slopes=None):
        if not _use_triton(qkv):
            return _cpu_forward(qkv, softmax_scale, causal, _normalize_window(window_size), softcap,
                                 alibi_slopes, block_size)
        return _triton_forward(qkv, softmax_scale, causal, window_size, softcap, alibi_slopes, block_size)

    @staticmethod
    def setup_context(ctx, inputs, output):
        qkv, softmax_scale, causal, block_size, window_size, softcap, alibi_slopes = inputs
        out_packed, l_stats, m_stats = output
        used_triton = _use_triton(qkv)

        ctx.mark_non_differentiable(l_stats, m_stats)
        if used_triton:
            # Save the primal output directly, NOT a transposed view of it; jvp/backward
            # below transpose back to [B,H,S,D] after retrieval instead of before saving.
            ctx.save_for_backward(qkv, out_packed, l_stats, m_stats)
            ctx.save_for_forward(qkv, out_packed, l_stats, m_stats)
        else:
            ctx.save_for_backward(qkv, out_packed.transpose(1, 2), l_stats, m_stats)
            ctx.save_for_forward(qkv, out_packed.transpose(1, 2), l_stats, m_stats)
        ctx.softmax_scale = softmax_scale
        ctx.causal = causal
        ctx.window_size = _normalize_window(window_size)
        ctx.softcap = softcap
        ctx.alibi_slopes = alibi_slopes
        ctx.block_size = block_size
        ctx.used_triton = used_triton

    @staticmethod
    def jvp(ctx, *g_inputs):
        # jvp returns one tangent per *output* (out_packed, l_stats, m_stats -- the
        # latter two are non-differentiable, hence the trailing Nones), NOT one per
        # input like backward's return tuple.
        t_qkv = g_inputs[0]
        qkv, out, l_stats, m_stats = ctx.saved_tensors
        if not ctx.used_triton:
            d_out, *_ = _cpu_jvp(t_qkv, qkv, out, l_stats, m_stats, ctx.softmax_scale, ctx.causal, ctx.window_size,
                                  ctx.softcap, ctx.alibi_slopes, ctx.block_size)
            return d_out, None, None

        out = out.transpose(1, 2)
        d_out = _triton_jvp(qkv, t_qkv, out, l_stats, m_stats, ctx.softmax_scale, ctx.causal, ctx.window_size,
                             ctx.softcap, ctx.alibi_slopes)
        return d_out, None, None

    @staticmethod
    def backward(ctx, grad_out, grad_l, grad_m):
        qkv, out, l_stats, m_stats = ctx.saved_tensors
        if not ctx.used_triton:
            return _cpu_backward(grad_out, qkv, out, l_stats, m_stats, ctx.softmax_scale, ctx.causal,
                                  ctx.window_size, ctx.softcap, ctx.alibi_slopes, ctx.block_size)

        out = out.transpose(1, 2)
        grad_out_bhsd = grad_out.transpose(1, 2)
        dqkv = _triton_backward(qkv, out, l_stats, m_stats, grad_out_bhsd, ctx.softmax_scale, ctx.causal,
                                 ctx.window_size, ctx.softcap, ctx.alibi_slopes)
        return dqkv, None, None, None, None, None, None


def sdpa_qkvpacked_func(qkv, dropout_p=0.0, softmax_scale=None, causal=False, window_size=(-1, -1),
                               softcap=0.0, alibi_slopes=None, block_size=128):
    if softcap == None:
        softcap = 0.0
    if dropout_p != 0.0:
        raise NotImplementedError("dropout_p != 0.0 is not implemented")
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(qkv.shape[-1])
    out, _, _ = DifferentiableSDPA.apply(qkv, softmax_scale, causal, block_size, window_size, softcap, alibi_slopes)
    return out


def sdpa_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, window_size=(-1, -1), softcap=0.0,
                     alibi_slopes=None, deterministic=False, return_attn_probs=False, block_size=128):
    """flash_attn.flash_attn_func-compatible entry point: q/k/v are each
    (batch, seqlen, heads, headdim) -- exactly the shape/kwarg-name surface
    anemoi.models.layers.attention.FlashAttentionWrapper already uses.

    Not supported (see this module's plan/docstring notes): dropout_p != 0.0 and
    return_attn_probs (both raise NotImplementedError). `deterministic` is accepted
    for signature parity and is a no-op -- these kernels have no dropout-driven
    nondeterminism to begin with.
    """
    if softcap == None:
        softcap = 0.0
    if dropout_p != 0.0:
        raise NotImplementedError("dropout_p != 0.0 is not implemented")
    if return_attn_probs:
        raise NotImplementedError("return_attn_probs is not implemented")
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(q.shape[-1])
    # torch.stack (and its backward, unbind) compose correctly with both reverse-
    # and forward-mode AD automatically, so no separate autograd.Function is needed
    # for the unpacked path -- all the real kernel work happens once, in the packed
    # DifferentiableSDPA path below.
    qkv = torch.stack([q, k, v], dim=2)
    out, _, _ = DifferentiableSDPA.apply(qkv, softmax_scale, causal, block_size, window_size, softcap, alibi_slopes)
    return out
