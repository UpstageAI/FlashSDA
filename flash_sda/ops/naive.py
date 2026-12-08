# Copyright (c) 2026 Upstage
# Licensed under The MIT License [see LICENSE for details]

"""fp32 recurrent reference for SDA (delta rule with a grouped decay gate).

    S_t = (I - beta_t k_t k_t^T) (Diag(exp(g_t)) S_{t-1}) + beta_t k_t v_t^T
    o_t = scale * S_t^T q_t

with per-token per-head GROUP decay g in R^{B,T,H,G} (natural log, already
activated), broadcast to DK/G contiguous key channels per group, and a
per-token per-head scalar beta (already activated / post-sigmoid).  Reference
for the TileLang kernels in the tests; O(T) loop, small shapes only.
"""

import torch
import torch.nn.functional as F


def naive_sda(
    q: torch.Tensor,      # [B, T, H, DK]
    k: torch.Tensor,      # [B, T, H, DK]
    v: torch.Tensor,      # [B, T, H, DV]
    g: torch.Tensor,      # [B, T, H, G]   log-decay (natural log, activated)
    beta: torch.Tensor,   # [B, T, H]      post-sigmoid erase strength
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,   # [N, H, DK, DV]
    cu_seqlens: torch.Tensor | None = None,
    use_qk_l2norm: bool = True,
):
    B, T, H, DK = q.shape
    DV = v.shape[-1]
    G = g.shape[-1]
    assert DK % G == 0
    GW = DK // G
    scale = scale if scale is not None else DK ** -0.5

    q, k, v, g, beta = (x.float() for x in (q, k, v, g, beta))
    if use_qk_l2norm:
        q = F.normalize(q, p=2, dim=-1)
        k = F.normalize(k, p=2, dim=-1)

    o = torch.zeros(B, T, H, DV, dtype=torch.float32, device=q.device)
    spans = (
        [(0, int(cu_seqlens[i]), int(cu_seqlens[i + 1])) for i in range(len(cu_seqlens) - 1)]
        if cu_seqlens is not None else [(bb, 0, T) for bb in range(B)]
    )
    finals = []
    for n, (bb, s0, s1) in enumerate(spans):
        S = (initial_state[n].clone().float() if initial_state is not None
             else torch.zeros(H, DK, DV, dtype=torch.float32, device=q.device))
        for t in range(s0, s1):
            # group decay broadcast to channel rows
            alpha = g[bb, t].exp().repeat_interleave(GW, dim=-1)   # [H, DK]
            S = S * alpha.unsqueeze(-1)
            kt = k[bb, t]                                # [H, DK]
            bt = beta[bb, t].unsqueeze(-1)               # [H, 1]
            erase = torch.einsum("hk,hkv->hv", bt * kt, S)
            S = S - torch.einsum("hk,hv->hkv", kt, erase) \
                + torch.einsum("hk,hv->hkv", kt, bt * v[bb, t])
            o[bb, t] = scale * torch.einsum("hk,hkv->hv", q[bb, t], S)
        finals.append(S)
    return o, torch.stack(finals)
