"""MPNN and type-pair GRIT composite blocks (Version 1.0).

Supports single-graph ``(N, d)`` and same-topology batched ``(B, N, d)`` tensors.

Type-pair GRIT uses TPGT-style **blocked** matmuls (one block per bus-type pair)
instead of materializing ``W[type_i,type_j]`` as a dense ``N×N`` weight tensor.
Math is unchanged: dense island-masked softmax over all senders.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from piggn_grit_v10.rpe import RPE_DIM, active_rpe_dim

NUM_TYPE_PAIRS = 9


def signed_sqrt(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.sqrt(x.abs().clamp(min=1e-12))


class MlpGelu(nn.Module):
    def __init__(self, d_in: int, d_out: int, *, hidden: int | None = None, layers: int = 3) -> None:
        super().__init__()
        h = hidden if hidden is not None else max(d_in, d_out)
        dims = [d_in] + [h] * (layers - 1) + [d_out]
        parts: list[nn.Module] = []
        for a, b in zip(dims[:-1], dims[1:]):
            parts.extend([nn.Linear(a, b), nn.GELU()])
        parts.pop()
        self.net = nn.Sequential(*parts)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class OneHopMpnn(nn.Module):
    def __init__(self, d: int, d_e: int) -> None:
        super().__init__()
        self.msg = MlpGelu(2 * d + d_e, d, hidden=d, layers=3)
        self.upd = MlpGelu(2 * d, d, hidden=d, layers=3)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, z_edge: torch.Tensor) -> torch.Tensor:
        """``h`` is ``(N+1, d)`` or ``(B, N+1, d)``; ground row is unchanged."""
        squeeze = h.dim() == 2
        if squeeze:
            h = h.unsqueeze(0)
        batch, n_total, _ = h.shape
        ground = n_total - 1
        if edge_index.numel() == 0:
            return h.squeeze(0) if squeeze else h
        recv, send = edge_index[0], edge_index[1]
        z = z_edge.unsqueeze(0).expand(batch, -1, -1)
        m = self.msg(torch.cat([h[:, recv], h[:, send], z], dim=-1))
        agg = torch.zeros_like(h)
        index = recv.view(1, -1, 1).expand(batch, -1, h.shape[-1])
        agg.scatter_add_(1, index, m)
        g = self.upd(torch.cat([h, agg], dim=-1))
        # Ground is always last; keep its embedding from the previous residual stream.
        out = torch.cat([g[:, :ground], h[:, ground:]], dim=1)
        return out.squeeze(0) if squeeze else out


class TypePairGrit(nn.Module):
    """Dense N×N type-pair GRIT; island-masked softmax over senders j for each receiver i."""

    def __init__(self, d: int, d_p: int, heads: int, d_h: int, eta_dim: int) -> None:
        super().__init__()
        self.d = d
        self.d_p = d_p
        self.heads = heads
        self.d_h = d_h
        self.w_q = nn.Parameter(torch.empty(NUM_TYPE_PAIRS, heads, d_h, d))
        self.w_k = nn.Parameter(torch.empty(NUM_TYPE_PAIRS, heads, d_h, d))
        self.w_v = nn.Parameter(torch.empty(NUM_TYPE_PAIRS, heads, d_h, d))
        self.w_ew = nn.Parameter(torch.empty(heads, d_h, eta_dim))
        self.w_eb = nn.Parameter(torch.empty(heads, d_h, eta_dim))
        self.w_a = nn.Parameter(torch.empty(heads, 1, d_h))
        self.w_ev = nn.Parameter(torch.empty(heads, d_h, d_h))
        self.w_o = nn.Linear(heads * d_h, d, bias=False)
        self.w_eo = nn.Linear(heads * d_h, d_p)
        self.pair_norm = nn.LayerNorm(d_p)
        for p in (self.w_q, self.w_k, self.w_v, self.w_ew, self.w_eb, self.w_ev):
            nn.init.xavier_uniform_(p)
        nn.init.xavier_uniform_(self.w_a)
        nn.init.xavier_uniform_(self.w_o.weight)

    def forward(
        self,
        g: torch.Tensor,
        p_dyn: torch.Tensor,
        r_fixed: torch.Tensor,
        types: torch.Tensor,
        island_mask: torch.Tensor,
        *,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, dict]:
        """``g`` is ``(N, d)`` or ``(B, N, d)``; ``p_dyn`` matches with leading batch if present.

        When ``return_attention=True``, also returns a diagnostics dict (eval-only hook;
        default False — no training-path change).
        """
        squeeze = g.dim() == 2
        if squeeze:
            g = g.unsqueeze(0)
            p_dyn = p_dyn.unsqueeze(0)
        batch, n, _ = g.shape
        if r_fixed.dim() == 3:
            r = r_fixed.unsqueeze(0).expand(batch, -1, -1, -1)
        else:
            r = r_fixed
        eta = torch.cat([p_dyn, r], dim=-1)

        type_idx = [(types == t).nonzero(as_tuple=True)[0] for t in range(3)]
        logits = g.new_full((batch, n, self.heads, n), -1e9)
        o_heads = g.new_zeros((batch, n, self.heads, self.d_h))
        delta_p = p_dyn.new_zeros((batch, n, n, self.d_p))
        # Softmax needs all type-pair logits first; cache (c, v) for the value pass.
        block_cache: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []

        for tr in range(3):
            ri = type_idx[tr]
            if ri.numel() == 0:
                continue
            for ts in range(3):
                sj = type_idx[ts]
                if sj.numel() == 0:
                    continue
                pair = tr * 3 + ts
                wq, wk, wv = self.w_q[pair], self.w_k[pair], self.w_v[pair]
                # q depends only on receiver; k/v only on sender (shared W within the type-pair).
                q_i = torch.einsum("bnd,had->bnha", g[:, ri], wq)
                k_j = torch.einsum("bmd,had->bmha", g[:, sj], wk)
                v_j = torch.einsum("bmd,had->bmha", g[:, sj], wv)
                eta_b = eta[:, ri][:, :, sj]
                ew = torch.einsum("bije,hae->bijha", eta_b, self.w_ew)
                eb = torch.einsum("bije,hae->bijha", eta_b, self.w_eb)
                u = (q_i[:, :, None, :, :] + k_j[:, None, :, :, :]) * ew
                c = F.relu(signed_sqrt(u) + eb)
                # (B, Nr, Ns, H) → (B, Nr, H, Ns) into the dense logit tensor
                block_logits = torch.einsum("bijha,hd->bijh", c, self.w_a.squeeze(1)).permute(0, 1, 3, 2)
                row = logits[:, ri]
                row[:, :, :, sj] = block_logits
                logits[:, ri] = row
                block_cache.append((ri, sj, c, v_j))

        logits = logits.masked_fill(~island_mask.view(1, n, 1, n), -1e9)
        alpha = torch.softmax(logits, dim=-1)
        alpha = torch.nan_to_num(alpha, nan=0.0)

        for ri, sj, c, v_j in block_cache:
            alpha_b = alpha[:, ri][:, :, :, sj]  # B, Nr, H, Ns
            ev_term = torch.einsum("bijha,had->bijhd", c, self.w_ev)
            message = v_j[:, None, :, :, :] + ev_term
            o_heads[:, ri] = o_heads[:, ri] + torch.einsum("bihj,bijhd->bihd", alpha_b, message)
            d_block = self.w_eo(c.reshape(batch, int(ri.numel()), int(sj.numel()), self.heads * self.d_h))
            row = delta_p[:, ri]
            row[:, :, sj] = d_block
            delta_p[:, ri] = row

        o = self.w_o(o_heads.reshape(batch, n, self.heads * self.d_h))
        p_next = self.pair_norm(p_dyn + delta_p)
        if return_attention:
            with torch.no_grad():
                # Per-head entropy / mass stats over allowed senders.
                pair_mask = island_mask.view(1, n, 1, n).expand_as(alpha)
                alpha_safe = alpha.clamp_min(1e-12)
                ent = -(alpha_safe * alpha_safe.log()).sum(dim=-1)  # B,N,H
                row_ok = island_mask.any(dim=-1)  # (N,)
                ent = ent.masked_fill(~row_ok.view(1, n, 1), float("nan"))
                attn_info = {
                    "alpha_mean": float(alpha[pair_mask].mean()) if pair_mask.any() else float("nan"),
                    "alpha_max": float(alpha[pair_mask].max()) if pair_mask.any() else float("nan"),
                    "entropy_mean": float(torch.nanmean(ent)),
                    "row_sum_mean": float(alpha.sum(dim=-1).mean()),
                    "n_nan_alpha": int(torch.isnan(alpha).sum()),
                    "p_dyn_norm": float(p_dyn.norm()),
                    "r_fixed_norm": float(r.norm()),
                    "delta_p_norm": float(delta_p.norm()),
                    "o_norm": float(o.norm()),
                }
            if squeeze:
                return o.squeeze(0), p_next.squeeze(0), attn_info
            return o, p_next, attn_info
        if squeeze:
            return o.squeeze(0), p_next.squeeze(0)
        return o, p_next


class CompositeLayer(nn.Module):
    def __init__(
        self,
        d: int,
        d_e: int,
        d_p: int,
        heads: int,
        d_h: int,
        *,
        rpe_dim: int | None = None,
    ) -> None:
        super().__init__()
        # Only input RPE width changes across A0–A3; GRIT math is otherwise unchanged.
        c = int(rpe_dim) if rpe_dim is not None else int(active_rpe_dim() or RPE_DIM)
        self.rpe_dim = c
        self.mpnn = OneHopMpnn(d, d_e)
        self.grit = TypePairGrit(d, d_p, heads, d_h, d_p + c)
        self.norm = nn.LayerNorm(d)

    def forward(
        self,
        h: torch.Tensor,
        z_edge: torch.Tensor,
        edge_index: torch.Tensor,
        p_dyn: torch.Tensor,
        r_fixed: torch.Tensor,
        types: torch.Tensor,
        island_mask: torch.Tensor,
        ground_index: int,
        *,
        return_intermediates: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, dict]:
        squeeze = h.dim() == 2
        g_full = self.mpnn(h, edge_index, z_edge)
        if squeeze:
            g_phys = g_full[:ground_index]
            grit_out = self.grit(
                g_phys, p_dyn, r_fixed, types, island_mask, return_attention=return_intermediates
            )
            if return_intermediates:
                o, p_next, attn = grit_out
            else:
                o, p_next = grit_out
                attn = None
            h_ground = h[ground_index : ground_index + 1]
            pre_norm = h[:ground_index] + o
            h_phys = self.norm(pre_norm)
            out_h = torch.cat([h_phys, h_ground], dim=0)
            if return_intermediates:
                with torch.no_grad():
                    info = {
                        "g_phys_norm": float(g_phys.norm()),
                        "o_norm": float(o.norm()),
                        "h_phys_norm": float(h_phys.norm()),
                        "h_phys": h_phys.detach(),
                        "pre_norm_norm": float(pre_norm.norm()),
                        "p_dyn_in_norm": float(p_dyn.norm()),
                        "p_dyn_out_norm": float(p_next.norm()),
                        "attention": attn,
                    }
                return out_h, p_next, info
            return out_h, p_next
        g_phys = g_full[:, :ground_index]
        grit_out = self.grit(
            g_phys, p_dyn, r_fixed, types, island_mask, return_attention=return_intermediates
        )
        if return_intermediates:
            o, p_next, attn = grit_out
        else:
            o, p_next = grit_out
            attn = None
        h_ground = h[:, ground_index : ground_index + 1]
        pre_norm = h[:, :ground_index] + o
        h_phys = self.norm(pre_norm)
        out_h = torch.cat([h_phys, h_ground], dim=1)
        if return_intermediates:
            with torch.no_grad():
                info = {
                    "g_phys_norm": float(g_phys.norm()),
                    "o_norm": float(o.norm()),
                    "h_phys_norm": float(h_phys.norm()),
                    "h_phys": h_phys.detach(),
                    "pre_norm_norm": float(pre_norm.norm()),
                    "p_dyn_in_norm": float(p_dyn.norm()),
                    "p_dyn_out_norm": float(p_next.norm()),
                    "attention": attn,
                }
            return out_h, p_next, info
        return out_h, p_next
