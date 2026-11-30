"""MPNN and type-pair GRIT composite blocks (Version 1.0).

Supports single-graph ``(N, d)`` and same-topology batched ``(B, N, d)`` tensors.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_TYPE_PAIRS = 9
RPE_DIM = 6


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
        g = g.clone()
        g[:, ground] = h[:, ground]
        return g.squeeze(0) if squeeze else g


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

    @staticmethod
    def _pair_index(types: torch.Tensor) -> torch.Tensor:
        n = types.numel()
        t_i = types.view(n, 1).expand(n, n)
        t_j = types.view(1, n).expand(n, n)
        return t_i * 3 + t_j

    def forward(
        self,
        g: torch.Tensor,
        p_dyn: torch.Tensor,
        r_fixed: torch.Tensor,
        types: torch.Tensor,
        island_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``g`` is ``(N, d)`` or ``(B, N, d)``; ``p_dyn`` matches with leading batch if present."""
        squeeze = g.dim() == 2
        if squeeze:
            g = g.unsqueeze(0)
            p_dyn = p_dyn.unsqueeze(0)
        batch, n, _ = g.shape
        pair_ij = self._pair_index(types)
        if r_fixed.dim() == 3:
            r = r_fixed.unsqueeze(0).expand(batch, -1, -1, -1)
        else:
            r = r_fixed
        eta = torch.cat([p_dyn, r], dim=-1)

        wq, wk, wv = self.w_q[pair_ij], self.w_k[pair_ij], self.w_v[pair_ij]
        q = torch.einsum("bid,ijhad->bijha", g, wq)
        k = torch.einsum("bjd,ijhad->bijha", g, wk)
        v = torch.einsum("bjd,ijhad->bijha", g, wv)
        ew = torch.einsum("bije,hae->bijha", eta, self.w_ew)
        eb = torch.einsum("bije,hae->bijha", eta, self.w_eb)

        u = (q + k) * ew
        c = F.relu(signed_sqrt(u) + eb)

        logits = torch.einsum("bijha,hd->bijh", c, self.w_a.squeeze(1))
        logits = logits.permute(0, 1, 3, 2)
        logits = logits.masked_fill(~island_mask.view(1, n, 1, n), -1e9)
        alpha = torch.softmax(logits, dim=-1)
        alpha = torch.nan_to_num(alpha, nan=0.0)

        ev_term = torch.einsum("bijha,had->bijhd", c, self.w_ev)
        message = v + ev_term
        o_heads = torch.einsum("bihj,bijhd->bihd", alpha, message)
        o = self.w_o(o_heads.reshape(batch, n, self.heads * self.d_h))

        delta_p = self.w_eo(c.reshape(batch, n, n, self.heads * self.d_h))
        p_next = self.pair_norm(p_dyn + delta_p)
        if squeeze:
            return o.squeeze(0), p_next.squeeze(0)
        return o, p_next


class CompositeLayer(nn.Module):
    def __init__(self, d: int, d_e: int, d_p: int, heads: int, d_h: int) -> None:
        super().__init__()
        self.mpnn = OneHopMpnn(d, d_e)
        self.grit = TypePairGrit(d, d_p, heads, d_h, d_p + RPE_DIM)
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        squeeze = h.dim() == 2
        g_full = self.mpnn(h, edge_index, z_edge)
        if squeeze:
            g_phys = g_full[:ground_index]
            o, p_next = self.grit(g_phys, p_dyn, r_fixed, types, island_mask)
            h_ground = h[ground_index : ground_index + 1]
            h_phys = self.norm(h[:ground_index] + o)
            return torch.cat([h_phys, h_ground], dim=0), p_next
        g_phys = g_full[:, :ground_index]
        o, p_next = self.grit(g_phys, p_dyn, r_fixed, types, island_mask)
        h_ground = h[:, ground_index : ground_index + 1]
        h_phys = self.norm(h[:, :ground_index] + o)
        return torch.cat([h_phys, h_ground], dim=1), p_next
