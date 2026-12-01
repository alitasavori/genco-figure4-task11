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
        return_pathway_parts: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, dict]:
        """``g`` is ``(N, d)`` or ``(B, N, d)``; ``p_dyn`` matches with leading batch if present.

        When ``return_attention=True``, also returns a diagnostics dict (eval-only hook;
        default False — no training-path change).
        When ``return_pathway_parts=True``, the diagnostics dict also includes dense
        ``ew`` / ``eb`` / ``logits`` / ``pair_value_messages`` tensors for RPE probes.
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
        want_parts = bool(return_pathway_parts)
        d_p = int(p_dyn.shape[-1])
        ew_full = (
            g.new_zeros((batch, n, n, self.heads, self.d_h)) if want_parts else None
        )
        eb_full = (
            g.new_zeros((batch, n, n, self.heads, self.d_h)) if want_parts else None
        )
        msg_full = (
            g.new_zeros((batch, n, n, self.heads, self.d_h)) if want_parts else None
        )
        # Post-projection fixed vs dynamic contributions (same W_ew / W_eb).
        ew_dyn_full = (
            g.new_zeros((batch, n, n, self.heads, self.d_h)) if want_parts else None
        )
        ew_fix_full = (
            g.new_zeros((batch, n, n, self.heads, self.d_h)) if want_parts else None
        )
        eb_dyn_full = (
            g.new_zeros((batch, n, n, self.heads, self.d_h)) if want_parts else None
        )
        eb_fix_full = (
            g.new_zeros((batch, n, n, self.heads, self.d_h)) if want_parts else None
        )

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
                if want_parts:
                    assert ew_full is not None and eb_full is not None
                    ew_row = ew_full[:, ri]
                    ew_row[:, :, sj] = ew
                    ew_full[:, ri] = ew_row
                    eb_row = eb_full[:, ri]
                    eb_row[:, :, sj] = eb
                    eb_full[:, ri] = eb_row
                    # Split η = [p_dyn | r_fixed] after the shared linear maps.
                    p_b = p_dyn[:, ri][:, :, sj]
                    r_b = r[:, ri][:, :, sj]
                    ew_d = torch.einsum("bije,hae->bijha", p_b, self.w_ew[..., :d_p])
                    ew_f = torch.einsum("bije,hae->bijha", r_b, self.w_ew[..., d_p:])
                    eb_d = torch.einsum("bije,hae->bijha", p_b, self.w_eb[..., :d_p])
                    eb_f = torch.einsum("bije,hae->bijha", r_b, self.w_eb[..., d_p:])
                    assert (
                        ew_dyn_full is not None
                        and ew_fix_full is not None
                        and eb_dyn_full is not None
                        and eb_fix_full is not None
                    )
                    row = ew_dyn_full[:, ri]
                    row[:, :, sj] = ew_d
                    ew_dyn_full[:, ri] = row
                    row = ew_fix_full[:, ri]
                    row[:, :, sj] = ew_f
                    ew_fix_full[:, ri] = row
                    row = eb_dyn_full[:, ri]
                    row[:, :, sj] = eb_d
                    eb_dyn_full[:, ri] = row
                    row = eb_fix_full[:, ri]
                    row[:, :, sj] = eb_f
                    eb_fix_full[:, ri] = row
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
            if want_parts:
                assert msg_full is not None
                msg_row = msg_full[:, ri]
                msg_row[:, :, sj] = message
                msg_full[:, ri] = msg_row
            o_heads[:, ri] = o_heads[:, ri] + torch.einsum("bihj,bijhd->bihd", alpha_b, message)
            d_block = self.w_eo(c.reshape(batch, int(ri.numel()), int(sj.numel()), self.heads * self.d_h))
            row = delta_p[:, ri]
            row[:, :, sj] = d_block
            delta_p[:, ri] = row

        o = self.w_o(o_heads.reshape(batch, n, self.heads * self.d_h))
        p_next = self.pair_norm(p_dyn + delta_p)
        if return_attention or want_parts:
            with torch.no_grad():
                # Per-head entropy / mass stats over allowed senders.
                pair_mask = island_mask.view(1, n, 1, n).expand_as(alpha)
                alpha_safe = alpha.clamp_min(1e-12)
                ent = -(alpha_safe * alpha_safe.log()).sum(dim=-1)  # B,N,H
                row_ok = island_mask.any(dim=-1)  # (N,)
                ent = ent.masked_fill(~row_ok.view(1, n, 1), float("nan"))
                attn_info: dict = {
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
                if want_parts:
                    attn_info["ew"] = ew_full.detach() if ew_full is not None else None
                    attn_info["eb"] = eb_full.detach() if eb_full is not None else None
                    attn_info["ew_dyn"] = (
                        ew_dyn_full.detach() if ew_dyn_full is not None else None
                    )
                    attn_info["ew_fixed"] = (
                        ew_fix_full.detach() if ew_fix_full is not None else None
                    )
                    attn_info["eb_dyn"] = (
                        eb_dyn_full.detach() if eb_dyn_full is not None else None
                    )
                    attn_info["eb_fixed"] = (
                        eb_fix_full.detach() if eb_fix_full is not None else None
                    )
                    attn_info["logits"] = logits.detach()
                    attn_info["pair_value_messages"] = (
                        msg_full.detach() if msg_full is not None else None
                    )
                    attn_info["p_dyn"] = p_dyn.detach()
                    attn_info["r_fixed"] = r.detach()
                    attn_info["d_p"] = int(d_p)
                    # Frobenius norms after W_ew / W_eb (fixed vs dynamic).
                    def _nrm(t: torch.Tensor | None) -> float:
                        return float(t.norm()) if t is not None else float("nan")

                    attn_info["ew_dyn_norm"] = _nrm(ew_dyn_full)
                    attn_info["ew_fixed_norm"] = _nrm(ew_fix_full)
                    attn_info["eb_dyn_norm"] = _nrm(eb_dyn_full)
                    attn_info["eb_fixed_norm"] = _nrm(eb_fix_full)
                    attn_info["ratio_ew_dyn_over_fixed"] = (
                        attn_info["ew_dyn_norm"]
                        / max(attn_info["ew_fixed_norm"], 1e-12)
                    )
                    attn_info["ratio_eb_dyn_over_fixed"] = (
                        attn_info["eb_dyn_norm"]
                        / max(attn_info["eb_fixed_norm"], 1e-12)
                    )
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
                g_phys,
                p_dyn,
                r_fixed,
                types,
                island_mask,
                return_attention=return_intermediates,
                return_pathway_parts=return_intermediates,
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
            g_phys,
            p_dyn,
            r_fixed,
            types,
            island_mask,
            return_attention=return_intermediates,
            return_pathway_parts=return_intermediates,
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


class DualResidualCompositeLayer(nn.Module):
    """A7 — independent residual pathways (no Transformer FFN).

    ``ΔH_local = MPNN(H)`` treated as a correction; ``G = LN_local(H + ΔH_local)``;
    ``O = GRIT(G, P, R)``; ``H' = LN_global(G + O)``. Independent LN params.
    Uses A5 RPE without channel std (configured by the arch variant).
    """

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
        c = int(rpe_dim) if rpe_dim is not None else int(active_rpe_dim() or RPE_DIM)
        self.rpe_dim = c
        self.mpnn = OneHopMpnn(d, d_e)
        self.grit = TypePairGrit(d, d_p, heads, d_h, d_p + c)
        self.norm_local = nn.LayerNorm(d)
        self.norm_global = nn.LayerNorm(d)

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
        # MPNN returns an updated embedding; treat (mpnn - h) as ΔH_local.
        h_mp = self.mpnn(h, edge_index, z_edge)
        if squeeze:
            dh_local = h_mp[:ground_index] - h[:ground_index]
            g_phys = self.norm_local(h[:ground_index] + dh_local)
            grit_out = self.grit(
                g_phys,
                p_dyn,
                r_fixed,
                types,
                island_mask,
                return_attention=return_intermediates,
                return_pathway_parts=return_intermediates,
            )
            if return_intermediates:
                o, p_next, attn = grit_out
            else:
                o, p_next = grit_out
                attn = None
            h_ground = h[ground_index : ground_index + 1]
            h_phys = self.norm_global(g_phys + o)
            out_h = torch.cat([h_phys, h_ground], dim=0)
            if return_intermediates:
                with torch.no_grad():
                    cos = float(
                        torch.nn.functional.cosine_similarity(
                            dh_local.reshape(1, -1), o.reshape(1, -1)
                        ).item()
                    )
                    info = {
                        "dh_local_norm": float(dh_local.norm()),
                        "g_phys_norm": float(g_phys.norm()),
                        "o_norm": float(o.norm()),
                        "h_phys_norm": float(h_phys.norm()),
                        "h_phys": h_phys.detach(),
                        "mpnn_grit_cosine": cos,
                        "p_dyn_in_norm": float(p_dyn.norm()),
                        "p_dyn_out_norm": float(p_next.norm()),
                        "attention": attn,
                        "pathway": "dual_residual",
                    }
                return out_h, p_next, info
            return out_h, p_next
        dh_local = h_mp[:, :ground_index] - h[:, :ground_index]
        g_phys = self.norm_local(h[:, :ground_index] + dh_local)
        grit_out = self.grit(
            g_phys,
            p_dyn,
            r_fixed,
            types,
            island_mask,
            return_attention=return_intermediates,
            return_pathway_parts=return_intermediates,
        )
        if return_intermediates:
            o, p_next, attn = grit_out
        else:
            o, p_next = grit_out
            attn = None
        h_ground = h[:, ground_index : ground_index + 1]
        h_phys = self.norm_global(g_phys + o)
        out_h = torch.cat([h_phys, h_ground], dim=1)
        if return_intermediates:
            with torch.no_grad():
                cos = float(
                    torch.nn.functional.cosine_similarity(
                        dh_local.reshape(1, -1), o.reshape(1, -1)
                    ).item()
                )
                info = {
                    "dh_local_norm": float(dh_local.norm()),
                    "g_phys_norm": float(g_phys.norm()),
                    "o_norm": float(o.norm()),
                    "h_phys_norm": float(h_phys.norm()),
                    "h_phys": h_phys.detach(),
                    "mpnn_grit_cosine": cos,
                    "p_dyn_in_norm": float(p_dyn.norm()),
                    "p_dyn_out_norm": float(p_next.norm()),
                    "attention": attn,
                    "pathway": "dual_residual",
                }
            return out_h, p_next, info
        return out_h, p_next


class SignedElectricalAgg(nn.Module):
    """A11 / A11b — signed unnormalized electrical aggregation alongside GRIT.

    No softmax on electrical coeffs; signed; island-masked; excludes VG (operates
    on physical buses only). Conservative near-zero init. Output concatenated
    with GRIT ``o`` then mixed by ``W_O``. No degree/size normalization.
    A11b: complex-mult inductive bias on paired Re/Im RPE channels.
    """

    def __init__(self, d: int, rpe_dim: int, *, complex_bias: bool = False) -> None:
        super().__init__()
        self.d = d
        self.rpe_dim = int(rpe_dim)
        self.complex_bias = bool(complex_bias)
        self.w_v = nn.Linear(d, d, bias=False)
        # Map electrical scalar (from RPE) → signed coeff; start near zero.
        self.w_e = nn.Linear(self.rpe_dim, 1, bias=False)
        nn.init.zeros_(self.w_e.weight)
        if self.complex_bias:
            # Paired Re/Im channels: 3 complex coeffs from (VI, II, VV).
            n_pair = max(1, self.rpe_dim // 2)
            self.w_c = nn.Parameter(torch.zeros(n_pair, 2, 2))
        else:
            self.register_parameter("w_c", None)

    def _elec_coeff(self, r_fixed: torch.Tensor) -> torch.Tensor:
        """``r_fixed`` is ``(N,N,C)`` or ``(B,N,N,C)`` → signed coeffs ``(..., N, N)``."""
        if self.complex_bias and self.w_c is not None and r_fixed.shape[-1] >= 2:
            # Complex-mult bias: for each Re/Im pair, apply 2×2 [[a,-b],[b,a]].
            squeeze = r_fixed.dim() == 3
            r = r_fixed.unsqueeze(0) if squeeze else r_fixed
            b, n, _, c = r.shape
            n_pair = min(self.w_c.shape[0], c // 2)
            parts = []
            for p in range(n_pair):
                re = r[..., 2 * p]
                im = r[..., 2 * p + 1]
                a = self.w_c[p, 0, 0]
                bb = self.w_c[p, 1, 0]  # imag weight
                # (a+jb)(re+j im) → real part as coeff contribution
                parts.append(a * re - bb * im)
            coeff = torch.stack(parts, dim=-1).sum(dim=-1)  # B,N,N
            # Also add residual linear map for unused channels / stability.
            coeff = coeff + self.w_e(r).squeeze(-1)
            return coeff.squeeze(0) if squeeze else coeff
        return self.w_e(r_fixed).squeeze(-1)

    def forward(
        self,
        g: torch.Tensor,
        r_fixed: torch.Tensor,
        island_mask: torch.Tensor,
    ) -> torch.Tensor:
        squeeze = g.dim() == 2
        if squeeze:
            g = g.unsqueeze(0)
        batch, n, _ = g.shape
        if r_fixed.dim() == 3:
            r = r_fixed.unsqueeze(0).expand(batch, -1, -1, -1)
        else:
            r = r_fixed
        coeff = self._elec_coeff(r)  # B,N,N
        mask = island_mask.view(1, n, n)
        coeff = coeff.masked_fill(~mask, 0.0)
        v = self.w_v(g)  # B,N,d
        # Signed sum_j e_ij v_j  — no softmax, no degree norm.
        out = torch.einsum("bij,bjd->bid", coeff, v)
        return out.squeeze(0) if squeeze else out


class SignedGritCompositeLayer(nn.Module):
    """Baseline CompositeLayer + A11/A11b signed electrical branch (concat → W_O)."""

    def __init__(
        self,
        d: int,
        d_e: int,
        d_p: int,
        heads: int,
        d_h: int,
        *,
        rpe_dim: int | None = None,
        complex_bias: bool = False,
        dual_residual: bool = False,
    ) -> None:
        super().__init__()
        c = int(rpe_dim) if rpe_dim is not None else int(active_rpe_dim() or RPE_DIM)
        self.rpe_dim = c
        if dual_residual:
            self.inner: nn.Module = DualResidualCompositeLayer(
                d, d_e, d_p, heads, d_h, rpe_dim=c
            )
        else:
            self.inner = CompositeLayer(d, d_e, d_p, heads, d_h, rpe_dim=c)
        self.signed = SignedElectricalAgg(d, c, complex_bias=complex_bias)
        self.w_mix = nn.Linear(2 * d, d, bias=False)
        nn.init.xavier_uniform_(self.w_mix.weight)
        # Conservative: bias toward GRIT half initially.
        with torch.no_grad():
            self.w_mix.weight.zero_()
            self.w_mix.weight[:, :d] = torch.eye(d)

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
        # Run inner layer but intercept grit output by recomputing mix on physical buses.
        # Simpler: call grit path manually via inner's modules when possible.
        if isinstance(self.inner, DualResidualCompositeLayer):
            return self._forward_dual(
                h, z_edge, edge_index, p_dyn, r_fixed, types, island_mask, ground_index,
                return_intermediates=return_intermediates,
            )
        return self._forward_base(
            h, z_edge, edge_index, p_dyn, r_fixed, types, island_mask, ground_index,
            return_intermediates=return_intermediates,
        )

    def _forward_base(
        self,
        h, z_edge, edge_index, p_dyn, r_fixed, types, island_mask, ground_index,
        *,
        return_intermediates: bool,
    ):
        layer: CompositeLayer = self.inner  # type: ignore[assignment]
        squeeze = h.dim() == 2
        g_full = layer.mpnn(h, edge_index, z_edge)
        if squeeze:
            g_phys = g_full[:ground_index]
            grit_out = layer.grit(
                g_phys, p_dyn, r_fixed, types, island_mask,
                return_attention=return_intermediates,
                return_pathway_parts=return_intermediates,
            )
            if return_intermediates:
                o, p_next, attn = grit_out
            else:
                o, p_next = grit_out
                attn = None
            o_s = self.signed(g_phys, r_fixed, island_mask)
            o_mix = self.w_mix(torch.cat([o, o_s], dim=-1))
            h_ground = h[ground_index : ground_index + 1]
            h_phys = layer.norm(h[:ground_index] + o_mix)
            out_h = torch.cat([h_phys, h_ground], dim=0)
            if return_intermediates:
                with torch.no_grad():
                    info = {
                        "g_phys_norm": float(g_phys.norm()),
                        "o_norm": float(o.norm()),
                        "o_signed_norm": float(o_s.norm()),
                        "o_mix_norm": float(o_mix.norm()),
                        "h_phys_norm": float(h_phys.norm()),
                        "h_phys": h_phys.detach(),
                        "attention": attn,
                        "pathway": "signed_elec",
                    }
                return out_h, p_next, info
            return out_h, p_next
        g_phys = g_full[:, :ground_index]
        grit_out = layer.grit(
            g_phys, p_dyn, r_fixed, types, island_mask,
            return_attention=return_intermediates,
            return_pathway_parts=return_intermediates,
        )
        if return_intermediates:
            o, p_next, attn = grit_out
        else:
            o, p_next = grit_out
            attn = None
        o_s = self.signed(g_phys, r_fixed, island_mask)
        o_mix = self.w_mix(torch.cat([o, o_s], dim=-1))
        h_ground = h[:, ground_index : ground_index + 1]
        h_phys = layer.norm(h[:, :ground_index] + o_mix)
        out_h = torch.cat([h_phys, h_ground], dim=1)
        if return_intermediates:
            with torch.no_grad():
                info = {
                    "g_phys_norm": float(g_phys.norm()),
                    "o_norm": float(o.norm()),
                    "o_signed_norm": float(o_s.norm()),
                    "o_mix_norm": float(o_mix.norm()),
                    "h_phys_norm": float(h_phys.norm()),
                    "h_phys": h_phys.detach(),
                    "attention": attn,
                    "pathway": "signed_elec",
                }
            return out_h, p_next, info
        return out_h, p_next

    def _forward_dual(
        self,
        h, z_edge, edge_index, p_dyn, r_fixed, types, island_mask, ground_index,
        *,
        return_intermediates: bool,
    ):
        # Named experiments do not combine A7+A11 initially; keep path for scaffolding.
        layer: DualResidualCompositeLayer = self.inner  # type: ignore[assignment]
        squeeze = h.dim() == 2
        h_mp = layer.mpnn(h, edge_index, z_edge)
        if squeeze:
            dh_local = h_mp[:ground_index] - h[:ground_index]
            g_phys = layer.norm_local(h[:ground_index] + dh_local)
            grit_out = layer.grit(
                g_phys, p_dyn, r_fixed, types, island_mask,
                return_attention=return_intermediates,
                return_pathway_parts=return_intermediates,
            )
            if return_intermediates:
                o, p_next, attn = grit_out
            else:
                o, p_next = grit_out
                attn = None
            o_s = self.signed(g_phys, r_fixed, island_mask)
            o_mix = self.w_mix(torch.cat([o, o_s], dim=-1))
            h_phys = layer.norm_global(g_phys + o_mix)
            out_h = torch.cat([h_phys, h[ground_index : ground_index + 1]], dim=0)
            if return_intermediates:
                return out_h, p_next, {"attention": attn, "pathway": "dual+signed"}
            return out_h, p_next
        dh_local = h_mp[:, :ground_index] - h[:, :ground_index]
        g_phys = layer.norm_local(h[:, :ground_index] + dh_local)
        grit_out = layer.grit(
            g_phys, p_dyn, r_fixed, types, island_mask,
            return_attention=return_intermediates,
            return_pathway_parts=return_intermediates,
        )
        if return_intermediates:
            o, p_next, attn = grit_out
        else:
            o, p_next = grit_out
            attn = None
        o_s = self.signed(g_phys, r_fixed, island_mask)
        o_mix = self.w_mix(torch.cat([o, o_s], dim=-1))
        h_phys = layer.norm_global(g_phys + o_mix)
        out_h = torch.cat([h_phys, h[:, ground_index : ground_index + 1]], dim=1)
        if return_intermediates:
            return out_h, p_next, {"attention": attn, "pathway": "dual+signed"}
        return out_h, p_next


def make_composite_layer(
    d: int,
    d_e: int,
    d_p: int,
    heads: int,
    d_h: int,
    *,
    rpe_dim: int | None = None,
    dual_residual: bool = False,
    signed_elec: bool = False,
    signed_complex: bool = False,
) -> nn.Module:
    """Factory for baseline / A7 / A11 / A11b composite layers (no silent mixes)."""
    if signed_elec:
        return SignedGritCompositeLayer(
            d, d_e, d_p, heads, d_h,
            rpe_dim=rpe_dim,
            complex_bias=signed_complex,
            dual_residual=dual_residual,
        )
    if dual_residual:
        return DualResidualCompositeLayer(d, d_e, d_p, heads, d_h, rpe_dim=rpe_dim)
    return CompositeLayer(d, d_e, d_p, heads, d_h, rpe_dim=rpe_dim)
