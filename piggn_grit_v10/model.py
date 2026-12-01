"""PI-GNN–GRIT foundation model (Version 1.0)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from piggn_grit_v10.graph import TYPE_PQ, TYPE_PV, TYPE_SLACK, PowerFlowGraph
from piggn_grit_v10.layers import CompositeLayer, MlpGelu
from piggn_grit_v10.rpe import DEFAULT_RPE_VARIANT, active_rpe_dim, rpe_channels_for_variant


@dataclass
class PiGnnGritConfig:
    d: int = 128
    d_e: int = 32
    d_p: int = 128
    k_layers: int = 3
    heads: int = 8
    # Input RPE width (6 for A0/A1/A3, 12 for A2). Default follows active/default variant.
    rpe_dim: int = 0

    def __post_init__(self) -> None:
        if int(self.rpe_dim) <= 0:
            self.rpe_dim = int(active_rpe_dim() or rpe_channels_for_variant(DEFAULT_RPE_VARIANT))

    @property
    def d_h(self) -> int:
        return self.d // self.heads


class PiGnnGritV10(nn.Module):
    def __init__(self, config: PiGnnGritConfig | None = None) -> None:
        super().__init__()
        self.cfg = config or PiGnnGritConfig()
        d = self.cfg.d
        rpe_dim = int(self.cfg.rpe_dim)
        self.enc_pq = MlpGelu(4, d, hidden=d, layers=2)
        self.enc_pv = MlpGelu(4, d, hidden=d, layers=2)
        self.enc_slack = MlpGelu(4, d, hidden=d, layers=2)
        self.enc_ground = MlpGelu(2, d, hidden=d, layers=2)
        self.enc_edge = MlpGelu(2, self.cfg.d_e, hidden=self.cfg.d_e, layers=2)
        self.enc_pair = MlpGelu(rpe_dim, self.cfg.d_p, hidden=self.cfg.d_p, layers=2)
        self.layers = nn.ModuleList(
            [
                CompositeLayer(
                    d, self.cfg.d_e, self.cfg.d_p, self.cfg.heads, self.cfg.d_h, rpe_dim=rpe_dim
                )
                for _ in range(self.cfg.k_layers)
            ]
        )
        self.dec_pq = MlpGelu(d, 2, hidden=d, layers=3)
        self.dec_pv = MlpGelu(d, 2, hidden=d, layers=3)
        self.dec_slack = MlpGelu(d, 2, hidden=d, layers=3)
        # Spec §10: decoders predict *corrections* to x0. Zero the final Linear so
        # at init pred == x0 (PBL ~ x0 PBL), not random V*exp(δ)/Δθ that start
        # ~2x worse than the physically motivated init (Colab: ep1 val_pbl~1.0 > x0~0.7).
        self._zero_init_decoder_heads()

    def _zero_init_decoder_heads(self) -> None:
        """Near-zero final Linear: pred≈x0 at init, but tiny weights keep ∂L/∂h alive."""
        for dec in (self.dec_pq, self.dec_pv, self.dec_slack):
            last = dec.net[-1]
            if isinstance(last, nn.Linear):
                nn.init.normal_(last.weight, mean=0.0, std=1e-4)
                if last.bias is not None:
                    nn.init.zeros_(last.bias)

    def encode_nodes(self, x0: torch.Tensor, types: torch.Tensor) -> torch.Tensor:
        """``x0`` is ``(N, 4)`` or ``(B, N, 4)``."""
        if x0.dim() == 2:
            n = x0.shape[0]
            h = x0.new_zeros((n, self.cfg.d))
            for t, enc in (
                (TYPE_PQ, self.enc_pq),
                (TYPE_PV, self.enc_pv),
                (TYPE_SLACK, self.enc_slack),
            ):
                mask = types == t
                if mask.any():
                    h[mask] = enc(x0[mask])
            return h
        batch, n, _ = x0.shape
        h = x0.new_zeros((batch, n, self.cfg.d))
        for t, enc in (
            (TYPE_PQ, self.enc_pq),
            (TYPE_PV, self.enc_pv),
            (TYPE_SLACK, self.enc_slack),
        ):
            mask = types == t
            if mask.any():
                flat = x0[:, mask].reshape(-1, 4)
                h[:, mask] = enc(flat).reshape(batch, int(mask.sum()), self.cfg.d)
        return h

    def decode(self, h: torch.Tensor, x0: torch.Tensor, types: torch.Tensor) -> torch.Tensor:
        """``h``/``x0`` are ``(N, *)`` or ``(B, N, *)``."""
        out = x0.clone()
        pq, pv, slack = types == TYPE_PQ, types == TYPE_PV, types == TYPE_SLACK
        if h.dim() == 2:
            if pq.any():
                d_v, d_th = self.dec_pq(h[pq]).unbind(-1)
                out[pq, 2] = x0[pq, 2] * torch.exp(d_v)
                out[pq, 3] = x0[pq, 3] + d_th
            if pv.any():
                d_q, d_th = self.dec_pv(h[pv]).unbind(-1)
                out[pv, 1] = x0[pv, 1] + d_q
                out[pv, 3] = x0[pv, 3] + d_th
            if slack.any():
                d_p, d_q = self.dec_slack(h[slack]).unbind(-1)
                out[slack, 0] = x0[slack, 0] + d_p
                out[slack, 1] = x0[slack, 1] + d_q
            return out
        batch = h.shape[0]
        if pq.any():
            n_pq = int(pq.sum())
            d_v, d_th = self.dec_pq(h[:, pq].reshape(-1, self.cfg.d)).reshape(batch, n_pq, 2).unbind(-1)
            out[:, pq, 2] = x0[:, pq, 2] * torch.exp(d_v)
            out[:, pq, 3] = x0[:, pq, 3] + d_th
        if pv.any():
            n_pv = int(pv.sum())
            d_q, d_th = self.dec_pv(h[:, pv].reshape(-1, self.cfg.d)).reshape(batch, n_pv, 2).unbind(-1)
            out[:, pv, 1] = x0[:, pv, 1] + d_q
            out[:, pv, 3] = x0[:, pv, 3] + d_th
        if slack.any():
            n_s = int(slack.sum())
            d_p, d_q = self.dec_slack(h[:, slack].reshape(-1, self.cfg.d)).reshape(batch, n_s, 2).unbind(-1)
            out[:, slack, 0] = x0[:, slack, 0] + d_p
            out[:, slack, 1] = x0[:, slack, 1] + d_q
        return out

    def _trunk(
        self,
        x0: torch.Tensor,
        types: torch.Tensor,
        edge_attr: torch.Tensor,
        edge_index: torch.Tensor,
        spectral_rpe: torch.Tensor,
        island_mask: torch.Tensor,
        ground_index: int,
        num_buses: int,
        *,
        return_intermediates: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict]:
        batched = x0.dim() == 3
        h_phys = self.encode_nodes(x0, types)
        if batched:
            batch = x0.shape[0]
            h_g = self.enc_ground(x0.new_zeros((batch, 2)))
            h = torch.cat([h_phys, h_g.unsqueeze(1)], dim=1)
            p_dyn = self.enc_pair(spectral_rpe).unsqueeze(0).expand(batch, -1, -1, -1).contiguous()
        else:
            h_g = self.enc_ground(x0.new_tensor([0.0, 0.0]))
            h = torch.cat([h_phys, h_g.unsqueeze(0)], dim=0)
            p_dyn = self.enc_pair(spectral_rpe)
        z_edge = self.enc_edge(edge_attr)
        r_fixed = spectral_rpe
        layer_infos: list[dict] = []
        for layer in self.layers:
            out = layer(
                h,
                z_edge,
                edge_index,
                p_dyn,
                r_fixed,
                types,
                island_mask,
                ground_index,
                return_intermediates=return_intermediates,
            )
            if return_intermediates:
                h, p_dyn, info = out
                layer_infos.append(info)
            else:
                h, p_dyn = out
        if batched:
            pred = self.decode(h[:, :num_buses], x0, types)
        else:
            pred = self.decode(h[:num_buses], x0, types)
        if return_intermediates:
            with torch.no_grad():
                extras = {
                    "h_phys0_norm": float(h_phys.norm()),
                    "p_dyn0_norm": float(
                        self.enc_pair(spectral_rpe).norm()
                        if not batched
                        else self.enc_pair(spectral_rpe).norm()
                    ),
                    "r_fixed_norm": float(r_fixed.norm()),
                    "z_edge_norm": float(z_edge.norm()),
                    "layers": layer_infos,
                }
            return pred, extras
        return pred

    def forward(
        self, data: PowerFlowGraph, *, return_intermediates: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict]:
        return self._trunk(
            data.x0,
            data.types,
            data.edge_attr,
            data.edge_index,
            data.spectral_rpe,
            data.island_mask,
            data.ground_index,
            data.num_buses,
            return_intermediates=return_intermediates,
        )

    def forward_batch(
        self,
        *,
        x0: torch.Tensor,
        types: torch.Tensor,
        edge_attr: torch.Tensor,
        edge_index: torch.Tensor,
        spectral_rpe: torch.Tensor,
        island_mask: torch.Tensor,
        ground_index: int,
        num_buses: int,
        return_intermediates: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict]:
        """Same-topology batch: ``x0`` is ``(B, N, 4)``; topology tensors are shared."""
        if x0.dim() != 3:
            raise ValueError(f"forward_batch expects x0 (B, N, 4), got {tuple(x0.shape)}")
        return self._trunk(
            x0,
            types,
            edge_attr,
            edge_index,
            spectral_rpe,
            island_mask,
            ground_index,
            num_buses,
            return_intermediates=return_intermediates,
        )

    @staticmethod
    def count_parameters() -> int:
        cfg = PiGnnGritConfig()
        return sum(p.numel() for p in PiGnnGritV10(cfg).parameters())
