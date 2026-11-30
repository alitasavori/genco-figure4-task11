"""PI-GNN–GRIT foundation model (Version 1.0)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from piggn_grit_v10.graph import TYPE_PQ, TYPE_PV, TYPE_SLACK, PowerFlowGraph
from piggn_grit_v10.layers import CompositeLayer, MlpGelu, RPE_DIM


@dataclass
class PiGnnGritConfig:
    d: int = 128
    d_e: int = 32
    d_p: int = 128
    k_layers: int = 3
    heads: int = 8

    @property
    def d_h(self) -> int:
        return self.d // self.heads


class PiGnnGritV10(nn.Module):
    def __init__(self, config: PiGnnGritConfig | None = None) -> None:
        super().__init__()
        self.cfg = config or PiGnnGritConfig()
        d = self.cfg.d
        self.enc_pq = MlpGelu(4, d, hidden=d, layers=2)
        self.enc_pv = MlpGelu(4, d, hidden=d, layers=2)
        self.enc_slack = MlpGelu(4, d, hidden=d, layers=2)
        self.enc_ground = MlpGelu(2, d, hidden=d, layers=2)
        self.enc_edge = MlpGelu(2, self.cfg.d_e, hidden=self.cfg.d_e, layers=2)
        self.enc_pair = MlpGelu(RPE_DIM, self.cfg.d_p, hidden=self.cfg.d_p, layers=2)
        self.layers = nn.ModuleList(
            [
                CompositeLayer(d, self.cfg.d_e, self.cfg.d_p, self.cfg.heads, self.cfg.d_h)
                for _ in range(self.cfg.k_layers)
            ]
        )
        self.dec_pq = MlpGelu(d, 2, hidden=d, layers=3)
        self.dec_pv = MlpGelu(d, 2, hidden=d, layers=3)
        self.dec_slack = MlpGelu(d, 2, hidden=d, layers=3)

    def encode_nodes(self, x0: torch.Tensor, types: torch.Tensor) -> torch.Tensor:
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

    def decode(self, h: torch.Tensor, x0: torch.Tensor, types: torch.Tensor) -> torch.Tensor:
        out = x0.clone()
        pq, pv, slack = types == TYPE_PQ, types == TYPE_PV, types == TYPE_SLACK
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

    def forward(self, data: PowerFlowGraph) -> torch.Tensor:
        h_phys = self.encode_nodes(data.x0, data.types)
        h_g = self.enc_ground(data.x0.new_tensor([0.0, 0.0]))
        h = torch.cat([h_phys, h_g.unsqueeze(0)], dim=0)
        z_edge = self.enc_edge(data.edge_attr)
        p_dyn = self.enc_pair(data.spectral_rpe)
        r_fixed = data.spectral_rpe
        for layer in self.layers:
            h, p_dyn = layer(
                h,
                z_edge,
                data.edge_index,
                p_dyn,
                r_fixed,
                data.types,
                data.island_mask,
                data.ground_index,
            )
        return self.decode(h[: data.num_buses], data.x0, data.types)

    @staticmethod
    def count_parameters() -> int:
        cfg = PiGnnGritConfig()
        return sum(p.numel() for p in PiGnnGritV10(cfg).parameters())