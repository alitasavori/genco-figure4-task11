"""PI-GNN–GRIT foundation model (Version 1.0 + next-gen A6–A13 hooks)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from piggn_grit_v10.arch_variants import (
    DEFAULT_ARCH_VARIANT,
    active_arch_flags,
    default_k_layers,
    normalize_arch_variant,
    parse_a8_beta,
    resolve_arch_flags,
)
from piggn_grit_v10.graph import TYPE_PQ, TYPE_PV, TYPE_SLACK, PowerFlowGraph
from piggn_grit_v10.layers import MlpGelu, make_composite_layer
from piggn_grit_v10.rpe import DEFAULT_RPE_VARIANT, active_rpe_dim, rpe_channels_for_variant


@dataclass
class PiGnnGritConfig:
    d: int = 128
    d_e: int = 32
    d_p: int = 128
    k_layers: int = 3
    heads: int = 8
    # Input RPE width (6 for A0/A1/A3/A5/A6, 12 for A2/A9a/A9b).
    rpe_dim: int = 0
    # Raw edge feature width before enc_edge (2 baseline, 6 for A10).
    edge_raw_dim: int = 2
    arch_variant: str = DEFAULT_ARCH_VARIANT
    dual_residual: bool = False
    intermediate_sup: bool = False
    signed_elec: bool = False
    signed_complex: bool = False
    a8_beta: tuple[float, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        self.arch_variant = normalize_arch_variant(self.arch_variant)
        if int(self.rpe_dim) <= 0:
            flags = resolve_arch_flags(self.arch_variant, k_layers=self.k_layers)
            self.rpe_dim = int(
                flags.rpe_channels
                or active_rpe_dim()
                or rpe_channels_for_variant(DEFAULT_RPE_VARIANT)
            )
        if int(self.edge_raw_dim) <= 0:
            self.edge_raw_dim = 2

    @property
    def d_h(self) -> int:
        return self.d // self.heads

    @classmethod
    def from_arch(
        cls,
        variant: str | None = None,
        *,
        k_layers: int | None = None,
        **overrides: Any,
    ) -> "PiGnnGritConfig":
        flags = resolve_arch_flags(variant, k_layers=k_layers)
        kw: dict[str, Any] = {
            "arch_variant": flags.variant,
            "k_layers": flags.k_layers,
            "rpe_dim": flags.rpe_channels,
            "edge_raw_dim": flags.edge_raw_dim,
            "dual_residual": flags.dual_residual,
            "intermediate_sup": flags.intermediate_sup,
            "signed_elec": flags.signed_elec,
            "signed_complex": flags.signed_complex,
            "a8_beta": flags.a8_beta,
        }
        kw.update(overrides)
        return cls(**kw)


class PiGnnGritV10(nn.Module):
    def __init__(self, config: PiGnnGritConfig | None = None) -> None:
        super().__init__()
        self.cfg = config or PiGnnGritConfig()
        d = self.cfg.d
        rpe_dim = int(self.cfg.rpe_dim)
        edge_raw = int(self.cfg.edge_raw_dim)
        self.enc_pq = MlpGelu(4, d, hidden=d, layers=2)
        self.enc_pv = MlpGelu(4, d, hidden=d, layers=2)
        self.enc_slack = MlpGelu(4, d, hidden=d, layers=2)
        self.enc_ground = MlpGelu(2, d, hidden=d, layers=2)
        self.enc_edge = MlpGelu(edge_raw, self.cfg.d_e, hidden=self.cfg.d_e, layers=2)
        self.enc_pair = MlpGelu(rpe_dim, self.cfg.d_p, hidden=self.cfg.d_p, layers=2)
        self.layers = nn.ModuleList(
            [
                make_composite_layer(
                    d,
                    self.cfg.d_e,
                    self.cfg.d_p,
                    self.cfg.heads,
                    self.cfg.d_h,
                    rpe_dim=rpe_dim,
                    dual_residual=bool(self.cfg.dual_residual),
                    signed_elec=bool(self.cfg.signed_elec),
                    signed_complex=bool(self.cfg.signed_complex),
                )
                for _ in range(self.cfg.k_layers)
            ]
        )
        self.dec_pq = MlpGelu(d, 2, hidden=d, layers=3)
        self.dec_pv = MlpGelu(d, 2, hidden=d, layers=3)
        self.dec_slack = MlpGelu(d, 2, hidden=d, layers=3)
        # A8: aux type-specific decoders after each layer (not used at inference).
        self.aux_decoders: nn.ModuleList | None = None
        if self.cfg.intermediate_sup:
            self.aux_decoders = nn.ModuleList(
                [
                    nn.ModuleDict(
                        {
                            "pq": MlpGelu(d, 2, hidden=d, layers=3),
                            "pv": MlpGelu(d, 2, hidden=d, layers=3),
                            "slack": MlpGelu(d, 2, hidden=d, layers=3),
                        }
                    )
                    for _ in range(self.cfg.k_layers)
                ]
            )
            for block in self.aux_decoders:
                for dec in block.values():
                    self._zero_init_one_decoder(dec)
        self._a8_beta = (
            tuple(float(x) for x in self.cfg.a8_beta)
            if self.cfg.a8_beta
            else (parse_a8_beta(self.cfg.k_layers) if self.cfg.intermediate_sup else tuple())
        )
        # Spec §10: decoders predict *corrections* to x0. Zero the final Linear so
        # at init pred == x0 (PBL ~ x0 PBL), not random V*exp(δ)/Δθ that start
        # ~2x worse than the physically motivated init (Colab: ep1 val_pbl~1.0 > x0~0.7).
        self._zero_init_decoder_heads()

    def _zero_init_one_decoder(self, dec: nn.Module) -> None:
        last = dec.net[-1] if hasattr(dec, "net") else None
        if isinstance(last, nn.Linear):
            nn.init.normal_(last.weight, mean=0.0, std=1e-4)
            if last.bias is not None:
                nn.init.zeros_(last.bias)

    def _zero_init_decoder_heads(self) -> None:
        """Near-zero final Linear: pred≈x0 at init, but tiny weights keep ∂L/∂h alive."""
        for dec in (self.dec_pq, self.dec_pv, self.dec_slack):
            self._zero_init_one_decoder(dec)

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

    def decode(
        self,
        h: torch.Tensor,
        x0: torch.Tensor,
        types: torch.Tensor,
        *,
        decoders: tuple[nn.Module, nn.Module, nn.Module] | None = None,
    ) -> torch.Tensor:
        """``h``/``x0`` are ``(N, *)`` or ``(B, N, *)``."""
        dec_pq, dec_pv, dec_slack = decoders or (self.dec_pq, self.dec_pv, self.dec_slack)
        out = x0.clone()
        pq, pv, slack = types == TYPE_PQ, types == TYPE_PV, types == TYPE_SLACK
        if h.dim() == 2:
            if pq.any():
                d_v, d_th = dec_pq(h[pq]).unbind(-1)
                out[pq, 2] = x0[pq, 2] * torch.exp(d_v)
                out[pq, 3] = x0[pq, 3] + d_th
            if pv.any():
                d_q, d_th = dec_pv(h[pv]).unbind(-1)
                out[pv, 1] = x0[pv, 1] + d_q
                out[pv, 3] = x0[pv, 3] + d_th
            if slack.any():
                d_p, d_q = dec_slack(h[slack]).unbind(-1)
                out[slack, 0] = x0[slack, 0] + d_p
                out[slack, 1] = x0[slack, 1] + d_q
            return out
        batch = h.shape[0]
        if pq.any():
            n_pq = int(pq.sum())
            d_v, d_th = dec_pq(h[:, pq].reshape(-1, self.cfg.d)).reshape(batch, n_pq, 2).unbind(-1)
            out[:, pq, 2] = x0[:, pq, 2] * torch.exp(d_v)
            out[:, pq, 3] = x0[:, pq, 3] + d_th
        if pv.any():
            n_pv = int(pv.sum())
            d_q, d_th = dec_pv(h[:, pv].reshape(-1, self.cfg.d)).reshape(batch, n_pv, 2).unbind(-1)
            out[:, pv, 1] = x0[:, pv, 1] + d_q
            out[:, pv, 3] = x0[:, pv, 3] + d_th
        if slack.any():
            n_s = int(slack.sum())
            d_p, d_q = dec_slack(h[:, slack].reshape(-1, self.cfg.d)).reshape(batch, n_s, 2).unbind(-1)
            out[:, slack, 0] = x0[:, slack, 0] + d_p
            out[:, slack, 1] = x0[:, slack, 1] + d_q
        return out

    def _decode_aux(self, layer_i: int, h_phys: torch.Tensor, x0: torch.Tensor, types: torch.Tensor) -> torch.Tensor:
        assert self.aux_decoders is not None
        block = self.aux_decoders[layer_i]
        return self.decode(
            h_phys,
            x0,
            types,
            decoders=(block["pq"], block["pv"], block["slack"]),
        )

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
        return_aux_preds: bool = False,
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
        aux_preds: list[torch.Tensor] = []
        want_aux = bool(return_aux_preds and self.aux_decoders is not None)
        for li, layer in enumerate(self.layers):
            out = layer(
                h,
                z_edge,
                edge_index,
                p_dyn,
                r_fixed,
                types,
                island_mask,
                ground_index,
                return_intermediates=return_intermediates or want_aux,
            )
            if return_intermediates or want_aux:
                if len(out) == 3:
                    h, p_dyn, info = out
                else:
                    h, p_dyn = out
                    info = {}
                if return_intermediates:
                    layer_infos.append(info)
                if want_aux:
                    # Aux decode from layer hidden state; do NOT feed preds back.
                    if batched:
                        h_phys_l = h[:, :num_buses]
                    else:
                        h_phys_l = h[:num_buses]
                    # Prefer explicit h_phys from info when present.
                    if isinstance(info, dict) and "h_phys" in info and not batched:
                        h_phys_l = info["h_phys"]
                    aux_preds.append(self._decode_aux(li, h_phys_l, x0, types))
            else:
                h, p_dyn = out
        if batched:
            pred = self.decode(h[:, :num_buses], x0, types)
        else:
            pred = self.decode(h[:num_buses], x0, types)
        if return_intermediates or want_aux:
            with torch.no_grad():
                extras = {
                    "h_phys0_norm": float(h_phys.norm()),
                    "p_dyn0_norm": float(self.enc_pair(spectral_rpe).norm()),
                    "r_fixed_norm": float(r_fixed.norm()),
                    "z_edge_norm": float(z_edge.norm()),
                    "layers": layer_infos,
                    "arch_variant": self.cfg.arch_variant,
                    "k_layers": int(self.cfg.k_layers),
                }
            if want_aux:
                extras["aux_preds"] = aux_preds
                extras["a8_beta"] = list(self._a8_beta)
            return pred, extras
        return pred

    def forward(
        self,
        data: PowerFlowGraph,
        *,
        return_intermediates: bool = False,
        return_aux_preds: bool = False,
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
            return_aux_preds=return_aux_preds,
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
        return_aux_preds: bool = False,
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
            return_aux_preds=return_aux_preds,
        )

    def a8_loss_weights(self) -> tuple[float, ...]:
        if self._a8_beta:
            return self._a8_beta
        return parse_a8_beta(self.cfg.k_layers)

    @staticmethod
    def count_parameters(config: PiGnnGritConfig | None = None) -> int:
        cfg = config or PiGnnGritConfig()
        return sum(p.numel() for p in PiGnnGritV10(cfg).parameters())

    @staticmethod
    def count_parameters_for_arch(variant: str | None = None) -> int:
        return PiGnnGritV10.count_parameters(PiGnnGritConfig.from_arch(variant))
