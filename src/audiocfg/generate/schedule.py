from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audiocfg.repro.config import Variant

SIGMA_MIN, SIGMA_MAX = 0.3, 500.0


def window(v: Variant, steps: int) -> np.ndarray:
    k = np.arange(1, steps + 1)
    return (k >= v.start) & (k <= (v.end or steps))


def load_g_curve(stage0_dir: str | Path, g: float, null: str = "learned") -> np.ndarray:
    """Per-step mean g_eff of a probe null on the Stage 0 trajectory (Z_late)."""
    steps = pd.read_csv(Path(stage0_dir) / f"summary_steps_g{g:g}.csv")
    curve = steps[steps["null"] == null].sort_values("step")
    if curve.empty:
        raise ValueError(f"no {null!r} rows in Stage 0 summary for g = {g:g}")
    return curve["g_eff"].to_numpy(dtype=np.float64)


def step_plan(v: Variant, g: float, steps: int, curve: np.ndarray | None = None):
    """(alpha, parallel, scale) per step: window null on/off, along-d-only CFG, guidance scale."""
    win = window(v, steps)
    has_window_null = v.window_null is not None
    alpha = win & has_window_null & (not v.parallel) & (v.side is None)
    parallel = win & v.parallel
    scale = np.full(steps, float(g))
    if v.g_curve:
        if curve is None or len(curve) != steps:
            raise ValueError("g_curve variant needs a Stage 0 curve with one value per step")
        scale[win] = curve[win]
    if v.outside_g is not None:
        scale[~win] = v.outside_g
    return alpha, parallel, scale


def t_cads(sigma: float, sigma_min: float = SIGMA_MIN, sigma_max: float = SIGMA_MAX) -> float:
    """Proposal 4.2: CADS time from log sigma, 1 = pure noise, 0 = clean."""
    sigma = min(max(float(sigma), sigma_min), sigma_max)
    return (math.log(sigma) - math.log(sigma_min)) / (math.log(sigma_max) - math.log(sigma_min))


def cads_gamma(t: float, tau1: torch.Tensor, tau2: torch.Tensor) -> torch.Tensor:
    """Sadat et al. (2024), Alg. 1: 1 below tau1, 0 above tau2, linear in between."""
    return ((tau2 - t) / (tau2 - tau1)).clamp(0, 1)


def cads_noise(y, gamma, strength, psi, noise):
    """Noise the text tokens y (B, L, D), rescale to the clean mean and std, mix with psi."""
    view = (-1, 1, 1)
    gamma, strength, psi = (x.to(y).view(view) for x in (gamma, strength, psi))
    noisy = gamma.sqrt() * y + strength * (1 - gamma).sqrt() * noise.to(y)
    dims = (1, 2)
    mean, std = y.mean(dims, keepdim=True), y.std(dims, keepdim=True)
    n_mean, n_std = noisy.mean(dims, keepdim=True), noisy.std(dims, keepdim=True)
    rescaled = (noisy - n_mean) / n_std * std + mean
    return psi * rescaled + (1 - psi) * noisy


@dataclass
class Schedule:
    window_null: torch.Tensor
    alpha: torch.Tensor
    parallel: torch.Tensor
    side: torch.Tensor
    side_random: torch.Tensor
    scale: torch.Tensor
    cads_noise: torch.Tensor
    cads_tau: torch.Tensor
    cads_psi: torch.Tensor
    side_scale: torch.Tensor | None = None

    @property
    def steps(self) -> int:
        return self.scale.shape[1]


def build_schedule(variants, guidance, window_nulls, steps: int, curves=None) -> Schedule:
    """One row per clip; window_nulls are the resolved window nulls (zeros where unused)."""
    curves = curves or [None] * len(variants)
    plans = [step_plan(v, g, steps, c) for v, g, c in zip(variants, guidance, curves, strict=True)]
    return Schedule(
        window_null=torch.stack(list(window_nulls)).float(),
        alpha=torch.from_numpy(np.stack([p[0] for p in plans])),
        parallel=torch.from_numpy(np.stack([p[1] for p in plans])),
        side=torch.from_numpy(np.stack([window(v, steps) & (v.side is not None) for v in variants])),
        side_random=torch.tensor([v.side == "random" for v in variants]),
        scale=torch.from_numpy(np.stack([p[2] for p in plans])).float(),
        cads_noise=torch.tensor([v.cads_noise for v in variants], dtype=torch.float32),
        cads_tau=torch.tensor([v.cads_tau for v in variants], dtype=torch.float32),
        cads_psi=torch.tensor([v.cads_psi for v in variants], dtype=torch.float32),
        side_scale=torch.tensor([v.side_scale for v in variants], dtype=torch.float32),
    )
