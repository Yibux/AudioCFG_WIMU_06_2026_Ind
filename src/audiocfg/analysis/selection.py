from __future__ import annotations

import numpy as np
import pandas as pd

from audiocfg.analysis.ablation import matched_clap
from audiocfg.repro.config import SelectConfig

KEYS = ["prompt_id", "null", "guidance"]


def prompt_table(scores: pd.DataFrame, diversity: pd.DataFrame) -> pd.DataFrame:
    """One row per prompt, variant and g: seed means of the clip metrics and CCDS of its seeds."""
    clips = scores.groupby(KEYS)[["clap_music", "clap_general", "PQ", "PC", "CE"]].mean()
    ccds = diversity.set_index(KEYS)[["ccds_music", "ccds_general"]]
    return clips.join(ccds, how="inner").reset_index()


def prompt_shift(pp, null, g, ref, x, margin=0.05, n_boot=2000, seed=0, level=0.95):
    """Share of prompts whose CLAP x drops by more than margin minus share that gains as much.

    The ref CLAP of each prompt is read at the g* matched on the mean curve, on the same
    segment and with the same proportion (linear in g); CI by resampling prompts.
    """
    ref_wide = pp[pp["null"] == ref].pivot(index="prompt_id", columns="guidance", values=x)
    cand = pp[(pp["null"] == null) & (pp["guidance"] == g)].set_index("prompt_id")[x]
    prompts = cand.index.intersection(ref_wide.index)
    ref_wide, cand = ref_wide.loc[prompts], cand.loc[prompts].to_numpy()
    gs = ref_wide.columns.to_numpy(dtype=float)
    curve = ref_wide.to_numpy()

    def stat(idx):
        mean_curve, target = curve[idx].mean(0), cand[idx].mean()
        for i in range(len(gs) - 1):
            lo, hi = sorted((mean_curve[i], mean_curve[i + 1]))
            if lo <= target <= hi:
                step = mean_curve[i + 1] - mean_curve[i]
                t = 0.0 if step == 0 else (target - mean_curve[i]) / step
                d = cand[idx] - (curve[idx, i] + t * (curve[idx, i + 1] - curve[idx, i]))
                net = float((d < -margin).mean() - (d > margin).mean())
                return net, gs[i] + t * (gs[i + 1] - gs[i])
        return np.nan, np.nan

    n = len(prompts)
    value, g_star = stat(np.arange(n))
    rng = np.random.default_rng(seed)
    draws = np.array([stat(rng.integers(0, n, n))[0] for _ in range(n_boot)])
    ok = ~np.isnan(draws)
    q = [(1 - level) / 2, (1 + level) / 2]
    lo, hi = np.quantile(draws[ok], q) if ok.any() else (np.nan, np.nan)
    return {"g_star_ref": g_star, "net_worse": value, "lo": lo, "hi": hi, "matched_frac": ok.mean()}


def screen(pp: pd.DataFrame, cfg: SelectConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Conditions 2-4 of section 5.2 for every candidate at every g, for both CLAP models."""
    keep = pp[pp["null"].isin([cfg.ref, *cfg.candidates])]
    keep = keep[(keep["null"] == cfg.ref) | keep["guidance"].isin(cfg.guidance)]
    matched, rows = [], []
    for model in cfg.clap_models:
        x, ccds = f"clap_{model}", f"ccds_{model}"
        frame = keep.rename(columns={ccds: "ccds"})
        m = matched_clap(frame, cfg.ref, ("PQ", "ccds", "PC"), cfg.n_boot, 0, cfg.level, x)
        matched.append(m.assign(clap_model=model))
        for (null, g), part in m.groupby(["null", "guidance"]):
            by = part.set_index("metric")
            shift = prompt_shift(
                keep, null, g, cfg.ref, x, cfg.prompt_clap_margin, cfg.n_boot, 0, cfg.level
            )
            enough = by["matched_frac"].min() >= 0.95
            row = {"null": null, "guidance": g, "clap_model": model}
            row |= {"g_star_ref": by.at["PQ", "g_star_ref"]}
            row |= {"matched_frac": by["matched_frac"].min()}
            row |= {"pq_delta": by.at["PQ", "delta"], "pq_lo": by.at["PQ", "lo"]}
            row |= {"ccds_delta": by.at["ccds", "delta"], "ccds_lo": by.at["ccds", "lo"]}
            row |= {"pc_delta": by.at["PC", "delta"], "pc_lo": by.at["PC", "lo"]}
            row |= {"net_worse": shift["net_worse"], "net_worse_hi": shift["hi"]}
            row |= {
                "c2_diversity": bool(enough and by.at["ccds", "lo"] > -cfg.ccds_margin),
                "c3_complexity": bool(enough and by.at["PC", "lo"] > -cfg.pc_margin),
                "c4_prompts": bool(enough and shift["hi"] <= cfg.prompt_net_max),
            }
            rows.append(row)
    table = pd.DataFrame(rows)
    table["passes"] = table[["c2_diversity", "c3_complexity", "c4_prompts"]].all(axis=1)
    return table, pd.concat(matched, ignore_index=True)
