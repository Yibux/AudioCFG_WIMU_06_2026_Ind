from __future__ import annotations

import numpy as np
import pandas as pd

from audiocfg.analysis.bootstrap import paired_ci
from audiocfg.analysis.pareto import match_on_curve

METRICS = ("clap", "clap_music", "clap_general", "PQ", "CE", "PC", "CU")
PAIR = ["prompt_id", "sample", "guidance"]


def summary(scores: pd.DataFrame) -> pd.DataFrame:
    """Per variant and g: clip count, metric means, loudness."""
    metrics = [m for m in METRICS if m in scores]
    agg = {m: (m, "mean") for m in metrics}
    agg |= {"clips": ("clip", "size"), "prompts": ("prompt_id", "nunique")}
    agg |= {"peak_max": ("peak", "max"), "clipped_frac": ("clipped_frac", "mean")}
    return scores.groupby(["null", "guidance"], as_index=False).agg(**agg)


PAIRED = ("clap", "clap_general", "PQ", "CE", "PC")


def paired_vs_ref(scores: pd.DataFrame, ref: str = "Z", metrics=PAIRED, seed=0, unclipped=False):
    """Variant minus ref on the same prompt, seed and g; mean over seeds, CI by prompts.

    unclipped keeps only pairs where neither clip has a sample with |x| > 1.
    """
    metrics = [m for m in metrics if m in scores]
    base = scores[scores["null"] == ref].set_index(PAIR)
    rows = []
    for (null, g), part in scores[scores["null"] != ref].groupby(["null", "guidance"]):
        cols = metrics + ["clipped_frac"]
        joined = part.set_index(PAIR).join(base[cols], rsuffix="_ref", how="inner")
        if unclipped:
            joined = joined[(joined["clipped_frac"] == 0) & (joined["clipped_frac_ref"] == 0)]
        if joined.empty:
            continue
        per_prompt = joined.groupby(level="prompt_id")
        for m in metrics:
            diff = per_prompt.apply(lambda d, m=m: (d[m] - d[f"{m}_ref"]).mean())
            ci = paired_ci(diff.to_numpy(), seed=seed)
            ci["n_prompts"] = ci.pop("n")
            rows.append({"null": null, "guidance": g, "metric": m, "pairs": len(joined)} | ci)
    return pd.DataFrame(rows)


def _matched(means: pd.DataFrame, null, g, metric, ref, x="clap"):
    curve = means.loc[ref]
    g_star, y_star = match_on_curve(
        curve[x].to_numpy(),
        curve[metric].to_numpy(),
        curve.index.to_numpy(),
        means.at[(null, g), x],
    )
    return g_star, means.at[(null, g), metric] - y_star


def matched_clap(
    scores, ref="Z", metrics=("PQ", "CE"), n_boot=1000, seed=0, level=0.95, x="clap"
):
    """Variant vs the ref curve at the same mean CLAP (column x); CI by resampling prompts."""
    cols = [x, *metrics]
    rng = np.random.default_rng(seed)
    prompts = np.sort(scores["prompt_id"].unique())
    sums = scores.groupby(["prompt_id", "null", "guidance"])[cols].agg(["sum", "count"])
    means = scores.groupby(["null", "guidance"])[cols].mean()
    boots = []
    for _ in range(n_boot):
        w = pd.Series(
            np.bincount(rng.integers(0, len(prompts), len(prompts)), minlength=len(prompts)),
            prompts,
        )
        wt = w.reindex(sums.index.get_level_values("prompt_id")).to_numpy()[:, None]
        tot = (sums.xs("sum", axis=1, level=1) * wt).groupby(level=["null", "guidance"]).sum()
        cnt = (sums.xs("count", axis=1, level=1) * wt).groupby(level=["null", "guidance"]).sum()
        boots.append(tot / cnt.replace(0, np.nan))
    rows = []
    for null, g in means.index:
        if null == ref:
            continue
        for m in metrics:
            g_star, delta = _matched(means, null, g, m, ref, x)
            draws = np.array([_matched(b, null, g, m, ref, x)[1] for b in boots])
            ok = ~np.isnan(draws)
            lo, hi = (
                np.quantile(draws[ok], [(1 - level) / 2, (1 + level) / 2])
                if ok.any()
                else (np.nan, np.nan)
            )
            rows.append(
                {"null": null, "guidance": g, "metric": m, "g_star_ref": g_star, "delta": delta}
                | {"lo": lo, "hi": hi, "matched_frac": ok.mean()}
            )
    return pd.DataFrame(rows)


def plot(table: pd.DataFrame, path, ref: str = "Z", metric: str = "PQ") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 6))
    z = table[table["null"] == ref].sort_values("guidance")
    ax.plot(z["clap"], z[metric], "k-o", label=f"{ref} (zwykłe CFG)", zorder=3)
    for _, r in z.iterrows():
        ax.annotate(
            f"g={r.guidance:g}",
            (r.clap, r[metric]),
            fontsize=7,
            xytext=(3, -9),
            textcoords="offset points",
        )
    families = sorted({n.rstrip("0123456789") for n in table["null"]} - {ref})
    colors = {f: plt.cm.tab20(i % 20) for i, f in enumerate(families)}
    markers = {3: "o", 4.5: "s", 7: "^", 9: "D"}
    for null, part in table[table["null"] != ref].groupby("null"):
        fam = null.rstrip("0123456789")
        for _, r in part.iterrows():
            ax.scatter(
                r.clap, r[metric], color=colors[fam], marker=markers.get(r.guidance, "x"), s=30
            )
        ax.plot(part["clap"], part[metric], color=colors[fam], lw=0.6, alpha=0.6)
    for fam, c in colors.items():
        ax.scatter([], [], color=c, label=fam)
    ax.set(
        xlabel="CLAP (zgodność z opisem)",
        ylabel=metric,
        title=f"Ablacja: {metric} wobec CLAP; kształt punktu = g (o 3, ■ 4,5, ▲ 7, ◆ 9)",
    )
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
