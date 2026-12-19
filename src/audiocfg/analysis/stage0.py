from __future__ import annotations

import numpy as np
import pandas as pd

from audiocfg.analysis.bootstrap import paired_ci

CLIP = ["prompt_id", "sample"]


def strength(traj: pd.DataFrame) -> pd.Series:
    # ||v_c - v_null|| / ||v_c - v_zero||; Delta = beta d + r, ||r||/||d|| recovered from rho
    g, rho = traj["guidance"], traj["rho"]
    with np.errstate(divide="ignore", invalid="ignore"):
        side = traj["g_eff"] * rho / ((g - 1) * np.sqrt(1 - rho**2))
    return np.sqrt((1 - traj["beta"]) ** 2 + side**2)


def step_table(traj: pd.DataFrame) -> pd.DataFrame:
    """Per null and step: guidance-strength ratio (ratio of clip means, as in W6) and mean stats."""
    traj = traj.assign(strength=strength(traj))
    traj = traj[np.isfinite(traj["strength"])]
    weighted = traj.assign(num=traj["strength"] * traj["d_rms"])
    by = weighted.groupby(["null", "step"])
    out = by[["sigma", "beta", "g_eff", "rho"]].mean()
    out["strength"] = by["num"].sum() / by["d_rms"].sum()
    return out.reset_index()


def w6_steps(clips: pd.DataFrame, g: float, domain="music", ref="zero", cand="learned"):
    sel = clips[(clips["domain"] == domain) & (clips["guidance"] == g)]
    rms = {
        n: np.stack(sel[sel["null"] == n]["guidance_rms"].to_numpy()).mean(0) for n in (ref, cand)
    }
    ratio = rms[cand] / rms[ref]
    return pd.DataFrame(
        {"null": "w6_" + cand, "step": np.arange(1, len(ratio) + 1), "strength": ratio}
    )


def block_table(steps: pd.DataFrame, size: int = 5) -> pd.DataFrame:
    b = steps.assign(block=(steps["step"] - 1) // size)
    out = b.groupby(["null", "block"]).mean(numeric_only=True).drop(columns="step").reset_index()
    out.insert(1, "steps", [f"{size * k + 1}-{size * (k + 1)}" for k in out["block"]])
    return out.drop(columns="block")


def late_summary(traj: pd.DataFrame, late_sigma: float) -> dict:
    late = traj[traj["sigma"] < late_sigma].assign(strength=strength)
    out = {"late_sigma": late_sigma, "late_steps": sorted(int(s) for s in late["step"].unique())}
    for null, d in late.groupby("null"):
        clip = d.groupby(CLIP)[["beta", "g_eff", "rho"]].mean()
        prompt = clip.groupby(level="prompt_id").mean()
        ok = d[np.isfinite(d["strength"])]
        out[null] = {
            "g_eff": paired_ci(prompt["g_eff"].to_numpy()),
            "rho": paired_ci(prompt["rho"].to_numpy()),
            "clips_beta_negative": int((clip["beta"] < 0).sum()),
            "clips": len(clip),
            "prompts": len(prompt),
            "strength": float((ok["strength"] * ok["d_rms"]).sum() / ok["d_rms"].sum()),
            "rows_dropped": int(len(d) - len(ok)),
        }
    return out


def loss_bins(losses: pd.DataFrame, ref: str = "zero") -> pd.DataFrame:
    wide = losses.pivot_table(index=["bin", "sigma_hi", "sigma_lo"], columns="null", values="loss")
    for null in [c for c in wide.columns if c != ref]:
        wide[f"{null}_vs_{ref}_pct"] = 100 * (wide[null] - wide[ref]) / wide[ref]
    return wide.reset_index()


def plot(blocks: pd.DataFrame, steps: pd.DataFrame, bins: pd.DataFrame, g: float, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = {"learned": "N*", "t5_music": "M", "w6_learned": "W6 (prototyp)"}
    color = {"learned": "C0", "t5_music": "C1", "w6_learned": "grey"}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for null, d in blocks.groupby("null"):
        style = dict(linestyle="--") if null.startswith("w6") else dict(marker="o")
        ax[0].plot(d["steps"], d["strength"], color=color.get(null), label=names.get(null), **style)
    ax[0].axhline(1, color="black", lw=0.8)
    ax[0].set(title=f"Siła guidance null / zera (g = {g:g})", xlabel="kroki", ylabel="stosunek")
    ax[0].tick_params(axis="x", rotation=45)
    rho_ax = ax[1].twinx()
    for null, d in steps.dropna(subset=["rho"]).groupby("null"):
        c, name = color.get(null), names.get(null, null)
        ax[1].plot(d["step"], d["g_eff"], color=c, label=f"g_eff {name}")
        rho_ax.plot(d["step"], d["rho"], color=c, linestyle=":", label=f"ρ {name}")
    ax[1].axhline(g, color="black", lw=0.8)
    ax[1].set(title="g_eff (linia ciągła) i ρ (kropki)", xlabel="krok", ylabel="g_eff")
    rho_ax.set(ylim=(0, 1), ylabel="ρ")
    rho_ax.legend(fontsize=8, loc="lower right")
    for col in [c for c in bins.columns if c.endswith("_pct")]:
        null = col.split("_vs_")[0]
        ax[2].plot(bins["bin"], bins[col], marker="o", color=color.get(null), label=names.get(null))
    ax[2].axhline(0, color="black", lw=0.8)
    ax[2].set(
        title="Strata null wobec zer", xlabel="przedział σ (1 = σ 500, 10 = σ 0,3)", ylabel="%"
    )
    for a, loc in zip(ax, ("upper left", "upper left", "lower right"), strict=True):
        a.legend(fontsize=8, loc=loc)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def null_plane(beta: float, g_eff: float, rho: float, g: float) -> dict:
    """Plane of u_Z, c, u_N in units |d| = 1: |s| and v endpoints of each variant."""
    perp = rho / np.sqrt(1 - rho**2) * g_eff  # |(g - 1) s|
    return {
        "beta": beta, "g": g, "g_eff": g_eff, "rho": rho, "s": perp / (g - 1), "perp": perp,
        "ratio": perp / g_eff,
        "v": {"Z": (g, 0.0), "S_par": (g_eff, 0.0), "pełny null": (g_eff, -perp),
              "S_perp": (g, -perp)},
    }


def plot_null_plane(geo: dict):
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch

    def arrow(ax, a, b, color, lw=1.8, ls="-"):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color=color,
                                     lw=lw, linestyle=ls, shrinkA=0, shrinkB=0))

    def corner(ax, p, u, v, k):
        q = np.array(p)
        ax.plot(*np.array([q + k * u, q + k * (u + v), q + k * v]).T, color="black", lw=0.7)

    b, s, g, ge, perp = geo["beta"], geo["s"], geo["g"], geo["g_eff"], geo["perp"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1, 1.6]})

    arrow(a1, (0, 0), (1, 0), "C4", 2.2)
    arrow(a1, (0, 0), (b, 0), "C2", 3)
    arrow(a1, (b, 0), (b, s), "C1", 1.8, "--")
    arrow(a1, (0, 0), (b, s), "black", 1.2)
    corner(a1, (b, 0), np.array([1, 0]), np.array([0, 1]), 0.07)
    for (x, y), t, dx, dy in (((0, 0), "$u_Z$", -0.12, -0.12), ((1, 0), "$c$", 0.03, 0.05),
                              ((b, s), "$u_N$", 0.05, 0.0)):
        a1.plot(x, y, "o", color="black", ms=4)
        a1.text(x + dx, y + dy, t, fontsize=12)
    a1.text(0.55, -0.12, "$d = c - u_Z$", color="C4")
    a1.text(b + 0.12, 0.06, rf"$\beta d$, β = {b:.3f}", color="C2", fontsize=9)
    a1.text(b + 0.05, s / 2, rf"$s \perp d$" + f"\n|s| = {s:.2f}·|d|", color="C1")
    a1.text(-0.12, s / 2 + 0.1, r"$\delta = u_N - u_Z = \beta d + s$", rotation=90, fontsize=9)
    a1.set(xlim=(-0.3, 1.3), ylim=(-0.3, s + 0.25), aspect="equal",
           title="Trzy punkty (jednostka: |d|)")

    style = {"Z": ("dimgrey", "-"), "S_par": ("C2", "--"), "pełny null": ("C4", "-"),
             "S_perp": ("C1", "-")}
    for name, end in geo["v"].items():
        arrow(a2, (0, 0), end, style[name][0], 2, style[name][1])
    for x in (ge, g):
        a2.plot([x, x], [0, -perp], color="grey", lw=0.6, ls=":")
    corner(a2, (ge, 0), np.array([-1, 0]), np.array([0, -1]), 0.35)
    f = 0.15 * perp / np.sqrt(2)
    arrow(a2, (g, 0), (g + f, f), "C8", 1.6, ":")
    rand = "S_rand\n(poza płaszczyzną,\nskrót\nperspektywiczny)"
    a2.text(g + f + 0.1, f - 0.4, rand, fontsize=8)
    a2.text(g + 0.15, -0.5, "Z", fontsize=10)
    a2.text(ge - 1.2, -0.7, "S_par", color="C2", fontsize=10)
    a2.text(ge - 0.2, -perp - 0.7, "pełny null", color="C4", ha="right", fontsize=10)
    a2.text(g + 0.15, -perp - 0.7, "S_perp", color="C1", fontsize=10)
    a2.text(0.3, -perp / 2, f"(g−1)|s| = {perp:.2f}", fontsize=9)
    a2.text(ge / 2, 0.25, f"g_eff = {ge:.2f}", fontsize=9, ha="center")
    a2.annotate("", (0.6, 1.6), (0.6, 0.6), arrowprops=dict(arrowstyle="-|>", color="C1"))
    a2.text(0.8, 1.0, "kierunek s", color="C1", fontsize=8)
    a2.axhline(0, color="lightgrey", lw=0.6, zorder=0)
    ratio = f"część prostopadła / część wzdłuż d = {geo['ratio']:.2f}"
    a2.set(xlim=(-0.6, g + 3.6), ylim=(-perp - 1.3, 2.4), aspect="equal",
           title=f"Kroki v od $u_Z$, g = {g:g}: {ratio}")
    for a in (a1, a2):
        a.set_xticks([]), a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
    fig.tight_layout()
    return fig
