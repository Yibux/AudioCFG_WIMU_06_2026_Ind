from __future__ import annotations

import numpy as np
import pandas as pd


def pair_diffs(scores, null, g, ref="Z", metrics=("PQ",), ref_g=None):
    """Variant at g minus ref at ref_g (default g) on the same prompt and seed, one row a pair."""
    keys = ["prompt_id", "sample"]
    a = scores[(scores["null"] == null) & (scores["guidance"] == g)].set_index(keys)
    b = scores[(scores["null"] == ref) & (scores["guidance"] == (ref_g or g))].set_index(keys)
    return (a[list(metrics)] - b[list(metrics)]).dropna()


def _prompts(df):
    return df.index.get_level_values(0).nunique()


def boot(df, stat, n_boot=2000, seed=0, level=0.95):
    """stat on df and on n_boot resamples of whole prompts (index); estimate, lo, hi."""
    groups = [g.to_numpy() for _, g in df.groupby(level=0)]
    rng = np.random.default_rng(seed)
    est = np.atleast_1d(stat(df.to_numpy()))
    picks = rng.integers(0, len(groups), size=(n_boot, len(groups)))
    reps = np.array([np.atleast_1d(stat(np.concatenate([groups[i] for i in p]))) for p in picks])
    lo, hi = np.quantile(reps, [(1 - level) / 2, (1 + level) / 2], axis=0)
    return est, lo, hi, reps


def additivity(scores, cfg):
    """full - sum(parts), all vs ref on the same pairs: 0 if the two parts just add up."""
    g, ms = cfg.additivity_g, list(cfg.metrics)
    full = pair_diffs(scores, cfg.full, g, cfg.ref, ms)
    parts = [pair_diffs(scores, p, g, cfg.ref, ms) for p in cfg.parts]
    rows = []
    for m in ms:
        cols = [full[m].rename("full")] + [p[m].rename(n) for p, n in zip(parts, cfg.parts)]
        joined = pd.concat(cols, axis=1, join="inner")
        df = joined.groupby(level=0).mean()
        df["interaction"] = df["full"] - df[list(cfg.parts)].sum(axis=1)
        est, lo, hi, _ = boot(df[["interaction"]], lambda x: x.mean(0), cfg.n_boot, 0, cfg.level)
        row = {"metric": m, "guidance": g, "full": df["full"].mean()}
        row |= {p: df[p].mean() for p in cfg.parts}
        row |= {"interaction": est[0], "lo": lo[0], "hi": hi[0], "n_prompts": len(df)}
        rows.append(row)
    return pd.DataFrame(rows)


def _ols(x):
    X = np.c_[np.ones(len(x)), x[:, 1:]]
    return np.linalg.lstsq(X, x[:, 0], rcond=None)[0]


def mediation(scores, cfg):
    """Per pair: dPQ = a + b . d(mediators). a is the PQ change with no change in them."""
    rows = []
    for null in cfg.variants:
        for g in cfg.guidance:
            for med in cfg.mediators:
                if not set(med) <= set(scores.columns):
                    continue
                d = pair_diffs(scores, null, g, cfg.ref, ("PQ", *med))
                if d.empty:
                    continue
                est, lo, hi, _ = boot(d, _ols, cfg.n_boot, 0, cfg.level)
                for i, term in enumerate(("intercept", *med)):
                    rows.append(
                        {"null": null, "guidance": g, "model": "PQ ~ " + " + ".join(med),
                         "term": term, "coef": est[i], "lo": lo[i], "hi": hi[i],
                         "dPQ": d["PQ"].mean(), "pairs": len(d), "n_prompts": _prompts(d)}
                    )
    return pd.DataFrame(rows)


def ref_slope(scores, cfg, x="PC", y="PQ"):
    """Within ref at one g, across seeds and prompts (prompt means removed): dy/dx, and the dy it
    predicts for each variant's mean dx; if PQ only rewarded simpler music this would match."""
    rows = []
    for g in cfg.guidance:
        z = scores[(scores["null"] == cfg.ref) & (scores["guidance"] == g)].set_index("prompt_id")
        w = z[[y, x]] - z[[y, x]].groupby(level=0).transform("mean")

        def slope(a):
            return np.polyfit(a[:, 1], a[:, 0], 1)[0]

        est, lo, hi, reps = boot(w, slope, cfg.n_boot, 0, cfg.level)
        corr = float(np.corrcoef(w[x], w[y])[0, 1])
        for null in cfg.variants:
            d = pair_diffs(scores, null, g, cfg.ref, (y, x))
            if d.empty:
                continue
            pred = est[0] * d[x].mean()
            rows.append(
                {"null": null, "guidance": g, "slope": est[0], "lo": lo[0], "hi": hi[0],
                 "corr": corr, f"d{x}": d[x].mean(), f"d{y}": d[y].mean(),
                 f"d{y}_pred": pred, "explained_frac": pred / d[y].mean()}
            )
    return pd.DataFrame(rows)


def _ratio(a):
    return a[:, 0].mean() / -a[:, 1].mean()


def exchange(scores, cfg):
    """PQ gained per unit of CLAP lost: variant vs ref at g, and ref going from g down to low_g."""
    rows = []
    for g in cfg.guidance:
        z = pair_diffs(scores, cfg.ref, cfg.low_g, cfg.ref, ("PQ", "clap"), ref_g=g)
        if z.empty:
            continue
        est, lo, hi, _ = boot(z, _ratio, cfg.n_boot, 0, cfg.level)
        rows.append({"null": f"{cfg.ref} g={g:g} -> g={cfg.low_g:g}", "guidance": g,
                     "dPQ": z["PQ"].mean(), "dclap": z["clap"].mean(),
                     "pq_per_clap": est[0], "lo": lo[0], "hi": hi[0], "n_prompts": _prompts(z)})
        for null in cfg.variants:
            d = pair_diffs(scores, null, g, cfg.ref, ("PQ", "clap"))
            if d.empty:
                continue
            est, lo, hi, _ = boot(d, _ratio, cfg.n_boot, 0, cfg.level)
            rows.append({"null": null, "guidance": g, "dPQ": d["PQ"].mean(),
                         "dclap": d["clap"].mean(), "pq_per_clap": est[0], "lo": lo[0],
                         "hi": hi[0], "n_prompts": _prompts(d)})
    return pd.DataFrame(rows)


def dose(scores, cfg):
    """E1: mean change vs ref for each side scale alpha (ref is alpha = 0), OLS slope over alpha
    and how often the means stay monotone in alpha across prompt resamples."""
    if not cfg.dose:
        return pd.DataFrame()
    names = sorted(cfg.dose, key=cfg.dose.get)
    alphas = np.array([0.0] + [cfg.dose[n] for n in names])
    rows = []
    for m in cfg.metrics:
        ds = [pair_diffs(scores, n, cfg.dose_g, cfg.ref, (m,))[m].rename(n) for n in names]
        if any(d.empty for d in ds):
            continue
        df = pd.concat(ds, axis=1, join="inner").groupby(level=0).mean()

        def stat(a):
            means = np.r_[0.0, a.mean(0)]
            order = means[np.argsort(alphas)]
            step = np.diff(order)
            mono = float((step > 0).all() or (step < 0).all())
            return np.r_[means[1:], np.polyfit(alphas, means, 1)[0], mono]

        est, lo, hi, reps = boot(df, stat, cfg.n_boot, 0, cfg.level)
        for i, n in enumerate(names):
            rows.append({"metric": m, "null": n, "alpha": cfg.dose[n], "mean": est[i],
                         "lo": lo[i], "hi": hi[i], "n_prompts": len(df)})
        k = len(names)
        rows.append({"metric": m, "null": "slope", "alpha": np.nan, "mean": est[k],
                     "lo": lo[k], "hi": hi[k], "n_prompts": len(df),
                     "monotone_frac": reps[:, k + 1].mean()})
    return pd.DataFrame(rows)
