import numpy as np
import pandas as pd

from audiocfg.analysis.cause import additivity, dose, exchange, mediation, ref_slope
from audiocfg.repro.config import CauseConfig

M = ("PQ", "PC", "CE", "clap", "clap_general")


def toy(n=16, seeds=3):
    """Z at g = 2, 7; parts add up in PQ, not CLAP; S_perp dPQ = 0.2 + 0.1 dPC; dose linear."""
    rng = np.random.default_rng(0)
    rows = []

    def row(p, s, null, g, **kw):
        base = {"PQ": 7.0, "PC": 4.0, "CE": 6.0, "clap": 0.39, "clap_general": 0.3}
        rows.append({"prompt_id": f"p{p}", "sample": s, "null": null, "guidance": g} | base | kw)

    for p in range(n):
        for s in range(seeds):
            pc = rng.normal(0, 0.3)
            row(p, s, "Z", 7.0, PC=4.0 + pc)
            row(p, s, "Z", 2.0, PQ=6.75, clap=0.34)
            row(p, s, "S_par25", 7.0, PC=4.0 + pc, clap=0.38)
            dpc = rng.normal(-0.7, 0.5)
            pq = 7.2 + 0.1 * dpc + rng.normal(0, 0.01)
            row(p, s, "S_perp25", 7.0, PQ=pq, PC=4.0 + pc + dpc, clap=0.33)
            row(p, s, "S_late25", 7.0, PQ=pq, PC=4.0 + pc + dpc, clap=0.31)
            for name, a in (("S_perp25_neg", -1), ("S_perp25_half", 0.5), ("S_perp25_x2", 2)):
                row(p, s, name, 7.0, PQ=7.0 + 0.2 * a, PC=4.0 + pc - 0.7 * a, clap=0.39 - 0.06 * a)
    return pd.DataFrame(rows)


CFG = CauseConfig(
    name="t", variants=("S_perp25",), guidance=(7.0,), n_boot=200,
    dose={"S_perp25_neg": -1.0, "S_perp25_half": 0.5, "S_perp25_x2": 2.0},
)


def test_additivity_is_zero_when_parts_add_up():
    a = additivity(toy(), CFG).set_index("metric")
    assert abs(a.loc["PQ", "interaction"] + 0.0) < 1e-9
    assert a.loc["clap", "interaction"] < -0.005 and a.loc["clap", "hi"] < 0


def test_mediation_recovers_intercept_and_slope():
    m = mediation(toy(), CFG)
    one = m[m.model == "PQ ~ PC"].set_index("term")
    assert abs(one.loc["intercept", "coef"] - 0.2) < 0.01
    assert abs(one.loc["PC", "coef"] - 0.1) < 0.01


def test_ref_slope_and_exchange():
    r = ref_slope(toy(), CFG).iloc[0]
    assert abs(r.slope) < 1e-9 and abs(r.dPQ_pred) < 1e-9
    e = exchange(toy(), CFG).set_index("null")
    assert np.isclose(e.loc["Z g=7 -> g=2", "pq_per_clap"], -0.25 / 0.05)
    assert e.loc["S_perp25", "pq_per_clap"] > 0


def test_dose_slope_and_monotone():
    d = dose(toy(), CFG)
    pq = d[(d.metric == "PQ") & (d.null == "slope")].iloc[0]
    assert np.isclose(pq["mean"], 0.2, atol=0.03) and pq.monotone_frac == 1.0
