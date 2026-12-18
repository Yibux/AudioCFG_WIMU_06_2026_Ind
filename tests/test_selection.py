import numpy as np
import pandas as pd

from audiocfg.analysis.selection import prompt_shift, screen
from audiocfg.repro.config import SelectConfig

G = [1.0, 2.0, 3.0, 4.5]


def toy(pc_drop=0.0, ccds_drop=0.0, n=12):
    """Z: CLAP = 0.1 g + prompt offset; candidates at g = 4.5 sit on Z at g = 2."""
    rng = np.random.default_rng(0)
    rows = []
    for p in range(n):
        off = rng.normal(0, 0.01)
        for g in G:
            rows.append(
                {"prompt_id": f"p{p}", "null": "Z", "guidance": g}
                | {"clap_music": 0.1 * g + off, "clap_general": 0.1 * g + off}
                | {"PQ": 7.0, "PC": 4.0, "CE": 6.0, "ccds_music": 0.3, "ccds_general": 0.3}
            )
        for null, pc, cc in (("S_ok", 4.0, 0.3), ("S_bad", 4.0 - pc_drop, 0.3 - ccds_drop)):
            rows.append(
                {"prompt_id": f"p{p}", "null": null, "guidance": 4.5}
                | {"clap_music": 0.2 + off, "clap_general": 0.2 + off}
                | {"PQ": 7.5, "PC": pc, "CE": 6.0, "ccds_music": cc, "ccds_general": cc}
            )
    return pd.DataFrame(rows)


def test_prompt_shift_reads_each_prompt_at_matched_g():
    out = prompt_shift(toy(), "S_ok", 4.5, "Z", "clap_music", n_boot=50)
    assert abs(out["g_star_ref"] - 2.0) < 1e-9 and out["net_worse"] == 0 and out["hi"] == 0
    pp = toy()
    pp.loc[(pp.null == "S_ok") & (pp.prompt_id == "p0"), "clap_music"] -= 0.2
    assert prompt_shift(pp, "S_ok", 4.5, "Z", "clap_music", n_boot=50)["net_worse"] == 1 / 12


def test_screen_flags_complexity_and_diversity():
    cfg = SelectConfig(name="t", candidates=("S_ok", "S_bad"), guidance=(4.5,), n_boot=50)
    table, matched = screen(toy(pc_drop=0.5, ccds_drop=0.05), cfg)
    by = table.set_index(["null", "clap_model"])
    assert by.loc[("S_ok", "music"), "passes"] and by.loc[("S_ok", "general"), "passes"]
    bad = by.loc[("S_bad", "music")]
    assert not bad["c3_complexity"] and not bad["c2_diversity"] and bad["c4_prompts"]
    assert abs(bad["pc_delta"] + 0.5) < 1e-9 and abs(bad["g_star_ref"] - 2.0) < 1e-9
    assert set(matched["metric"]) == {"PQ", "ccds", "PC"}
