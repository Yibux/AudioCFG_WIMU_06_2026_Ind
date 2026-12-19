import numpy as np
import pandas as pd
import pytest

from audiocfg.analysis.pareto import match_on_curve, matched_clap_test, same_g_differences

G = (1.0, 2.0, 3.0, 4.5, 6.0, 7.0, 9.0, 12.0)


def test_match_on_curve():
    x, g = np.array([0.1, 0.2, 0.3]), np.array([1.0, 2.0, 3.0])
    g_star, y = match_on_curve(x, 10 * x, g, 0.25)
    assert abs(g_star - 2.5) < 1e-9 and abs(y - 2.5) < 1e-9
    assert np.isnan(match_on_curve(x, x, g, 0.5)[0])
    g_star, _ = match_on_curve(np.array([0.1, 0.3, 0.2]), x, g, 0.25)
    assert abs(g_star - 1.75) < 1e-9


def synthetic(rescale: float, pq_gain: float, n=30, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n):
        offset = rng.normal(0, 0.02)
        for null in ("zero", "learned"):
            for g in G:
                ge = g if null == "zero" or g == 1 else 1 + (g - 1) * rescale
                rows.append(
                    {
                        "domain": "music",
                        "null": null,
                        "prompt_id": f"p{p}",
                        "guidance": g,
                        "clap": 0.2 + 0.05 * np.log(ge) + offset,
                        "PQ": 8 - 0.1 * ge + (pq_gain if null == "learned" and g > 1 else 0),
                        "CE": 6.0,
                        "ccds": 0.5 / ge,
                    }
                )
    return pd.DataFrame(rows)


def test_pure_guidance_rescale_shows_no_advantage():
    res = matched_clap_test(synthetic(0.5, 0.0), n_boot=200)
    pq = res[(res.metric == "PQ") & (res.g_learned == 7)].iloc[0]
    assert abs(pq.g_star_zero - 4.0) < 0.3
    assert abs(pq.delta) < 0.03 and pq.lo <= 0.03 and pq.hi >= -0.03


def test_real_gain_is_detected():
    res = matched_clap_test(synthetic(0.5, 0.5), n_boot=200)
    pq = res[(res.metric == "PQ") & (res.g_learned == 7)].iloc[0]
    assert abs(pq.delta - 0.5) < 0.05 and pq.lo > 0.3


def test_same_g_differences():
    d = same_g_differences(synthetic(1.0, 0.5))
    pq = d[(d.metric == "PQ") & (d.guidance == 7)].iloc[0]
    assert abs(pq["mean"] - 0.5) < 1e-9 and pq.n == 30


def _toy_clips():
    rows = []
    for p in ("a", "b", "c"):
        for s in range(3):
            for null, gs in (("learned", (7.0,)), ("zero", (2.0, 7.0))):
                for g in gs:
                    rows.append(
                        {"prompt_id": p, "domain": "music", "text": p, "sample": s, "guidance": g}
                        | {"null": null, "clip": f"{null}/{p}_s{s}_g{g:g}.flac"}
                    )
    return pd.DataFrame(rows)


def test_make_pairs_blind_and_deterministic():
    from audiocfg.listen.abx import make_pairs

    pairs = make_pairs(_toy_clips())
    assert pairs.equals(make_pairs(_toy_clips())) and len(pairs) == 6
    for _, r in pairs.iterrows():
        learned = r["clip_a"] if r["a_is"] == "learned" else r["clip_b"]
        zero = r["clip_b"] if r["a_is"] == "learned" else r["clip_a"]
        assert learned.startswith("learned/") and zero.startswith("zero/")
        assert zero.endswith("_g2.flac") == (r["condition"] == "matched_clap")
        assert f"_s{r['sample']}_" in learned and f"_s{r['sample']}_" in zero


def test_tally_maps_answers_to_learned_preference():
    from audiocfg.listen.abx import make_pairs, tally

    pairs = make_pairs(_toy_clips())
    pick = pairs["a_is"].map({"learned": "A", "zero": "B"})
    answers = pd.DataFrame(
        {"listener": "x", "pair_id": pairs["pair_id"], "quality": pick}
        | {"text": pick.map({"A": "B", "B": "A"})}
    )
    out = tally(answers, pairs).set_index(["condition", "question"])
    assert (out.xs("quality", level="question")["learned_pref"] == 1).all()
    assert (out.xs("text", level="question")["learned_pref"] == 0).all()


def test_level_match_equal_rms_and_peak_cap():
    from audiocfg.listen.abx import level_match

    rng = np.random.default_rng(0)
    quiet, loud = 0.01 * rng.standard_normal((1000, 2)), 0.5 * rng.standard_normal((1000, 2))
    a, b = level_match([quiet, loud])
    assert abs(np.sqrt(np.mean(a**2)) / np.sqrt(np.mean(b**2)) - 1) < 1e-6
    assert max(np.abs(a).max(), np.abs(b).max()) <= 10 ** (-1 / 20) + 1e-6


def test_load_answers_from_folder(tmp_path):
    from audiocfg.listen.abx import load_answers

    for who in ("JS", "JK"):
        rows = ["listener,pair_id,quality,text,at", f"{who},p00,A,B,t", f"{who},p01,B,B,t"]
        (tmp_path / f"{who}.csv").write_text("\n".join(rows) + "\n")
    out = load_answers(tmp_path)
    assert len(out) == 4 and set(out["listener"]) == {"JS", "JK"}


def test_verdict_non_inferiority_and_fd_direction():
    from audiocfg.analysis.criterion import verdict
    from audiocfg.repro.config import CriterionConfig

    cfg = CriterionConfig(name="c", guidance=(7.0,), ccds_margin={"music": 0.05})
    rows = [
        {"domain": "music", "metric": "PQ", "g_learned": 7.0, "g_star_zero": 2.0, "lo": 0.1},
        {"domain": "music", "metric": "ccds", "g_learned": 7.0, "g_star_zero": 2.0, "lo": -0.04},
    ]
    fd = pd.DataFrame({"null": ["zero"] * 2 + ["learned"] * 2, "guidance": [1.0, 7.0] * 2})
    fd["fd_music"] = [0.6, 0.4, 0.6, 0.5]
    ok = verdict(pd.DataFrame(rows), cfg, fd).iloc[0]
    assert ok.pq_better and ok.ccds_not_worse and ok.fd_agrees and ok.advantage
    rows[1]["lo"] = -0.06
    assert not verdict(pd.DataFrame(rows), cfg, fd).iloc[0].advantage


def test_stage0_strength_matches_direct_norm():
    from audiocfg.analysis.stage0 import strength

    rng = np.random.default_rng(0)
    g, rows, truth = 7.0, [], []
    for _ in range(20):
        d, delta = rng.normal(size=64), rng.normal(size=64) * rng.uniform(0.1, 3)
        beta = delta @ d / (d @ d)
        side = (1 - g) * (delta - beta * d)
        g_eff = g - (g - 1) * beta
        rho = np.linalg.norm(side) / np.linalg.norm(g_eff * d + side)
        rows.append({"guidance": g, "beta": beta, "g_eff": g_eff, "rho": rho})
        truth.append(np.linalg.norm(d - delta) / np.linalg.norm(d))
    assert np.allclose(strength(pd.DataFrame(rows)), truth)


def test_stage0_step_late_and_blocks():
    from audiocfg.analysis.stage0 import block_table, late_summary, step_table, w6_steps

    rows = []
    for p in ("a", "b"):
        for s in (0, 1):
            for step, sigma in zip(range(1, 5), (500.0, 20.0, 5.0, 1.0), strict=True):
                beta = 0.5 if step < 3 else (-0.5 if p == "a" else 0.2)
                rows.append(
                    dict(
                        prompt_id=p,
                        sample=s,
                        guidance=7.0,
                        step=step,
                        sigma=sigma,
                        d_rms=1.0,
                        null="learned",
                        beta=beta,
                        g_eff=7 - 6 * beta,
                        rho=0.0,
                    )
                )
    traj = pd.DataFrame(rows)
    steps = step_table(traj)
    assert np.allclose(steps["strength"], [0.5, 0.5, 1.15, 1.15])
    late = late_summary(traj, 13.0)
    assert late["late_steps"] == [3, 4]
    assert late["learned"]["clips_beta_negative"] == 2 and late["learned"]["clips"] == 4
    assert late["learned"]["prompts"] == 2 and late["learned"]["g_eff"]["n"] == 2
    assert abs(late["learned"]["g_eff"]["mean"] - 7.9) < 1e-9

    clips = pd.DataFrame(
        [
            dict(domain="music", guidance=7.0, null=n, guidance_rms=np.full(10, v))
            for n, v in (("zero", 1.0), ("learned", 2.0))
            for _ in range(3)
        ]
    )
    blocks = block_table(w6_steps(clips, 7.0))
    assert list(blocks["steps"]) == ["1-5", "6-10"] and np.allclose(blocks["strength"], 2.0)


def test_stage0_loss_bins_percent():
    from audiocfg.analysis.stage0 import loss_bins

    losses = pd.DataFrame(
        [
            dict(id=i, bin=1, sigma_hi=500, sigma_lo=200, null=n, loss=v)
            for i in (1, 2)
            for n, v in (("zero", 1.0), ("learned", 0.98))
        ]
    )
    assert np.allclose(loss_bins(losses)["learned_vs_zero_pct"], -2.0)


def _replica(root, name, tracks, seed=None, late=False, gain=0.001, null_scale=1.0):
    import json

    import torch

    from audiocfg.nulls.variants import save_null

    d = root / name
    d.mkdir()
    cfg = {"master_seed": 2026, "null_tracks": f"data/{tracks}.csv"}
    if seed is not None:
        cfg["train_seed"] = seed
    if late:
        cfg["sigma_range"] = [0.3, 13.0]
    (d / "manifest.json").write_text(json.dumps({"config": cfg, "git": {"commit": "abcdef123"}}))
    report = {
        "p0_learned_zero": {"mean": gain, "lo": gain / 2, "hi": gain * 2, "n": 4},
        "val_mean_loss": {"zero": 0.75, "learned_zero": 0.75 - gain},
    }
    (d / "report.json").write_text(json.dumps(report))
    pd.DataFrame({"id": list("abcd"), "zero": 0.75, "learned_zero": 0.75 - gain}).to_csv(
        d / "val_losses.csv", index=False
    )
    null = torch.ones(5, 32) * null_scale
    null[0, 0] += seed or 0
    save_null(d / "x_learned_zero.safetensors", null)
    return d


def test_null_replicas_report(tmp_path):
    from audiocfg.analysis.replicas import (
        cosine_matrix,
        cosine_summary,
        load_runs,
        pooled_gain,
        probe_spread,
        spread,
    )

    dirs = [
        _replica(tmp_path, "null_music_v1", "null_tracks"),
        _replica(tmp_path, "null_music_v1_s2027", "null_tracks", 2027, gain=0.003),
        _replica(tmp_path, "null_music_B_s2026", "null_tracks_B", 2026, gain=0.002),
        _replica(tmp_path, "null_music_late_s2026", "null_tracks", 2026, late=True),
    ]
    runs = load_runs(dirs)
    assert set(runs.label) == {"N_A_s2026", "N_A_s2027", "N_B_s2026", "L_A_s2026"}
    sp = spread(runs).set_index(["variant", "set"])
    assert sp.loc[("N", "A"), "mean"] == pytest.approx(0.002)
    assert sp.loc[("N", "all"), "n"] == 2
    pooled = pooled_gain(runs, dirs)
    assert pooled["N"]["mean"] == pytest.approx(0.002) and pooled["N"]["runs"] == 3
    cos = cosine_matrix(runs)
    assert np.allclose(np.diag(cos), 1)
    kinds = set(cosine_summary(cos)["pair"])
    assert {"N_same_set", "N_other_set", "N_vs_L"} <= kinds
    blocks = pd.DataFrame(
        {"null": ["N_A_s1", "N_B_s2", "t5_music"], "steps": "1-5", "strength": [1.0, 3.0, 9.0]}
    )
    rep = probe_spread(blocks, "strength", ["steps"])
    assert len(rep) == 1 and rep["mean"].iat[0] == 2.0 and rep["count"].iat[0] == 2


def test_extreme_pairs_blind_and_by_delta():
    from audiocfg.listen.abx import extreme_pairs

    rows = []
    for p in range(6):
        for k in range(2):
            for null, pq in (("Z", 7.0), ("S", 7.0 + p + k / 10)):
                rows.append(
                    {"null": null, "guidance": 7.0, "prompt_id": f"p{p}", "sample": k}
                    | {"text": f"t{p}", "clip": f"{null}/p{p}_s{k}_g7.flac"}
                    | {"PQ": pq, "PC": 0.0, "CE": 0.0, "clap": 0.0}
                )
    pairs = extreme_pairs(pd.DataFrame(rows), "S", "Z", k=2)
    assert pairs.equals(extreme_pairs(pd.DataFrame(rows), "S", "Z", k=2))
    top = pairs[pairs.condition == "top"].set_index("prompt_id")
    bottom = pairs[pairs.condition == "bottom"].set_index("prompt_id")
    assert set(top.index) == {"p5", "p4"} and (top["sample"] == 1).all()
    assert set(bottom.index) == {"p0", "p1"} and (bottom["sample"] == 0).all()
    for _, r in pairs.iterrows():
        learned = r["clip_a"] if r["a_is"] == "learned" else r["clip_b"]
        assert learned.startswith("S/") and f"_s{r['sample']}_" in learned


def test_tally_skips_questions_missing_in_answers():
    from audiocfg.listen.abx import make_pairs, tally

    pairs = make_pairs(_toy_clips())
    answers = pd.DataFrame({"listener": "x", "pair_id": pairs["pair_id"], "quality": "A"})
    assert set(tally(answers, pairs)["question"]) == {"quality"}


def test_null_plane_recovers_side_length_from_projection():
    import torch

    from audiocfg.analysis.stage0 import null_plane
    from audiocfg.models.sao import null_projection, side_part

    gen = torch.Generator().manual_seed(0)
    u, c, p = (torch.randn(1, 64, 32, generator=gen) for _ in range(3))
    beta, g_eff, rho = null_projection(u, c, p, torch.tensor([7.0]))[0].tolist()
    geo = null_plane(beta, g_eff, rho, 7.0)
    s = side_part(u, c, p).flatten().norm() / (c - u).flatten().norm()
    assert geo["s"] == pytest.approx(float(s), rel=1e-4)
    assert geo["ratio"] == pytest.approx(rho / np.sqrt(1 - rho**2))
