import numpy as np
import pandas as pd
import pytest
import torch
from test_sao import _ToySAO

from audiocfg.generate.schedule import (
    build_schedule,
    cads_gamma,
    cads_noise,
    load_g_curve,
    step_plan,
    t_cads,
)
from audiocfg.repro.config import SweepConfig, Variant

STEPS = 6
ARGS = (["a", "bbb"], [1, 2])
G = [7.0, 3.0]


def V(**kw):
    return Variant(guidance=(3,), **kw)


def test_step_plan_windows_are_one_based_and_inclusive():
    alpha, par, scale = step_plan(V(window_null="n", start=3), 5, STEPS)
    assert alpha.tolist() == [False, False, True, True, True, True]
    assert not par.any() and (scale == 5).all()
    alpha, _, _ = step_plan(V(window_null="n", end=2), 5, STEPS)
    assert alpha.tolist() == [True, True, False, False, False, False]
    alpha, par, _ = step_plan(V(window_null="n", start=4, parallel=True), 5, STEPS)
    assert not alpha.any() and par.tolist() == [False] * 3 + [True] * 3
    _, _, scale = step_plan(V(start=2, end=4, outside_g=1), 5, STEPS)
    assert scale.tolist() == [1, 5, 5, 5, 1, 1]
    curve = np.arange(1.0, STEPS + 1)
    _, _, scale = step_plan(V(g_curve="x", start=5), 7, STEPS, curve)
    assert scale.tolist() == [7, 7, 7, 7, 5, 6]
    with pytest.raises(ValueError):
        step_plan(V(g_curve="x"), 7, STEPS)


def test_variant_validation():
    with pytest.raises(ValueError):
        V(parallel=True)
    with pytest.raises(ValueError):
        V(parallel=True, window_null="n", base_null="m")
    with pytest.raises(ValueError):
        V(g_curve="x", window_null="n")
    with pytest.raises(ValueError):
        V(cads_tau=(0.9, 0.6))
    for bad in (dict(side="null"), dict(side="random", window_null="n", parallel=True)):
        with pytest.raises(ValueError):
            V(**bad)
    alpha, par, _ = step_plan(V(window_null="n", side="null"), 5, STEPS)
    assert not alpha.any() and not par.any()


def test_cads_time_matches_proposal_steps():
    from diffusers import CosineDPMSolverMultistepScheduler
    from test_train import SAO_SCHEDULER

    sched = CosineDPMSolverMultistepScheduler(**SAO_SCHEDULER)
    sched.set_timesteps(50)
    t = np.array([t_cads(s) for s in sched.sigmas[:50]])
    assert t[0] == pytest.approx(1) and t[-1] == pytest.approx(0)
    assert t[4] > 0.9 > t[5]  # tau2 between steps 5 and 6
    assert t[19] > 0.6 > t[20]  # tau1 around step 20
    gamma = cads_gamma(0.75, torch.tensor([0.6]), torch.tensor([0.9]))
    assert gamma.item() == pytest.approx(0.5)
    assert cads_gamma(0.95, torch.tensor([0.6]), torch.tensor([0.9])).item() == 0
    assert cads_gamma(0.3, torch.tensor([0.6]), torch.tensor([0.9])).item() == 1


def test_cads_noise_rescales_to_clean_stats():
    y = torch.randn(2, 5, 4) * 3 + 1
    noise = torch.randn(2, 5, 4)
    one = torch.ones(2)
    same = cads_noise(y, one, torch.full((2,), 0.25), one, noise)
    assert torch.allclose(same, y, atol=1e-5)
    out = cads_noise(y, torch.zeros(2), torch.full((2,), 0.25), one, noise)
    assert torch.allclose(out.mean((1, 2)), y.mean((1, 2)), atol=1e-5)
    assert torch.allclose(out.std((1, 2)), y.std((1, 2)), atol=1e-5)
    raw = cads_noise(y, torch.zeros(2), torch.full((2,), 0.25), torch.zeros(2), noise)
    assert torch.allclose(raw, 0.25 * noise)


def _run(sao, variants, nulls=None, curves=None, base=None):
    zero = torch.zeros(sao.text_shape)
    nulls = nulls or [zero, zero]
    schedule = build_schedule(variants, G, nulls, STEPS, curves)
    base = torch.stack([zero, zero]) if base is None else base
    return sao.sample(*ARGS, G, null_text=base, num_steps=STEPS, decode=False, schedule=schedule)


def test_schedule_reduces_to_plain_cfg():
    sao = _ToySAO()
    zero, other = torch.zeros(sao.text_shape), torch.randn(sao.text_shape)
    plain = sao.sample(*ARGS, G, null_text=zero, num_steps=STEPS, decode=False)
    learned = sao.sample(*ARGS, G, null_text=other, num_steps=STEPS, decode=False)

    z = _run(sao, [V(), V()])
    assert torch.allclose(z.latents, plain.latents) and torch.allclose(
        z.guidance_rms, plain.guidance_rms
    )
    late_from_1 = _run(sao, [V(window_null="n", start=1)] * 2, nulls=[other, other])
    assert torch.allclose(late_from_1.latents, learned.latents)
    empty_window = _run(sao, [V(window_null="n", start=STEPS + 1)] * 2, nulls=[other, other])
    assert torch.allclose(empty_window.latents, plain.latents)
    par_zero = _run(sao, [V(window_null="n", parallel=True)] * 2)
    assert torch.allclose(par_zero.latents, plain.latents, atol=1e-6)
    curve = [np.full(STEPS, g) for g in G]
    z_late = _run(sao, [V(g_curve="x", start=2)] * 2, curves=curve)
    assert torch.allclose(z_late.latents, plain.latents)
    interval_all = _run(sao, [V(outside_g=1, start=1)] * 2)
    assert torch.allclose(interval_all.latents, plain.latents)
    for side in ("null", "random"):
        zero_side = _run(sao, [V(window_null="n", side=side)] * 2)
        assert torch.allclose(zero_side.latents, plain.latents, atol=1e-6)
    cads_off = _run(sao, [V(cads_noise=0.0)] * 2)
    assert torch.allclose(cads_off.latents, plain.latents)


def test_schedule_variants_change_the_trajectory_where_they_should():
    sao = _ToySAO()
    zero, other = torch.zeros(sao.text_shape), torch.randn(sao.text_shape)
    plain = _run(sao, [V(), V()])
    late = _run(sao, [V(window_null="n", start=4), V()], nulls=[other, zero])
    assert not torch.allclose(late.latents[0], plain.latents[0])
    assert torch.allclose(late.latents[1], plain.latents[1])
    assert torch.allclose(late.guidance_rms[0, :3], plain.guidance_rms[0, :3])
    par = _run(sao, [V(window_null="n", start=4, parallel=True)] * 2, nulls=[other, other])
    assert not torch.allclose(par.latents, plain.latents)
    assert not torch.allclose(
        par.latents, _run(sao, [V(window_null="n", start=4)] * 2, nulls=[other, other]).latents
    )
    perp = _run(sao, [V(window_null="n", start=4, side="null")] * 2, nulls=[other, other])
    rand = _run(sao, [V(window_null="n", start=4, side="random")] * 2, nulls=[other, other])
    for x in (perp, rand):
        assert not torch.allclose(x.latents, plain.latents)
        assert not torch.allclose(x.latents, par.latents)
    assert not torch.allclose(perp.latents, rand.latents)
    again = _run(sao, [V(window_null="n", start=4, side="random")] * 2, nulls=[other, other])
    assert torch.equal(rand.latents, again.latents)
    interval = _run(sao, [V(start=3, end=4, outside_g=1)] * 2)
    assert not torch.allclose(interval.latents, plain.latents)
    cads = _run(sao, [V(cads_noise=0.25, cads_tau=(0.0, 1.0))] * 2)
    assert not torch.allclose(cads.latents, plain.latents)
    again = _run(sao, [V(cads_noise=0.25, cads_tau=(0.0, 1.0))] * 2)
    assert torch.equal(cads.latents, again.latents)


def test_parallel_keeps_only_the_along_d_part():
    from audiocfg.models.sao import combine_cfg, null_projection

    torch.manual_seed(0)
    u, c, n = torch.randn(3, 2, 4, 6).unbind(0)
    g = torch.tensor([4.5, 3.0])
    g_eff = null_projection(u, c, n, g)[:, 1]
    along = combine_cfg(u, c, g_eff)
    full = n + g.view(-1, 1, 1) * (c - n)
    d, delta = (c - u).flatten(1), (n - u).flatten(1)
    beta = (delta * d).sum(1) / d.pow(2).sum(1)
    side = (delta - beta[:, None] * d).view_as(u)
    assert torch.allclose(full - along, (1 - g).view(-1, 1, 1) * side, atol=1e-5)


def test_side_variants_split_the_null_into_along_and_side():
    from audiocfg.models.sao import combine_cfg, null_projection, random_side, side_part

    torch.manual_seed(1)
    u, c, n, noise = torch.randn(4, 2, 4, 6).unbind(0)
    g = torch.tensor([4.5, 7.0])
    gv = g.view(-1, 1, 1)
    full = n + gv * (c - n)
    plain = combine_cfg(u, c, g)
    along = combine_cfg(u, c, null_projection(u, c, n, g)[:, 1])
    side = side_part(u, c, n)
    perp = plain + (1 - gv) * side
    assert torch.allclose(full - plain, (along - plain) + (perp - plain), atol=1e-5)
    r = random_side(u, c, side, noise)
    d = (c - u).flatten(1)
    assert torch.allclose((r.flatten(1) * d).sum(1), torch.zeros(2), atol=1e-4)
    assert torch.allclose(r.flatten(1).norm(dim=1), side.flatten(1).norm(dim=1))


def test_load_g_curve(tmp_path):
    rows = [
        {"null": n, "step": k, "g_eff": k * (2 if n == "learned" else 9)}
        for n in ("learned", "w6_learned")
        for k in (2, 1, 3)
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "summary_steps_g4.5.csv", index=False)
    assert load_g_curve(tmp_path, 4.5).tolist() == [2, 4, 6]
    with pytest.raises(FileNotFoundError):
        load_g_curve(tmp_path, 7)


def test_ablation_config_matches_proposal():
    cfg = SweepConfig.from_yaml("configs/ablation_dev.yaml")
    assert sum(len(v.guidance) for v in cfg.variants.values()) == 61
    assert cfg.domain == "music" and cfg.samples_per_prompt == 3 and cfg.prompts_per_domain == 48
    for g in (3, 4.5, 7):
        assert len(load_g_curve("results/stage0", g)) == cfg.steps
    # the hash of the config that generated part 0, before side variants were added
    assert cfg.config_hash().startswith("b12b04cc11aa")


def test_isolation_config_pairs_with_ablation():
    dev = SweepConfig.from_yaml("configs/ablation_dev.yaml")
    iso = SweepConfig.from_yaml("configs/ablation_iso.yaml")
    assert sum(len(v.guidance) for v in iso.variants.values()) == 5
    assert {v.side for v in iso.variants.values()} == {None, "null", "random"}
    same = ("master_seed", "prompts", "domain", "prompts_per_domain", "first_prompt")
    same += ("samples_per_prompt", "seed_set", "steps", "seconds")
    assert all(getattr(dev, k) == getattr(iso, k) for k in same)
    late = dev.variants["S_late25"]
    for v in iso.variants.values():
        assert (v.window_null, v.start) == (late.window_null, late.start)


def test_side_scale_is_dose_of_the_side_part():
    with pytest.raises(ValueError):
        V(side_scale=2.0)
    assert "side_scale" not in V(window_null="n", side="null").model_dump()
    sao = _ToySAO()
    zero, other = torch.zeros(sao.text_shape), torch.randn(sao.text_shape)
    nulls = [other, other]
    plain = _run(sao, [V(), V()])
    perp = _run(sao, [V(window_null="n", start=4, side="null")] * 2, nulls=nulls)
    one = _run(sao, [V(window_null="n", start=4, side="null", side_scale=1.0)] * 2, nulls=nulls)
    assert torch.equal(perp.latents, one.latents)
    off = _run(sao, [V(window_null="n", start=4, side="null", side_scale=0.0)] * 2, nulls=nulls)
    assert torch.allclose(off.latents, plain.latents, atol=1e-6)
    neg = _run(sao, [V(window_null="n", start=4, side="null", side_scale=-1.0)] * 2, nulls=nulls)
    assert not torch.allclose(neg.latents, perp.latents)
    assert not torch.allclose(neg.latents, plain.latents)


def test_rotated_null_keeps_norms_and_angles():
    from audiocfg.nulls.variants import rotated_null

    x = torch.randn(5, 16)
    r = rotated_null(x, 1)
    assert torch.allclose(r.norm(dim=1), x.norm(dim=1), atol=1e-5)
    assert torch.allclose(r @ r.T, x @ x.T, atol=1e-4)
    assert torch.equal(r, rotated_null(x, 1)) and not torch.allclose(r, x)
