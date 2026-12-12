import json
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from audiocfg.generate.schedule import Schedule
from audiocfg.generate.sweep import (
    SHARED,
    build_jobs,
    collect,
    input_files,
    run_sweep,
    select_prompts,
    shard,
    sweep_prompts,
)
from audiocfg.nulls.variants import save_null
from audiocfg.repro.config import SweepConfig

pytest.importorskip("soundfile")


def prompts_csv(tmp_path, n=3):
    rows = [
        {"prompt_id": f"{d}_{i}", "domain": d, "rank": i, "text": f"{d} prompt {i}"}
        for d in ("music", "sfx")
        for i in range(n)
    ]
    path = tmp_path / "prompts.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def make_cfg(tmp_path, **kw):
    base = dict(
        name="t",
        prompts=prompts_csv(tmp_path),
        prompts_per_domain=2,
        samples_per_prompt=2,
        guidance=(1, 3, 7),
        nulls={"zero": "zero", "other": "zero"},
        steps=4,
        seconds=0.01,
        batch_size=3,
    )
    return SweepConfig(**(base | kw))


class FakeSAO:
    text_shape = (4, 3)

    def __init__(self):
        self.calls = []
        self.schedules = []

    def sample(self, prompts, seeds, guidance, null_text, num_steps, seconds, schedule=None):
        self.calls.append(list(zip(prompts, seeds, guidance, strict=True)))
        self.schedules.append((null_text, schedule))
        b = len(prompts)
        audio = torch.stack([torch.full((2, 441), s % 7 / 10) for s in seeds])
        return SimpleNamespace(
            audio=audio, guidance_rms=torch.ones(b, num_steps), sample_rate=44100
        )


def test_jobs_share_seed_across_guidance_and_null(tmp_path):
    cfg = make_cfg(tmp_path)
    prompts = select_prompts(pd.read_csv(cfg.prompts), cfg.prompts_per_domain)
    jobs = build_jobs(prompts, cfg)
    assert len(prompts) == 4
    assert len(jobs) == 4 * 2 * (1 + 2 * 2)
    assert {j.null for j in jobs if j.guidance == 1} == {SHARED}
    seeds = {}
    for j in jobs:
        seeds.setdefault((j.prompt_id, j.sample), set()).add(j.seed)
    assert all(len(s) == 1 for s in seeds.values())
    assert len({next(iter(s)) for s in seeds.values()}) == len(seeds)
    assert build_jobs(prompts, cfg) == jobs
    other = build_jobs(prompts, make_cfg(tmp_path, seed_set="B"))
    assert {j.seed for j in other}.isdisjoint({j.seed for j in jobs})


def test_shards_partition_jobs(tmp_path):
    cfg = make_cfg(tmp_path)
    jobs = build_jobs(select_prompts(pd.read_csv(cfg.prompts), 2), cfg)
    parts = [shard(jobs, i, 2) for i in range(2)]
    assert sorted(parts[0] + parts[1], key=jobs.index) == jobs
    assert not set(parts[0]) & set(parts[1])


def test_sweep_resumes_and_collects(tmp_path):
    cfg = make_cfg(tmp_path)
    out = tmp_path / "run"
    out.mkdir()
    for i in range(2):
        run_sweep(FakeSAO(), cfg, out, i, 2)
    total = len(build_jobs(select_prompts(pd.read_csv(cfg.prompts), 2), cfg))
    assert len(list((out / "audio").rglob("*.flac"))) == total

    log = out / "clips_shard0.jsonl"
    lines = log.read_text("utf-8").splitlines()
    log.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    sao = FakeSAO()
    run_sweep(sao, cfg, out, 0, 2)
    assert sum(len(c) for c in sao.calls) == 1
    redone = json.loads(log.read_text("utf-8").splitlines()[-1])
    assert redone["clip"] == json.loads(lines[-1])["clip"]

    clips = collect(out, tuple(cfg.nulls))
    assert SHARED not in set(clips["null"])
    assert len(clips) == 4 * 2 * 3 * 2
    g1 = clips[clips.guidance == 1].groupby(["prompt_id", "sample"])["clip"].nunique()
    assert (g1 == 1).all()


def test_select_prompts_window():
    prompts = pd.DataFrame(
        {"prompt_id": [f"p{i}" for i in range(6)], "domain": "music", "rank": range(6)}
    )
    assert select_prompts(prompts, 2)["prompt_id"].tolist() == ["p0", "p1"]
    assert select_prompts(prompts, 2, first=3)["prompt_id"].tolist() == ["p3", "p4"]


def test_variant_sweep_builds_one_schedule_per_batch(tmp_path):
    learned = save_null(tmp_path / "n.safetensors", torch.ones(FakeSAO.text_shape))
    variants = {
        "Z": {"guidance": [1, 3]},
        "L": {"base_null": str(learned), "guidance": [3]},
        "S_late3": {"window_null": str(learned), "start": 3, "guidance": [3, 7]},
    }
    cfg = make_cfg(tmp_path, domain="music", variants=variants, batch_size=2)
    jobs = build_jobs(select_prompts(pd.read_csv(cfg.prompts), 2), cfg)
    assert len(jobs) == 4 * 2 * 5 and {j.null for j in jobs} == set(variants)
    out = tmp_path / "run"
    out.mkdir()
    sao = FakeSAO()
    run_sweep(sao, cfg, out)
    clips = collect(out, ())
    assert len(clips) == 2 * 2 * 5 and set(clips.domain) == {"music"}
    order = [c[0] for c in sao.schedules]
    assert len(order) == 10
    for (base, sched), calls in zip(sao.schedules, sao.calls, strict=True):
        assert isinstance(sched, Schedule) and sched.steps == cfg.steps
        g = torch.tensor([c[2] for c in calls])
        if sched.alpha.any():
            assert sched.alpha.tolist() == [[False, False, True, True]] * len(calls)
            assert (base == 0).all() and (sched.window_null == 1).all()
        elif (base == 1).all():
            assert (g == 3).all()
        assert torch.equal(sched.scale[:, 0], g)
    assert cfg.config_hash() != make_cfg(tmp_path, domain="music").config_hash()
    assert len(build_jobs(sweep_prompts(cfg), cfg)) == len(clips)
    assert {k for k in input_files(cfg) if k.startswith("null_")} == {
        "null_L_base",
        "null_S_late3_window",
    }


def test_only_keeps_listed_clips_and_hash(tmp_path):
    cfg = make_cfg(tmp_path)
    only = tmp_path / "only.csv"
    pd.DataFrame({"prompt_id": ["music_1"], "sample": [1]}).to_csv(only, index=False)
    picked = make_cfg(tmp_path, only=only)
    full = build_jobs(sweep_prompts(cfg), cfg)
    jobs = build_jobs(sweep_prompts(picked), picked)
    assert jobs == [j for j in full if (j.prompt_id, j.sample) == ("music_1", 1)] and jobs
    assert make_cfg(tmp_path).config_hash() == cfg.config_hash() != picked.config_hash()
    assert input_files(picked)["only"] == str(only)


def test_listen_iso_regenerates_scored_clips():
    from pathlib import Path

    cfg = SweepConfig.from_yaml("configs/listen_iso.yaml")
    iso = SweepConfig.from_yaml("configs/ablation_iso.yaml")
    jobs = build_jobs(sweep_prompts(cfg), cfg)
    pairs = pd.read_csv(Path(cfg.only))
    assert len(jobs) == 2 * len(pairs) == 20
    seeds = {(j.prompt_id, j.sample): j.seed for j in build_jobs(sweep_prompts(iso), iso)}
    clips = set(pairs.clip_a) | set(pairs.clip_b)
    assert {j.clip for j in jobs} == clips
    assert all(seeds[(j.prompt_id, j.sample)] == j.seed for j in jobs)
    assert cfg.variants["S_perp25"] == iso.variants["S_perp25"].model_copy(
        update={"guidance": (7.0,)}
    )
