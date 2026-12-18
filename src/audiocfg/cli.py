"""Command-line entry point: one command per pipeline stage (added step by step)."""

from pathlib import Path

import typer

from audiocfg import __version__

app = typer.Typer(no_args_is_help=True, add_completion=False, help="AudioCFG pipeline.")


@app.callback()
def main() -> None:
    """AudioCFG: learned global CFG null for a frozen Stable Audio Open."""


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


@app.command()
def generate(
    prompt: str,
    out: Path = Path("outputs/single/clip.wav"),
    guidance: float = 7.0,
    null: str = "zero",
    seed: int = 0,
    steps: int = 50,
    seconds: float = 10.0,
    dtype: str = "auto",
) -> None:
    """Generate one clip with a given null (zero, t5_empty or a .safetensors file)."""
    import time

    import soundfile as sf

    from audiocfg.models.sao import StableAudio
    from audiocfg.nulls.variants import resolve_null

    sao = StableAudio.load(dtype=dtype)
    null_text = resolve_null(null, sao)
    t0 = time.perf_counter()
    result = sao.sample([prompt], [seed], guidance, null_text, num_steps=steps, seconds=seconds)
    elapsed = time.perf_counter() - t0
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out, result.audio[0].float().cpu().numpy().T, result.sample_rate)
    typer.echo(f"{out}  ({elapsed:.1f} s, dtype={sao.dtype}, device={sao.device})")


@app.command("prepare-data")
def prepare_data(config: Path = Path("configs/data.yaml")) -> None:
    import pandas as pd

    from audiocfg.data.fma_subset import split_by_artist
    from audiocfg.data.prompts import eval_prompts, sanity_tracks
    from audiocfg.repro.config import DataConfig
    from audiocfg.repro.manifest import build_manifest, write_manifest

    cfg = DataConfig.from_yaml(config)
    out_dir = Path(cfg.output_dir)
    song_describer = pd.read_csv(cfg.song_describer_csv)
    prompts = eval_prompts(
        song_describer,
        pd.read_csv(cfg.clotho_captions_csv),
        cfg.prompts_per_domain,
        cfg.master_seed,
    )
    pool = pd.read_csv(cfg.sao_fma_tracks, encoding="utf-8-sig")
    sets = [
        split_by_artist(pool, cfg.null_train_tracks, cfg.null_val_tracks, cfg.master_seed, k)
        for k in range(cfg.null_train_sets)
    ]
    tracks = sets[0]
    sanity = sanity_tracks(
        song_describer,
        prompts.loc[prompts.domain == "music", "source_id"],
        cfg.sanity_tracks,
        cfg.master_seed,
    )
    prompts_path, tracks_path = out_dir / "eval_prompts.csv", out_dir / "null_tracks.csv"
    sanity_path = out_dir / "sanity_tracks.csv"
    sanity.to_csv(sanity_path, index=False, lineterminator="\n")
    prompts.to_csv(prompts_path, index=False, lineterminator="\n")
    tracks.to_csv(tracks_path, index=False, lineterminator="\n")
    extra_sets = {}
    for k, part in enumerate(sets[1:], start=1):
        path = out_dir / f"null_tracks_{chr(ord('A') + k)}.csv"
        part.to_csv(path, index=False, lineterminator="\n")
        extra_sets[path.stem] = path
    manifest = build_manifest(
        cfg,
        inputs={
            "sao_fma_tracks": cfg.sao_fma_tracks,
            "song_describer_csv": cfg.song_describer_csv,
            "clotho_captions_csv": cfg.clotho_captions_csv,
        },
        outputs={
            "eval_prompts": prompts_path,
            "null_tracks": tracks_path,
            "sanity_tracks": sanity_path,
        }
        | extra_sets,
    )
    write_manifest(out_dir / "data_manifest.json", manifest)
    typer.echo(prompts.groupby("domain").size().to_string())
    typer.echo(tracks.groupby("split").agg(tracks=("id", "size"), artists=("author", "nunique")))


@app.command("train-null")
def train_null_cmd(
    fma_root: Path,
    song_describer_audio: Path,
    config: Path = Path("configs/null_music_v1.yaml"),
    model: str = "stabilityai/stable-audio-open-1.0",
    out: Path | None = None,
    train_seed: int | None = None,
    latents: Path | None = None,
    encode_only: bool = False,
) -> None:
    from audiocfg.models.sao import StableAudio
    from audiocfg.repro.config import NullTrainConfig
    from audiocfg.train.run import run_null_experiment

    cfg = NullTrainConfig.from_yaml(config)
    if train_seed is not None:
        cfg = NullTrainConfig.model_validate(cfg.model_dump() | {"train_seed": train_seed})
    sao = StableAudio.load(model, dtype="auto", offload="off")
    out = out or cfg.run_dir()
    run_null_experiment(sao, cfg, fma_root, song_describer_audio, out, latents, encode_only)


@app.command()
def sweep(
    config: Path = Path("configs/sweep_pilot_A.yaml"),
    model: str = "stabilityai/stable-audio-open-1.0",
    out: Path | None = None,
    shard: int = 0,
    shards: int = 1,
) -> None:
    from audiocfg.generate.sweep import run_sweep
    from audiocfg.models.sao import StableAudio
    from audiocfg.repro.config import SweepConfig

    cfg = SweepConfig.from_yaml(config)
    sao = StableAudio.load(model, dtype="auto", offload="off")
    out = out or cfg.run_dir()
    out.mkdir(parents=True, exist_ok=True)
    run_sweep(sao, cfg, out, shard, shards)


@app.command("stage0")
def stage0_cmd(
    config: Path = Path("configs/stage0.yaml"),
    model: str = "stabilityai/stable-audio-open-1.0",
    out: Path | None = None,
    guidance: list[float] | None = None,
) -> None:
    from audiocfg.generate.stage0 import run_trajectory
    from audiocfg.models.sao import StableAudio
    from audiocfg.repro.config import Stage0Config
    from audiocfg.repro.manifest import build_manifest, write_manifest

    cfg = Stage0Config.from_yaml(config)
    sao = StableAudio.load(model, dtype="auto", offload="off")
    out = out or cfg.run_dir()
    out.mkdir(parents=True, exist_ok=True)
    paths, check = run_trajectory(sao, cfg, out, guidance)
    inputs = {"prompts": cfg.prompts}
    inputs |= {f"null_{k}": v for k, v in cfg.probe_nulls.items() if v.endswith(".safetensors")}
    tag = "_".join(f"g{g:g}" for g in guidance or cfg.guidance)
    manifest = build_manifest(
        cfg, inputs=inputs, outputs={p.stem: p for p in paths}, extra={"guidance": tag} | check
    )
    write_manifest(out / f"manifest_{tag}.json", manifest)
    typer.echo(f"-> {', '.join(map(str, paths))}")


@app.command("stage0-losses")
def stage0_losses_cmd(
    fma_root: Path,
    config: Path = Path("configs/stage0.yaml"),
    model: str = "stabilityai/stable-audio-open-1.0",
    out: Path | None = None,
) -> None:
    import json

    import pandas as pd

    from audiocfg.analysis.bootstrap import check_ci
    from audiocfg.data.latents import encode_files, load_latents, save_latents
    from audiocfg.generate.stage0 import run_sigma_losses
    from audiocfg.models.sao import StableAudio
    from audiocfg.repro.config import Stage0Config
    from audiocfg.repro.manifest import build_manifest, write_manifest

    cfg = Stage0Config.from_yaml(config)
    sao = StableAudio.load(model, dtype="auto", offload="off")
    out = out or cfg.run_dir()
    out.mkdir(parents=True, exist_ok=True)
    cache_path = out / "latents_val.safetensors"
    if cache_path.exists():
        cache = load_latents(cache_path)
    else:
        rows = pd.read_csv(cfg.null_tracks)
        rows = rows[rows.split == "val"]
        paths = [str(fma_root / p) for p in rows["fma_large_path"]]
        ids = rows["id"].astype(str).tolist()
        cache = encode_files(sao, paths, ids, cfg.master_seed, cfg.max_seconds)
        save_latents(cache_path, cache)
    path, rule = run_sigma_losses(sao, cfg, cache, out)
    rule = {"tracks": len(cache["ids"]), "failed": len(cache["failed"])} | rule
    (out / "loss_rule.json").write_text(json.dumps(check_ci(rule), indent=2))
    inputs = {"null_tracks": cfg.null_tracks}
    inputs |= {f"null_{k}": v for k, v in cfg.probe_nulls.items() if v.endswith(".safetensors")}
    outputs = {"losses_sigma": path, "loss_rule": out / "loss_rule.json"}
    write_manifest(
        out / "manifest_losses.json", build_manifest(cfg, inputs=inputs, outputs=outputs)
    )
    typer.echo(json.dumps(rule, indent=1))


@app.command("stage0-report")
def stage0_report(
    stage0_dir: Path = Path("results/stage0"),
    config: Path = Path("configs/stage0.yaml"),
    w6_clips: Path | None = Path("results/sweep_pilot_A/clips.parquet"),
) -> None:
    import json

    import pandas as pd

    from audiocfg.analysis.bootstrap import check_ci
    from audiocfg.analysis.replicas import PROBE, probe_spread
    from audiocfg.analysis.stage0 import (
        block_table,
        late_summary,
        loss_bins,
        plot,
        step_table,
        w6_steps,
    )
    from audiocfg.repro.config import Stage0Config

    cfg = Stage0Config.from_yaml(config)
    csv = dict(index=False, lineterminator="\n", float_format="%.6g")
    bins = loss_bins(pd.read_csv(stage0_dir / "losses_sigma.csv"))
    bins.to_csv(stage0_dir / "summary_losses.csv", **csv)
    clips = pd.read_parquet(w6_clips) if w6_clips and w6_clips.exists() else None
    for path in sorted(stage0_dir.glob("trajectory_g*.csv")):
        traj = pd.read_csv(path)
        g = float(traj["guidance"].iloc[0])
        tag = path.stem.removeprefix("trajectory_")
        steps = step_table(traj)
        if clips is not None and (clips["guidance"] == g).any():
            steps = pd.concat([steps, w6_steps(clips, g)], ignore_index=True)
        blocks = block_table(steps)
        late = check_ci(late_summary(traj, cfg.late_sigma))
        steps.to_csv(stage0_dir / f"summary_steps_{tag}.csv", **csv)
        blocks.to_csv(stage0_dir / f"summary_blocks_{tag}.csv", **csv)
        (stage0_dir / f"summary_late_{tag}.json").write_text(json.dumps(late, indent=2))
        plot(blocks, steps, bins, g, stage0_dir / f"stage0_{tag}.png")
        if blocks["null"].str.match(PROBE).any():
            rep = probe_spread(blocks, "strength", ["steps"])
            rep.to_csv(stage0_dir / f"summary_replicas_{tag}.csv", **csv)
        wide = blocks.pivot(index="steps", columns="null", values="strength")
        typer.echo(wide.reindex(blocks["steps"].unique()).round(2).to_string())
        typer.echo(json.dumps({k: v for k, v in late.items() if isinstance(v, dict)}, indent=1))


@app.command("ablation-report")
def ablation_report(
    score_dirs: list[Path],
    out: Path = typer.Option(..., help="report directory"),
    ref: str = "Z",
    n_boot: int = 1000,
) -> None:
    """Scores of several runs (parts, ablation_iso) are pooled; clips pair on prompt, seed, g."""
    import json

    import pandas as pd

    from audiocfg.analysis.ablation import matched_clap, paired_vs_ref, plot, summary
    from audiocfg.analysis.bootstrap import check_ci
    from audiocfg.repro.config import ScoreConfig
    from audiocfg.repro.manifest import build_manifest, write_manifest

    scores = pd.concat([pd.read_parquet(d / "scores.parquet") for d in score_dirs])
    scores = scores.drop_duplicates(["null", "prompt_id", "sample", "guidance"]).reset_index(
        drop=True
    )
    out.mkdir(parents=True, exist_ok=True)
    csv = dict(index=False, lineterminator="\n", float_format="%.6g")
    table = summary(scores)
    names = ("summary", "paired_vs_ref", "paired_vs_ref_unclipped", "matched_clap")
    paths = {k: out / f"{k}.csv" for k in names}
    table.to_csv(paths["summary"], **csv)
    check_ci(paired_vs_ref(scores, ref)).to_csv(paths["paired_vs_ref"], **csv)
    unclipped = paired_vs_ref(scores, ref, unclipped=True)
    check_ci(unclipped).to_csv(paths["paired_vs_ref_unclipped"], **csv)
    check_ci(matched_clap(scores, ref, n_boot=n_boot)).to_csv(paths["matched_clap"], **csv)
    paths["plot"] = out / "clap_pq.png"
    plot(table, paths["plot"], ref)
    score_manifest = json.loads((score_dirs[0] / "manifest.json").read_text())
    cfg = ScoreConfig.model_validate(score_manifest["config"])
    manifest = build_manifest(
        cfg,
        inputs={f"scores_{d.name}": d / "scores.parquet" for d in score_dirs},
        outputs=paths,
        extra={"ref": ref, "n_boot": n_boot, "clips": len(scores)},
    )
    write_manifest(out / "manifest.json", manifest)
    typer.echo(table.round(3).to_string())


@app.command("select-dev")
def select_dev(
    score_dirs: list[Path],
    config: Path = Path("configs/select_dev.yaml"),
    out: Path = Path("results/select_dev"),
) -> None:
    """Proposal 4.3: which S_late configurations meet conditions 2-4 on dev."""
    import pandas as pd

    from audiocfg.analysis.selection import prompt_table, screen
    from audiocfg.repro.config import SelectConfig
    from audiocfg.repro.manifest import build_manifest, write_manifest

    cfg = SelectConfig.from_yaml(config)
    keys = ["null", "prompt_id", "sample", "guidance"]
    scores = pd.concat([pd.read_parquet(d / "scores.parquet") for d in score_dirs])
    diversity = pd.concat([pd.read_parquet(d / "diversity.parquet") for d in score_dirs])
    pp = prompt_table(
        scores.drop_duplicates(keys), diversity.drop_duplicates(["null", "prompt_id", "guidance"])
    )
    table, matched = screen(pp, cfg)
    out.mkdir(parents=True, exist_ok=True)
    csv = dict(index=False, lineterminator="\n", float_format="%.6g")
    paths = {"screen": out / "screen.csv", "matched": out / "matched.csv"}
    paths |= {"prompt_means": out / "prompt_means.csv"}
    table.to_csv(paths["screen"], **csv)
    matched.to_csv(paths["matched"], **csv)
    pp.to_csv(paths["prompt_means"], **csv)
    kinds = ("scores", "diversity")
    inputs = {f"{k}_{d.name}": d / f"{k}.parquet" for d in score_dirs for k in kinds}
    write_manifest(out / "manifest.json", build_manifest(cfg, inputs=inputs, outputs=paths))
    shown = ["null", "guidance", "clap_model", "pc_lo", "ccds_lo", "net_worse_hi", "passes"]
    typer.echo(table[shown].round(3).to_string(index=False))


@app.command("cause-report")
def cause_report(
    score_dirs: list[Path],
    config: Path = Path("configs/cause.yaml"),
    out: Path = Path("results/cause"),
) -> None:
    """Uwagi 7.12: additivity of the two null parts, PQ beyond PC and CLAP, PQ per CLAP, dose."""
    import pandas as pd

    from audiocfg.analysis.bootstrap import check_ci
    from audiocfg.analysis.cause import additivity, dose, exchange, mediation, ref_slope
    from audiocfg.repro.config import CauseConfig
    from audiocfg.repro.manifest import build_manifest, write_manifest

    cfg = CauseConfig.from_yaml(config)
    scores = pd.concat([pd.read_parquet(d / "scores.parquet") for d in score_dirs])
    scores = scores.drop_duplicates(["null", "prompt_id", "sample", "guidance"])
    tables = {
        "additivity": additivity(scores, cfg),
        "mediation": mediation(scores, cfg),
        "ref_slope": ref_slope(scores, cfg),
        "exchange": exchange(scores, cfg),
        "dose": dose(scores, cfg),
    }
    out.mkdir(parents=True, exist_ok=True)
    csv = dict(index=False, lineterminator="\n", float_format="%.6g")
    paths = {}
    for name, table in tables.items():
        if table.empty:
            continue
        paths[name] = out / f"{name}.csv"
        check_ci(table, name).to_csv(paths[name], **csv)
    inputs = {f"scores_{d.name}": d / "scores.parquet" for d in score_dirs}
    write_manifest(out / "manifest.json", build_manifest(cfg, inputs=inputs, outputs=paths))
    for name in paths:
        typer.echo(f"{name}:\n" + tables[name].round(3).to_string(index=False))


@app.command("rotated-null")
def rotated_null_cmd(
    null: Path,
    out: Path = typer.Option(..., help=".safetensors"),
    seed: int = 2026,
) -> None:
    """Control null: same norms and token angles as NULL, random orientation (uwagi 7.12)."""
    from audiocfg.nulls.variants import load_null, rotated_null, save_null

    src = load_null(null)
    rot = rotated_null(src, seed)
    save_null(out, rot, {"source": null.as_posix(), "seed": seed, "kind": "rotated"})
    cos = float((src.flatten() @ rot.flatten()) / (src.norm() * rot.norm()))
    typer.echo(f"{out}: norm {rot.norm():.4f} (source {src.norm():.4f}), cos to source {cos:+.4f}")


@app.command("null-replicas-report")
def null_replicas_report(
    results: Path = Path("results"), out: Path = Path("results/null_replicas")
) -> None:
    import json

    from audiocfg.analysis.bootstrap import check_ci
    from audiocfg.analysis.replicas import (
        cosine_matrix,
        cosine_summary,
        load_runs,
        plot,
        pooled_gain,
        spread,
    )

    dirs = sorted(d for d in results.glob("null_music_*") if (d / "report.json").exists())
    out.mkdir(parents=True, exist_ok=True)
    csv = dict(index=False, lineterminator="\n", float_format="%.6g")
    runs = load_runs(dirs)
    runs.drop(columns="null").to_csv(out / "runs.csv", **csv)
    spread(runs).to_csv(out / "spread_p0.csv", **csv)
    cos = cosine_matrix(runs)
    cos.to_csv(out / "cosine.csv", float_format="%.6f", lineterminator="\n")
    cosine_summary(cos).to_csv(out / "cosine_summary.csv", **csv)
    pooled = check_ci(pooled_gain(runs, [results / r for r in runs["run"]]))
    (out / "pooled_gain.json").write_text(json.dumps(pooled, indent=2))
    plot(runs, cos, out / "replicas.png")
    typer.echo(runs[["label", "p0", "p0_lo", "p0_hi"]].to_string(index=False))
    typer.echo(json.dumps(pooled, indent=1))


@app.command("collect-sweep")
def collect_sweep(
    config: Path = Path("configs/sweep_pilot_A.yaml"), out: Path | None = None
) -> None:
    from audiocfg.generate.sweep import build_jobs, collect, input_files, sweep_prompts
    from audiocfg.repro.config import SweepConfig
    from audiocfg.repro.manifest import build_manifest, write_manifest

    cfg = SweepConfig.from_yaml(config)
    out = out or cfg.run_dir()
    clips = collect(out, () if cfg.variants else tuple(cfg.nulls))
    expected = len(build_jobs(sweep_prompts(cfg), cfg))
    path = out / "clips.parquet"
    clips.to_parquet(path, index=False)
    manifest = build_manifest(
        cfg,
        inputs=input_files(cfg),
        outputs={"clips": path},
        extra={"jobs": expected, "rows": len(clips)},
    )
    write_manifest(out / "manifest.json", manifest)
    typer.echo(f"{len(clips)} rows ({expected} generated jobs) -> {path}")


@app.command()
def score(
    sweep_dir: Path,
    reference: Path | None = None,
    config: Path = Path("configs/score_pilot_A.yaml"),
    out: Path | None = None,
) -> None:
    from audiocfg.metrics.score import score_sweep
    from audiocfg.repro.config import ScoreConfig
    from audiocfg.repro.manifest import build_manifest, write_manifest

    cfg = ScoreConfig.from_yaml(config)
    out = out or cfg.run_dir()
    clips = sweep_dir / "clips.parquet"
    paths = score_sweep(cfg, clips, sweep_dir / "audio", reference, out)
    manifest = build_manifest(cfg, inputs={"clips": clips}, outputs=paths)
    write_manifest(out / "manifest.json", manifest)
    typer.echo(f"scores -> {out}")


@app.command()
def analyze(
    score_dir: Path = Path("results/score_pilot_A"),
    out: Path = Path("results/analysis_pilot_A"),
    n_boot: int = 2000,
    criterion: Path | None = None,
    clap: str = "clap",
) -> None:
    import pandas as pd

    from audiocfg.analysis.bootstrap import check_ci
    from audiocfg.analysis.pareto import curves, matched_clap_test, per_prompt, same_g_differences

    scores = pd.read_parquet(score_dir / "scores.parquet")
    table = per_prompt(
        scores.assign(clap=scores[clap]),
        pd.read_parquet(score_dir / "diversity.parquet"),
    )
    out.mkdir(parents=True, exist_ok=True)
    results = {
        "curves": curves(table),
        "same_g": same_g_differences(table),
        "matched_clap": matched_clap_test(table, n_boot=n_boot),
    }
    if criterion is not None:
        from audiocfg.analysis.criterion import verdict
        from audiocfg.repro.config import CriterionConfig

        crit = CriterionConfig.from_yaml(criterion)
        results["matched_clap"] = matched_clap_test(
            table, n_boot=crit.n_boot, seed=crit.master_seed, level=crit.level
        )
        fd_path = score_dir / "fd_music.csv"
        fd = pd.read_csv(fd_path) if fd_path.exists() else None
        results["verdict"] = verdict(results["matched_clap"], crit, fd)
    for name, df in results.items():
        if "lo" in df:
            check_ci(df, name)
        df.to_csv(out / f"{name}.csv", index=False, lineterminator="\n", float_format="%.6g")
    typer.echo(results["matched_clap"].round(3).to_string(index=False))
    if "verdict" in results:
        typer.echo(results["verdict"].to_string(index=False))


@app.command("listen-pairs")
def listen_pairs(
    clips: Path = Path("results/sweep_pilot_A/clips.parquet"),
    out: Path = Path("results/listen_pilot_A/pairs.csv"),
    seed: int = 2026,
) -> None:
    import pandas as pd

    from audiocfg.listen.abx import make_pairs

    out.parent.mkdir(parents=True, exist_ok=True)
    pairs = make_pairs(pd.read_parquet(clips), seed=seed)
    pairs.to_csv(out, index=False, lineterminator="\n")
    typer.echo(f"{len(pairs)} pairs -> {out}")


@app.command("listen-extremes")
def listen_extremes(
    score_dirs: list[Path],
    out: Path = typer.Option(..., help="pairs.csv"),
    null: str = "S_perp25",
    ref: str = "Z",
    g: float = 7.0,
    k: int = 5,
    seed: int = 2026,
) -> None:
    """Pairs null vs ref with the k largest and k smallest PQ change, one per prompt."""
    import json

    import pandas as pd

    from audiocfg.listen.abx import extreme_pairs
    from audiocfg.repro.config import ScoreConfig
    from audiocfg.repro.manifest import build_manifest, write_manifest

    scores = pd.concat([pd.read_parquet(d / "scores.parquet") for d in score_dirs])
    scores = scores.drop_duplicates(["null", "prompt_id", "sample", "guidance"])
    pairs = extreme_pairs(scores, null, ref, g, k, seed=seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(out, index=False, lineterminator="\n", float_format="%.6g")
    score_manifest = json.loads((score_dirs[0] / "manifest.json").read_text())
    cfg = ScoreConfig.model_validate(score_manifest["config"])
    manifest = build_manifest(
        cfg,
        inputs={f"scores_{d.name}": d / "scores.parquet" for d in score_dirs},
        outputs={"pairs": out},
        extra={"null": null, "ref": ref, "g": g, "k": k, "seed": seed},
    )
    write_manifest(out.parent / "manifest.json", manifest)
    shown = pairs.drop(columns=["text", "clip_a", "clip_b", "a_is"])
    typer.echo(shown.round(3).to_string(index=False))


@app.command("listen-audio")
def listen_audio(
    audio_root: Path,
    pairs: Path = Path("results/listen_pilot_A/pairs.csv"),
    out: Path = Path("outputs/listen_pilot_A"),
) -> None:
    import pandas as pd

    from audiocfg.listen.abx import export_audio

    typer.echo(f"-> {export_audio(pd.read_csv(pairs), audio_root, out)}")


@app.command("listen-tally")
def listen_tally(
    answers: Path = Path("results/listen_pilot_A/answers"),
    pairs: Path = Path("results/listen_pilot_A/pairs.csv"),
    out: Path = Path("results/listen_pilot_A/tally.csv"),
) -> None:
    import pandas as pd

    from audiocfg.analysis.bootstrap import check_ci
    from audiocfg.listen.abx import load_answers, tally

    result = check_ci(tally(load_answers(answers), pd.read_csv(pairs)), "tally")
    result.to_csv(out, index=False, lineterminator="\n", float_format="%.4g")
    typer.echo(result.round(3).to_string(index=False))


if __name__ == "__main__":
    app()
