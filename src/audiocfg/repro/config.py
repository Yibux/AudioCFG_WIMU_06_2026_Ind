from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import ClassVar, Literal, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, model_serializer, model_validator

T = TypeVar("T", bound="StageConfig")


class StageConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    master_seed: int = 2026
    output_dir: Path = Path("outputs")
    unhashed_defaults: ClassVar[tuple[str, ...]] = ()

    @classmethod
    def from_yaml(cls: type[T], path: str | Path) -> T:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls.model_validate(data)

    def canonical_json(self) -> str:
        data = self.model_dump(mode="json")
        for key, value in self:
            if isinstance(value, Path):
                data[key] = value.as_posix()
        for key in self.unhashed_defaults:
            if data[key] == type(self).model_fields[key].default:
                del data[key]
        return json.dumps(data, sort_keys=True, separators=(",", ":"))

    def config_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    def run_dir(self) -> Path:
        return Path(self.output_dir) / f"{self.name}-{self.config_hash()[:12]}"


class DataConfig(StageConfig):
    sao_fma_tracks: Path
    song_describer_csv: Path
    clotho_captions_csv: Path
    prompts_per_domain: int = 48
    null_train_tracks: int = 2000
    null_val_tracks: int = 300
    sanity_tracks: int = 64
    null_train_sets: int = 1
    unhashed_defaults: ClassVar[tuple[str, ...]] = ("null_train_sets",)


class NullTrainConfig(StageConfig):
    null_tracks: Path = Path("data/null_tracks.csv")
    sanity_tracks: Path = Path("data/sanity_tracks.csv")
    max_seconds: float = 30.0
    inits: tuple[str, ...] = ("zero",)
    steps: int = 1500
    batch_size: int = 8
    lr: float = 5e-3
    warmup: int = 100
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    eval_every: int = 250
    eval_items: int = 64
    val_draws: int = 4
    sanity_draws: int = 2
    eval_batch: int = 8
    train_seed: int | None = None
    sigma_range: tuple[float, float] | None = None
    unhashed_defaults: ClassVar[tuple[str, ...]] = ("train_seed", "sigma_range")


class Variant(BaseModel):
    """Null and guidance schedule; steps are 1-based and the window [start, end] is inclusive."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    guidance: tuple[float, ...]
    base_null: str = "zero"
    window_null: str | None = None
    start: int = 1
    end: int | None = None
    parallel: bool = False
    # keep g along d and add the side part of the window null ("null") or a random one
    # of the same norm ("random")
    side: Literal["null", "random"] | None = None
    # multiplies the side part: dose (0.5, 2) and sign (-1) of the push (uwagi 7.12)
    side_scale: float = 1.0
    g_curve: str | None = None
    outside_g: float | None = None
    cads_noise: float = 0.0
    cads_tau: tuple[float, float] = (0.6, 0.9)
    cads_psi: float = 1.0

    @model_validator(mode="after")
    def _check(self):
        if self.parallel and (self.window_null is None or self.base_null != "zero"):
            raise ValueError("parallel needs window_null and the zero null outside it")
        if self.side and (self.window_null is None or self.base_null != "zero" or self.parallel):
            raise ValueError("side needs window_null, the zero null outside it and no parallel")
        if self.side_scale != 1.0 and self.side is None:
            raise ValueError("side_scale needs side")
        if self.g_curve and self.window_null:
            raise ValueError("g_curve changes g only; use it with one null")
        if not 0 <= self.cads_tau[0] < self.cads_tau[1] <= 1:
            raise ValueError("cads_tau must satisfy 0 <= tau1 < tau2 <= 1")
        return self

    @model_serializer(mode="wrap")
    def _drop_unset_side(self, handler):
        # added after ablation part 0: keeps the hash of configs/ablation_dev.yaml
        data = handler(self)
        if self.side is None:
            data.pop("side", None)
        if self.side_scale == 1.0:
            data.pop("side_scale", None)
        return data


class SweepConfig(StageConfig):
    prompts: Path = Path("data/eval_prompts.csv")
    prompts_per_domain: int = 24
    first_prompt: int = 0
    samples_per_prompt: int = 3
    seed_set: str = "A"
    guidance: tuple[float, ...] = (1, 2, 3, 4.5, 6, 7, 9, 12)
    nulls: dict[str, str] = {"zero": "zero"}
    steps: int = 50
    seconds: float = 10.0
    batch_size: int = 4
    domain: str | None = None
    variants: dict[str, Variant] = {}
    # csv with prompt_id, sample: generate only these clips (listening pairs)
    only: Path | None = None
    # added after pilot A: left out of the hash at its default so pilot A keeps its hash
    unhashed_defaults: ClassVar[tuple[str, ...]] = ("first_prompt", "domain", "variants", "only")


class Stage0Config(StageConfig):
    prompts: Path = Path("data/eval_prompts.csv")
    domain: str = "music"
    prompts_per_domain: int = 24
    first_prompt: int = 0
    samples_per_prompt: int = 2
    seed_set: str = "stage0"
    guidance: tuple[float, ...] = (7, 2, 3, 4.5)
    probe_nulls: dict[str, str] = {"t5_music": "t5:music"}
    steps: int = 50
    seconds: float = 10.0
    batch_size: int = 2
    null_tracks: Path = Path("data/null_tracks.csv")
    max_seconds: float = 30.0
    sigma_bins: int = 10
    sigma_range: tuple[float, float] = (0.3, 500.0)
    draws_per_bin: int = 2
    eval_batch: int = 8
    late_sigma: float = 13.0


class ScoreConfig(StageConfig):
    clap_models: dict[str, str] = {
        "music": "laion/larger_clap_music_and_speech@195c3a3e68faebb3e2088b9a79e79b43ddbda76b",
        "general": "laion/larger_clap_general@ada0c23a36c4e8582805bb38fec3905903f18b41",
    }
    primary_clap: dict[str, str] = {"music": "music", "sfx": "general"}
    aesthetics: str = "facebook/audiobox-aesthetics@9b1dd8e5df9af7216e836a98974fe3b82c56ded6"
    reference_tracks: int = 300
    reference_offset: float = 30.0
    seconds: float = 10.0
    batch_size: int = 16


class SelectConfig(StageConfig):
    """Proposal 4.3: dev screen of S_late candidates by conditions 2-4 of section 5.2."""

    candidates: tuple[str, ...]
    ref: str = "Z"
    guidance: tuple[float, ...] = (3.0, 4.5, 7.0)
    clap_models: tuple[str, ...] = ("music", "general")
    ccds_margin: float = 0.02
    pc_margin: float = 0.20
    prompt_clap_margin: float = 0.05
    prompt_net_max: float = 0.10
    n_boot: int = 2000
    level: float = 0.95


class CauseConfig(StageConfig):
    """Uwagi 7.12: does the PQ and CLAP change come only from the side part of the null?"""

    ref: str = "Z"
    full: str = "S_late25"
    parts: tuple[str, ...] = ("S_par25", "S_perp25")
    additivity_g: float = 7.0
    variants: tuple[str, ...] = ("S_perp25", "S_late25")
    guidance: tuple[float, ...] = (4.5, 7.0)
    mediators: tuple[tuple[str, ...], ...] = (
        ("PC",), ("PC", "clap"), ("PC", "CE", "clap"), ("PC", "CE", "clap", "peak")
    )
    # Z at this g stands for "the same CLAP by lowering g" (g* = 1.5-2.1, ablation_full_iso)
    low_g: float = 2.0
    # E1: side push scaled by alpha; Z is alpha = 0
    dose: dict[str, float] = {}
    dose_g: float = 7.0
    metrics: tuple[str, ...] = ("PQ", "PC", "CE", "clap", "clap_general")
    n_boot: int = 2000
    level: float = 0.95


class CriterionConfig(StageConfig):
    guidance: tuple[float, ...] = (6.0, 7.0, 9.0)
    ccds_margin: dict[str, float]
    n_boot: int = 2000
    level: float = 0.95
