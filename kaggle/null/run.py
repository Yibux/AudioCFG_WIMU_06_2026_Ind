import os
import subprocess
import sys
import time
from pathlib import Path

COMMIT = "__COMMIT__"
# (config, train seeds); runs are spread over both GPUs, two at a time
RUNS = [
    ("configs/null_music_B.yaml", [2026, 2027, 2028]),
    ("configs/null_music_C.yaml", [2026, 2027, 2028]),
]
SMOKE = False
REPO = "https://github.com/Yibux/AudioCFG_WIMU_06_2026_Ind"
WORK = Path("/kaggle/working")
SRC = WORK / "AudioCFG"
LATENTS = WORK / "latents"


def sh(*cmd, cwd=SRC):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True, cwd=cwd)


sh("git", "clone", "-q", REPO, SRC, cwd=WORK)
sh("git", "checkout", "-q", COMMIT)
sh(sys.executable, "-m", "pip", "install", "-q", "-e", f"{SRC}[models]")
sh("nvidia-smi", "-L")

import yaml  # noqa: E402

inputs = Path("/kaggle/input")
mounts = [p for d in ("*", "*/*", "*/*/*") for p in inputs.glob(d) if p.is_dir()]


def mount(name):
    return next(p for p in mounts if name in p.name)


fma = mount("fma-large")
song_describer = next(mount("song-describer").rglob("audio"))
sao = next(mount("stable-audio-open").rglob("model_index.json")).parent
verify = "from audiocfg.models.weights import verify_dir; verify_dir(r'{}', '{}')"
sh(sys.executable, "-c", verify.format(sao, "configs/sao_sha256.json"))


def smoke_config(path):
    import pandas as pd

    cfg = yaml.safe_load((SRC / path).read_text())
    tracks = pd.read_csv(SRC / cfg["null_tracks"])
    small = pd.concat([tracks[tracks.split == s].head(n) for s, n in (("train", 32), ("val", 16))])
    stem = Path(cfg["null_tracks"]).stem
    small.to_csv(WORK / f"{stem}_smoke.csv", index=False)
    cfg |= dict(
        name=cfg["name"] + "_smoke",
        null_tracks=str(WORK / f"{stem}_smoke.csv"),
        steps=10,
        warmup=2,
        eval_every=5,
        eval_items=8,
        val_draws=1,
    )
    out = WORK / f"{Path(path).stem}_smoke.yaml"
    out.write_text(yaml.safe_dump(cfg))
    return str(out)


runs = [(smoke_config(c) if SMOKE else c, seeds) for c, seeds in RUNS]


def latents_dir(config):
    cfg = yaml.safe_load((SRC / config).read_text())
    return LATENTS / Path(cfg["null_tracks"]).stem


base = ["audiocfg", "train-null", fma, song_describer, "--model", sao]
for config in dict.fromkeys(c for c, _ in runs):
    sh(
        *base,
        "--config",
        config,
        "--latents",
        latents_dir(config),
        "--encode-only",
        "--out",
        WORK / "encode",
    )

queue = [(c, s) for c, seeds in runs for s in seeds]
gpus = {0: None, 1: None}
failed = []
while queue or any(gpus.values()):
    for gpu, job in gpus.items():
        if job is not None and job[0].poll() is not None:
            proc, name, log = job
            log.close()
            print(f"[gpu{gpu}] {name} exit {proc.returncode}", flush=True)
            print("".join(open(log.name).readlines()[-5:]), flush=True)
            if proc.returncode:
                failed.append(name)
            gpus[gpu] = None
        if gpus[gpu] is None and queue:
            config, seed = queue.pop(0)
            name = f"{yaml.safe_load((SRC / config).read_text())['name']}_s{seed}"
            out = WORK / name
            out.mkdir(parents=True, exist_ok=True)
            log = open(out / "train.log", "w")
            cmd = [
                *base,
                "--config",
                config,
                "--train-seed",
                seed,
                "--latents",
                latents_dir(config),
                "--out",
                out,
            ]
            print(f"[gpu{gpu}] start {name}", flush=True)
            env = os.environ | {"CUDA_VISIBLE_DEVICES": str(gpu)}
            proc = subprocess.Popen(
                list(map(str, cmd)), cwd=SRC, env=env, stdout=log, stderr=subprocess.STDOUT
            )
            gpus[gpu] = (proc, name, log)
    time.sleep(30)

sh("rm", "-rf", SRC, LATENTS, WORK / "encode", cwd=WORK)
if failed:
    sys.exit(f"failed: {failed}")
