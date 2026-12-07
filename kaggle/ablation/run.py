import os
import subprocess
import sys
from pathlib import Path

COMMIT = "__COMMIT__"
PART = int("__PART__")
PARTS = int("__PARTS__")
NAME = "__CONFIG__"
CONFIG = f"configs/{NAME}.yaml"
REPO = "https://github.com/Yibux/AudioCFG_WIMU_06_2026_Ind"
WORK = Path("/kaggle/working")
SRC = WORK / "AudioCFG"
OUT = WORK / NAME


def sh(*cmd, cwd=SRC):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True, cwd=cwd)


sh("git", "clone", "-q", REPO, SRC, cwd=WORK)
sh("git", "checkout", "-q", COMMIT)
sh(sys.executable, "-m", "pip", "install", "-q", "-e", f"{SRC}[models]")

sao = next(Path("/kaggle/input").rglob("model_index.json")).parent
verify = "from audiocfg.models.weights import verify_dir; verify_dir(r'{}', '{}')"
sh(sys.executable, "-c", verify.format(sao, "configs/sao_sha256.json"))

gpus = subprocess.check_output(["nvidia-smi", "-L"], text=True).count("GPU ")
shards = gpus * PARTS
cmd = ["audiocfg", "sweep", "--config", CONFIG, "--model", str(sao), "--out", str(OUT)]
procs = [
    subprocess.Popen(
        [*cmd, "--shard", str(PART * gpus + i), "--shards", str(shards)],
        cwd=SRC,
        env=os.environ | {"CUDA_VISIBLE_DEVICES": str(i)},
    )
    for i in range(gpus)
]
codes = [p.wait() for p in procs]
print(f"part {PART}/{PARTS}, shards of {shards}, exit codes: {codes}", flush=True)
sh("rm", "-rf", SRC, cwd=WORK)
if any(codes):
    sys.exit(1)
