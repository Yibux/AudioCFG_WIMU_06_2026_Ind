import subprocess
import sys
from pathlib import Path

COMMIT = "__COMMIT__"
CONFIG = "configs/stage0_replicas.yaml"
GUIDANCE = ["2", "3", "4.5", "7"]
LOSSES = True
REPO = "https://github.com/Yibux/AudioCFG_WIMU_06_2026_Ind"
WORK = Path("/kaggle/working")
SRC = WORK / "AudioCFG"
OUT = WORK / "stage0_replicas"


def sh(*cmd, cwd=SRC):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True, cwd=cwd)


sh("git", "clone", "-q", REPO, SRC, cwd=WORK)
sh("git", "checkout", "-q", COMMIT)
sh(sys.executable, "-m", "pip", "install", "-q", "-e", f"{SRC}[models]")

inputs = Path("/kaggle/input")
mounts = [p for d in ("*", "*/*", "*/*/*") for p in inputs.glob(d) if p.is_dir()]
fma = next(p for p in mounts if "fma-large" in p.name)
sao = next(inputs.rglob("model_index.json")).parent
verify = "from audiocfg.models.weights import verify_dir; verify_dir(r'{}', '{}')"
sh(sys.executable, "-c", verify.format(sao, "configs/sao_sha256.json"))

if GUIDANCE:
    guidance = [arg for g in GUIDANCE for arg in ("--guidance", g)]
    sh("audiocfg", "stage0", "--config", CONFIG, "--model", sao, "--out", OUT, *guidance)
if LOSSES:
    sh("audiocfg", "stage0-losses", fma, "--config", CONFIG, "--model", sao, "--out", OUT)
sh("rm", "-rf", SRC, cwd=WORK)
