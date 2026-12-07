import shutil
import subprocess
import sys
from pathlib import Path

COMMIT = "__COMMIT__"
PART = int("__PART__")
NAME = "__CONFIG__"
SWEEP = f"configs/{NAME}.yaml"
CONFIG = "configs/score_ablation_dev.yaml"
REPO = "https://github.com/Yibux/AudioCFG_WIMU_06_2026_Ind"
WORK = Path("/kaggle/working")
SRC = WORK / "AudioCFG"
SWEEP_DIR = WORK / NAME


def sh(*cmd, cwd=SRC):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True, cwd=cwd)


sh("git", "clone", "-q", REPO, SRC, cwd=WORK)
sh("git", "checkout", "-q", COMMIT)
sh(sys.executable, "-m", "pip", "install", "-q", "-e", f"{SRC}[models,metrics]")

inputs = Path("/kaggle/input")
generated = next(p for p in inputs.rglob("clips_shard*.jsonl")).parent
SWEEP_DIR.mkdir()
for log in generated.glob("clips_shard*.jsonl"):
    shutil.copy(log, SWEEP_DIR)
(SWEEP_DIR / "audio").symlink_to(generated / "audio")
sh("audiocfg", "collect-sweep", "--config", SWEEP, "--out", SWEEP_DIR)

reference = next(p for p in inputs.rglob("audio") if "song" in str(p).lower() and p.is_dir())
out = WORK / f"score_{NAME}_p{PART}"
sh("audiocfg", "score", SWEEP_DIR, "--reference", reference, "--config", CONFIG, "--out", out)
shutil.copy(SWEEP_DIR / "clips.parquet", out)
shutil.copy(SWEEP_DIR / "manifest.json", out / "sweep_manifest.json")
(SWEEP_DIR / "audio").unlink()
sh("rm", "-rf", SRC, cwd=WORK)
