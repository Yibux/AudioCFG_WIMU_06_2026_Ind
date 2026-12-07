import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def main(job: str, *params: str) -> None:
    commit = git("rev-parse", "HEAD")
    if git(
        "status", "--porcelain", "--untracked-files=no", "--", "src", "configs", "pyproject.toml"
    ):
        sys.exit("uncommitted changes in src/, configs/ or pyproject.toml: commit and push first")
    if not git("branch", "-r", "--contains", commit):
        sys.exit(f"commit {commit[:8]} is not on GitHub yet: push first")

    src = Path(__file__).parent / job
    with tempfile.TemporaryDirectory() as tmp:
        for f in src.iterdir():
            shutil.copy(f, tmp)
        run = Path(tmp) / "run.py"
        text = run.read_text(encoding="utf-8").replace("__COMMIT__", commit)
        for key, value in (p.split("=", 1) for p in params):
            text = text.replace(f"__{key}__", value)
        if re.search(r"__[A-Z]+__", text):
            sys.exit("unfilled __PLACEHOLDER__ in run.py: pass KEY=VALUE")
        run.write_text(text, encoding="utf-8")
        kaggle = shutil.which("kaggle") or Path(sys.executable).with_name("kaggle")
        res = subprocess.run(
            [str(kaggle), "kernels", "push", "-p", tmp], capture_output=True, text=True, check=True
        )
        print(res.stdout.strip())
        if "successfully pushed" not in res.stdout:
            sys.exit("kaggle did not accept the push")
    print(f"pushed {job} {' '.join(params)} at {commit[:8]}")


if __name__ == "__main__":
    main(*(sys.argv[1:] or ["smoke"]))
