import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "parse_profile.py"


def _run(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=str(cwd or REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_csv_flag_before_file_path_is_accepted(tmp_path: Path):
    log = tmp_path / "profiling_stderr.txt"
    log.write_text(
        "[Profile] KV_Shift: 12345 ticks\n[Profile] Tokenizer: 678 ticks\n",
        encoding="utf-8",
    )

    r = _run("--csv", str(log))

    assert r.returncode == 0, r.stderr + r.stdout
    assert "File not found" not in r.stderr
