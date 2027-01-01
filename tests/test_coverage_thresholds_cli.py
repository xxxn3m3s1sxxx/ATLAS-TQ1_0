import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "check_coverage_thresholds.py"


def _run(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=str(cwd or REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_valid_and_below_threshold_reports(tmp_path: Path):
    ok = tmp_path / "ok.json"
    ok.write_text(json.dumps({"line_percent": 60.0, "function_percent": 80.0, "branch_percent": 10.0}), encoding="utf-8")
    r = _run(str(ok))
    assert r.returncode == 0, r.stderr + r.stdout
    assert "PASS" in r.stdout

    boundary = tmp_path / "boundary.json"
    boundary.write_text(json.dumps({"line_percent": 50.0, "function_percent": 71.0, "branch_percent": 0.0}), encoding="utf-8")
    r = _run(str(boundary))
    assert r.returncode == 0, r.stderr + r.stdout

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"line_percent": 49.9, "function_percent": 80.0, "branch_percent": 0.0}), encoding="utf-8")
    r = _run(str(bad))
    assert r.returncode == 1, r.stderr + r.stdout
    assert "FAIL" in r.stdout


def test_malformed_or_missing_report_fails_cleanly(tmp_path: Path):
    broken = tmp_path / "broken.json"
    broken.write_text("{\"line_percent\":", encoding="utf-8")
    r = _run(str(broken))
    assert r.returncode != 0
    assert "Traceback" not in r.stderr
    assert "Traceback" not in r.stdout

    missing_key = tmp_path / "missing_key.json"
    missing_key.write_text(json.dumps({"line_percent": 60.0, "function_percent": 80.0}), encoding="utf-8")
    r = _run(str(missing_key))
    assert r.returncode != 0
    assert "Traceback" not in r.stderr
    assert "Traceback" not in r.stdout

    wrong_type = tmp_path / "wrong_type.json"
    wrong_type.write_text(json.dumps({"line_percent": "60", "function_percent": 80.0, "branch_percent": 0.0}), encoding="utf-8")
    r = _run(str(wrong_type))
    assert r.returncode != 0
    assert "Traceback" not in r.stderr
    assert "Traceback" not in r.stdout

    missing = tmp_path / "nope.json"
    r = _run(str(missing))
    assert r.returncode != 0
    assert "Traceback" not in r.stderr
    assert "Traceback" not in r.stdout
