#!/usr/bin/env python3
"""Check coverage meets minimum thresholds. Exit 1 if below."""
import json
import sys

MIN_LINES = 50.0
MIN_FUNCS = 71.0


def _load_report(path: str) -> dict:
    try:
        with open(path) as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"ERROR: coverage report not found: {path}", file=sys.stderr)
        sys.exit(2)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: could not read coverage report {path}: {exc}", file=sys.stderr)
        sys.exit(2)
    if not isinstance(data, dict):
        print(f"ERROR: coverage report must be a JSON object: {path}", file=sys.stderr)
        sys.exit(2)
    return data


def _metric(data: dict, key: str) -> float:
    if key not in data:
        print(f"ERROR: missing coverage key: {key}", file=sys.stderr)
        sys.exit(2)
    value = data[key]
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        print(f"ERROR: coverage key {key} must be a number, got {type(value).__name__}", file=sys.stderr)
        sys.exit(2)
    return float(value)


report = sys.argv[1] if len(sys.argv) > 1 else "coverage_summary.json"
d = _load_report(report)
lines = _metric(d, "line_percent")
funcs = _metric(d, "function_percent")
branches = _metric(d, "branch_percent")

print(f"Lines: {lines:.1f}%  Functions: {funcs:.1f}%  Branches: {branches:.1f}%")
ok = lines >= MIN_LINES and funcs >= MIN_FUNCS
if not ok:
    print(f"FAIL: below thresholds (lines >= {MIN_LINES}%, functions >= {MIN_FUNCS}%)")
    sys.exit(1)
print("PASS")
