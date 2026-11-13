"""지정 분 후, 진행 중이던 곡이 CSV에 쌓이면 extract를 멈춘다."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "features_stem_1_100.csv"
WAIT_SEC = 17 * 60


def count_rows() -> int:
    if not CSV.is_file():
        return 0
    return len(pd.read_csv(CSV))


def kill_extract() -> list[int]:
    script = (
        "$procs = Get-CimInstance Win32_Process -Filter \"Name = 'python.exe'\"; "
        "$killed = @(); "
        "foreach ($p in $procs) { "
        "  if ($p.CommandLine -and $p.CommandLine -like '*extract_stem_proportions.py*') { "
        "    taskkill /PID $p.ProcessId /T /F | Out-Null; "
        "    $killed += $p.ProcessId "
        "  } "
        "}; "
        "$killed -join ','"
    )
    result = subprocess.run(
        ["powershell", "-NoProfile", "-Command", script],
        capture_output=True,
        text=True,
        check=False,
    )
    text = result.stdout.strip()
    if not text:
        return []
    return [int(part) for part in text.split(",") if part.strip().isdigit()]


def main() -> int:
    start_count = count_rows()
    print(f"start {start_count}; wait {WAIT_SEC // 60} min", flush=True)
    time.sleep(WAIT_SEC)
    at_deadline = count_rows()
    print(f"deadline count {at_deadline}; wait for current song", flush=True)
    # 진행 중이던 곡이 저장될 때까지 최대 15분 더 기다린다.
    deadline = time.time() + 15 * 60
    while time.time() < deadline:
        now = count_rows()
        print(f"done {now}", flush=True)
        if now > at_deadline:
            break
        time.sleep(20)
    killed = kill_extract()
    print(f"stopped at {count_rows()} killed {killed}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
