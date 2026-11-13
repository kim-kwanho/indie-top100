"""features_stem_1_100.csv 가 50곡이 되면 extract_stem_proportions.py 를 멈춘다."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "features_stem_1_100.csv"
TARGET = 50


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
        "    taskkill /PID $p.ProcessId /F | Out-Null; "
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
    print(f"watch until {TARGET}", flush=True)
    while True:
        done = count_rows()
        print(f"done {done}", flush=True)
        if done >= TARGET:
            break
        time.sleep(30)
    killed = kill_extract()
    print(f"stopped at {count_rows()} killed {killed}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
