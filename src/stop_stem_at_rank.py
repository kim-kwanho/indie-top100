"""지정 순위가 CSV에 들어오면 extract를 멈추고 관련 프로세스를 정리한다."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "features_stem_1_100.csv"
TARGET_RANK = 21


def has_rank(rank: int) -> bool:
    if not CSV.is_file():
        return False
    frame = pd.read_csv(CSV)
    return int(rank) in set(frame["rank"].astype(int))


def kill_matching(pattern: str) -> list[int]:
    script = (
        "$procs = Get-CimInstance Win32_Process -Filter \"Name = 'python.exe'\"; "
        "$killed = @(); "
        "foreach ($p in $procs) { "
        f"  if ($p.CommandLine -and $p.CommandLine -like '*{pattern}*') {{ "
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
    print(f"watch until rank {TARGET_RANK}", flush=True)
    while not has_rank(TARGET_RANK):
        print("waiting", flush=True)
        time.sleep(20)
    killed = kill_matching("extract_stem_proportions.py")
    print(f"rank {TARGET_RANK} saved; killed extract {killed}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
