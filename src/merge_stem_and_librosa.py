"""정제된 줄기 비중과 librosa 특징을 한 표로 병합한다.

입력:
  data/features_stem_1_100_clean.csv   (validate_stem_features.py 산출)
  data/features_librosa_1_100.csv

출력:
  data/features_merged_1_100.csv
  data/STEM_MERGE_QA.md

줄기 단독 정제는 src/validate_stem_features.py 에서 먼저 한다.
원본 CSV는 덮지 않는다.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STEM = ROOT / "data" / "features_stem_1_100_clean.csv"
LIBROSA = ROOT / "data" / "features_librosa_1_100.csv"
OUT = ROOT / "data" / "features_merged_1_100.csv"
QA = ROOT / "data" / "STEM_MERGE_QA.md"
STEMS = ["vocals", "drums", "bass", "other"]
KEYS = ["rank", "melon_song_id"]


def main() -> int:
    if sys.stdout.encoding != "utf-8":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    if not STEM.is_file():
        print(
            f"정제본이 없다: {STEM}\n먼저 python src/validate_stem_features.py 를 실행한다.",
            file=sys.stderr,
        )
        return 1

    stem = pd.read_csv(STEM)
    librosa = pd.read_csv(LIBROSA)
    stem["rank"] = stem["rank"].astype(int)
    stem["melon_song_id"] = stem["melon_song_id"].astype(int)
    librosa["rank"] = librosa["rank"].astype(int)
    librosa["melon_song_id"] = librosa["melon_song_id"].astype(int)

    lines = ["# 줄기 정제본 + librosa 병합 점검", ""]
    ok = True

    print("1. 행 수와 키")
    for name, frame in [("stem_clean", stem), ("librosa", librosa)]:
        print(f"- {name}: {frame.shape}")
    if len(stem) != 100 or len(librosa) != 100:
        ok = False
        lines.append("- 행 수: 실패 (100행이 아님)")
    else:
        lines.append("- 행 수: 통과 (stem_clean·librosa 각 100행)")

    for name, frame in [("stem_clean", stem), ("librosa", librosa)]:
        if frame["rank"].duplicated().any() or frame["melon_song_id"].duplicated().any():
            ok = False
            lines.append(f"- {name} 키 중복: 실패")
        missing = set(range(1, 101)) - set(frame["rank"])
        if missing:
            ok = False
            lines.append(f"- {name} 순위 누락: {sorted(missing)}")

    print("2. 줄기 비중 재확인")
    totals = stem[STEMS].sum(axis=1)
    nulls = int(stem[STEMS].isna().sum().sum())
    bad_sum = int(((totals < 0.999) | (totals > 1.001)).sum())
    print(f"- 결측 {nulls}  합 이탈 {bad_sum}  합 범위 {totals.min():.6f}~{totals.max():.6f}")
    if nulls or bad_sum:
        ok = False
        lines.append("- 줄기 비중: 실패")
    else:
        lines.append("- 줄기 비중: 통과 (정제본 합≈1)")

    print("3. 가로 병합")
    stem_keep = stem[KEYS + ["title", "artist"] + STEMS]
    lib_drop = [c for c in ["title", "artist"] if c in librosa.columns]
    lib_part = librosa.drop(columns=lib_drop)
    merged = pd.merge(stem_keep, lib_part, on=KEYS, how="inner", validate="one_to_one")
    merged = merged.sort_values("rank").reset_index(drop=True)
    print(f"- 병합 결과: {merged.shape}")
    if len(merged) != 100:
        ok = False
        lines.append(f"- 병합: 실패 ({len(merged)}행)")
    else:
        lines.append("- 병합: 통과 (100행, rank·melon_song_id 기준 inner)")

    id_front = ["rank", "title", "artist", "melon_song_id"]
    if "audio_file" in merged.columns:
        id_front.append("audio_file")
    other = [c for c in merged.columns if c not in id_front]
    merged = merged[id_front + other]
    OUT.parent.mkdir(exist_ok=True)
    merged.to_csv(OUT, index=False)
    print(f"저장: {OUT}")

    lines.extend(
        [
            "",
            "## 산출물",
            f"- `{OUT.relative_to(ROOT).as_posix()}` ({len(merged)}행 × {merged.shape[1]}열)",
            "",
            "## 입력",
            "- 줄기 정제본: `data/features_stem_1_100_clean.csv`",
            "- librosa: `data/features_librosa_1_100.csv`",
            "",
            f"## 결과: {'통과' if ok else '실패'}",
            "",
        ]
    )
    QA.write_text("\n".join(lines), encoding="utf-8")
    print(f"저장: {QA}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
