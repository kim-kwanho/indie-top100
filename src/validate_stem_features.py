"""줄기 비중 CSV를 librosa 병합 전에 점검·정제한다.

입력:
  data/songs.csv
  data/features_stem_1_100.csv   (추출 원본, 덮지 않음)

출력:
  data/features_stem_1_100_clean.csv
  data/STEM_WRANGLING_QA.md

librosa 쪽 merge_and_validate_features.py 와 같은 기준이다.
결측·무한·범위 오류가 있으면 실패한다. IQR 극단값은 기록만 하고 값을 바꾸지 않는다.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SONGS = ROOT / "data" / "songs.csv"
STEM_RAW = ROOT / "data" / "features_stem_1_100.csv"
STEM_CLEAN = ROOT / "data" / "features_stem_1_100_clean.csv"
QA = ROOT / "data" / "STEM_WRANGLING_QA.md"
STEMS = ["vocals", "drums", "bass", "other"]
META = ["rank", "title", "artist", "melon_song_id"]
EXPECTED_COLS = META + STEMS


def main() -> int:
    if sys.stdout.encoding != "utf-8":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    for path in (SONGS, STEM_RAW):
        if not path.is_file():
            print(f"필수 파일 누락: {path}", file=sys.stderr)
            return 1

    songs = pd.read_csv(SONGS)
    stem = pd.read_csv(STEM_RAW)
    songs["rank"] = songs["rank"].astype(int)
    songs["melon_song_id"] = songs["melon_song_id"].astype(int)
    stem["rank"] = stem["rank"].astype(int)
    stem["melon_song_id"] = stem["melon_song_id"].astype(int)

    ok = True
    print("=" * 60)
    print("1. 스키마·행 수")
    print("=" * 60)
    if list(stem.columns) != EXPECTED_COLS:
        print(f"[오류] 컬럼 불일치: {list(stem.columns)}")
        ok = False
    else:
        print(f"- 컬럼 {len(EXPECTED_COLS)}개 일치")
    if len(stem) != 100:
        print(f"[오류] 행 수 {len(stem)} (기대 100)")
        ok = False
    else:
        print("- 100행")

    missing_ranks = set(range(1, 101)) - set(stem["rank"])
    dup_ranks = stem.loc[stem["rank"].duplicated(), "rank"].tolist()
    dup_ids = stem.loc[stem["melon_song_id"].duplicated(), "melon_song_id"].tolist()
    print(f"- 순위 누락 {len(missing_ranks)}  순위 중복 {len(dup_ranks)}  ID 중복 {len(dup_ids)}")
    if missing_ranks or dup_ranks or dup_ids:
        ok = False

    print("\n" + "=" * 60)
    print("2. songs.csv 대조")
    print("=" * 60)
    chart = songs[META].rename(
        columns={"rank": "rank_c", "title": "title_c", "artist": "artist_c"}
    )
    matched = stem.merge(chart, on="melon_song_id", how="left")
    rank_bad = int((matched["rank"] != matched["rank_c"]).sum())
    title_bad = int((matched["title"] != matched["title_c"]).sum())
    artist_bad = int((matched["artist"] != matched["artist_c"]).sum())
    print(f"- rank/title/artist 불일치: {rank_bad}/{title_bad}/{artist_bad}")
    if rank_bad or title_bad or artist_bad:
        ok = False

    print("\n" + "=" * 60)
    print("3. 인코딩")
    print("=" * 60)
    broken = 0
    for col in ("title", "artist"):
        n = int(stem[col].astype(str).str.contains("\ufffd").sum())
        broken += n
        print(f"- {col} 손상: {n}")
    if broken:
        ok = False

    print("\n" + "=" * 60)
    print("4. 결측·무한·비중 범위")
    print("=" * 60)
    nulls = int(stem[STEMS].isna().sum().sum())
    infs = int(np.isinf(stem[STEMS].to_numpy()).sum())
    negative = bool((stem[STEMS] < 0).any().any())
    over_one = bool((stem[STEMS] > 1).any().any())
    totals = stem[STEMS].sum(axis=1)
    bad_sum = int(((totals < 0.99) | (totals > 1.01)).sum())
    print(
        f"- 결측 {nulls}  무한 {infs}  음수 {negative}  "
        f">1 {over_one}  합 이탈 {bad_sum}"
    )
    print(f"- 비중 합 범위: {totals.min():.6f} ~ {totals.max():.6f}")
    if nulls or infs or negative or over_one or bad_sum:
        ok = False

    # 부동소수 합을 정확히 1로 맞춘 정제본 (원본 CSV는 유지)
    clean = stem[EXPECTED_COLS].sort_values("rank").reset_index(drop=True).copy()
    share = clean[STEMS].to_numpy(dtype=float)
    row_sum = share.sum(axis=1, keepdims=True)
    clean[STEMS] = share / row_sum
    clean_totals = clean[STEMS].sum(axis=1)

    print("\n" + "=" * 60)
    print("5. IQR 극단값 (검토만, 삭제·대체 없음)")
    print("=" * 60)
    outliers = []
    for col in STEMS:
        q1 = float(clean[col].quantile(0.25))
        q3 = float(clean[col].quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        mask = (clean[col] < lower) | (clean[col] > upper)
        for _, row in clean.loc[mask].iterrows():
            outliers.append(
                {
                    "rank": int(row["rank"]),
                    "melon_song_id": int(row["melon_song_id"]),
                    "artist": row["artist"],
                    "title": row["title"],
                    "column": col,
                    "value": float(row[col]),
                    "lower": lower,
                    "upper": upper,
                }
            )
    print(f"- 검토 후보 {len(outliers)}건")

    if not ok:
        print("\n검증 실패. 정제본을 쓰지 않는다.", file=sys.stderr)
        return 1

    STEM_CLEAN.parent.mkdir(exist_ok=True)
    clean.to_csv(STEM_CLEAN, index=False)
    print(f"\n저장: {STEM_CLEAN}")

    lines = [
        "# 1–100위 줄기 비중 Wrangling QA",
        "숭실대 AI데이터분석및실습 Final Tutorial — 김관호, 주재찬",
        "",
        "librosa 병합 **전** 단계. 추출 원본은 보존하고 정제본만 만든다.",
        "",
        "## 1. 개요",
        "| 항목 | 결과 | 판정 |",
        "| :--- | :--- | :--- |",
        f"| 총 행 수 | {len(clean)}행 | 정상 |",
        f"| 컬럼 | {len(EXPECTED_COLS)}개 (`{'`, `'.join(EXPECTED_COLS)}`) | 정상 |",
        f"| 순위 1–100 | 누락 {len(missing_ranks)} · 중복 {len(dup_ranks)} | 정상 |",
        f"| melon_song_id 중복 | {len(dup_ids)} | 정상 |",
        f"| songs.csv 대조 | rank/title/artist 불일치 {rank_bad + title_bad + artist_bad} | 일치 |",
        f"| 인코딩 손상 | {broken} | 정상 |",
        f"| 결측·무한·음수·합 이탈 | 결측 {nulls}, 무한 {infs}, 합 이탈 {bad_sum} | 무결 |",
        f"| 정제 후 비중 합 | {clean_totals.min():.6f} ~ {clean_totals.max():.6f} | 합=1 |",
        f"| IQR 극단값 | {len(outliers)}건 (값 보존) | 검토 |",
        "",
        "## 2. 정제 방침",
        "- 추출 원본 `features_stem_1_100.csv`는 덮지 않는다.",
        "- 차트와 일치하도록 순위 정렬한 뒤, 네 줄기 비중을 행마다 합으로 나눠 합=1로 맞춘다.",
        "- 결측·범위 오류는 자동 보정하지 않고 실패로 둔다.",
        "- IQR 극단값은 삭제·윈저화하지 않고 목록만 남긴다.",
        "- 합=1 구성비라 네 열을 모두 거리 계산에 넣으면 중복이 생긴다. 분석 단계에서 선택한다.",
        "",
        "## 3. IQR 검토 후보 (1.5×IQR)",
        "",
        "| 순위 | 곡 ID | 가수 | 곡명 | 컬럼 | 실제값 | 정상범위 [하한, 상한] |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in outliers:
        lines.append(
            f"| {r['rank']} | {r['melon_song_id']} | {r['artist']} | {r['title']} "
            f"| `{r['column']}` | {r['value']:.4f} | [{r['lower']:.4f}, {r['upper']:.4f}] |"
        )
    if not outliers:
        lines.append("| — | — | — | — | — | — | — |")

    lines.extend(
        [
            "",
            "## 4. 산출물",
            "- 원본: `data/features_stem_1_100.csv`",
            "- 정제본: `data/features_stem_1_100_clean.csv`",
            "- 재실행: `python src/validate_stem_features.py`",
            "- 다음 단계: `python src/merge_stem_and_librosa.py` (정제본 + librosa)",
            "",
            "## 결과: 통과",
            "",
        ]
    )
    QA.write_text("\n".join(lines), encoding="utf-8")
    print(f"저장: {QA}")
    print("줄기 정제 완료.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
