"""기준 문장을 이미 뽑아 둔 수치로 51–100위에 일괄 적용한다.

문장: 앞에 있는 소리가 목소리나 반주이고, 목소리 높이는 중간이며,
짧은 구절이 반복되고, 크기는 일정하고, 빠르기는 빠르지 않으며, 색깔은 따뜻해야 한다.

여섯 조건이 모두 맞을 때만 유사다. 절단값은 1–50위에서 고정하고 51–100위에 그대로 쓴다.
음높이 측정값은 없다. 높음·중간·낮음은 스펙트럼 중심의 세 구간으로 대신한다.
따뜻함은 영교차율이 1–50위 중앙값 이하인 경우로 대신한다. 템포는 2배·절반으로 틀릴 수 있다.
"""

from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "features_merged_1_100.csv"
HUMAN = ROOT / "docs" / "listening_sheet.csv"
OUTPUT = ROOT / "data" / "computer_similarity_51_100.csv"

FRONT = {"vocals": 1, "drums": 2, "bass": 3, "other": 4}


def reference_cuts(reference):
    low, high = reference["spectral_centroid_mean"].quantile([1 / 3, 2 / 3])
    return {
        "centroid_low": float(low),
        "centroid_high": float(high),
        "repeat_min": float(reference["highlight_repeat"].median()),
        "rms_std_max": float(reference["rms_std"].median()),
        "tempo_slow_max": float(reference["tempo_bpm"].median()),
        "tempo_max": float(reference["tempo_bpm"].quantile(0.9)),
        "zcr_max": float(reference["zcr_mean"].median()),
    }


def measure(frame, cuts):
    stems = frame[["vocals", "drums", "bass", "other"]]
    front = stems.idxmax(axis=1).map(FRONT)
    centroid = frame["spectral_centroid_mean"]
    height = pd.Series(2, index=frame.index)
    height = height.mask(centroid.lt(cuts["centroid_low"]), 3)
    height = height.mask(centroid.gt(cuts["centroid_high"]), 1)
    shape = frame["highlight_repeat"].ge(cuts["repeat_min"]).map({True: 1, False: 2})
    size = frame["rms_std"].le(cuts["rms_std_max"]).map({True: 1, False: 2})
    tempo = frame["tempo_bpm"]
    speed = pd.Series(2, index=frame.index)
    speed = speed.mask(tempo.le(cuts["tempo_slow_max"]), 1)
    speed = speed.mask(tempo.gt(cuts["tempo_max"]), 3)
    color = frame["zcr_mean"].le(cuts["zcr_max"]).map({True: 1, False: 3})
    coded = pd.DataFrame({
        "앞": front.astype(int),
        "높이": height.astype(int),
        "모양": shape.astype(int),
        "크기": size.astype(int),
        "빠르기": speed.astype(int),
        "색깔": color.astype(int),
    })
    similar = (
        coded["앞"].isin([1, 4])
        & coded["높이"].eq(2)
        & coded["모양"].eq(1)
        & coded["크기"].eq(1)
        & coded["빠르기"].isin([1, 2])
        & coded["색깔"].eq(1)
    )
    coded["컴퓨터 유사 여부"] = similar.map({True: "유사", False: "다름"})
    return coded


def kappa_against_human(computer, human):
    merged = computer.merge(
        human[["순위", "유사 여부"]],
        on="순위",
        how="left",
    )
    labels = merged["유사 여부"].astype("string").fillna("").str.strip()
    ready = labels.isin(["유사", "다름"])
    if int(ready.sum()) != len(merged):
        missing = merged.loc[~ready, "순위"].astype(int).tolist()
        return None, missing
    score = cohen_kappa_score(labels, merged["컴퓨터 유사 여부"])
    return float(score), []


def main():
    features = pd.read_csv(FEATURES)
    reference = features.loc[features["rank"].between(1, 50)].copy()
    target = features.loc[features["rank"].between(51, 100)].copy()
    coded = measure(target, reference_cuts(reference))
    result = pd.concat(
        [target[["rank", "title", "artist"]].reset_index(drop=True), coded.reset_index(drop=True)],
        axis=1,
    )
    result = result.rename(columns={"rank": "순위", "title": "제목", "artist": "가수"})
    result.to_csv(OUTPUT, index=False, encoding="utf-8-sig")
    counts = result["컴퓨터 유사 여부"].value_counts()
    print(f"저장: {OUTPUT}")
    print(f"유사 {int(counts.get('유사', 0))}곡, 다름 {int(counts.get('다름', 0))}곡")
    if not HUMAN.exists():
        print("사람 시트가 없어 카파는 계산하지 않았다.")
        return
    human = pd.read_csv(HUMAN, encoding="utf-8-sig")
    score, missing = kappa_against_human(result, human)
    if missing:
        print(f"사람 표시가 비어 카파를 보류한다. 빈 순위 {len(missing)}개, 예: {missing[:8]}")
        return
    print(f"Cohen's kappa {score:.4f}")


if __name__ == "__main__":
    main()
