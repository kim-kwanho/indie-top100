"""1–50위 가중 중심까지의 거리로 51–100위를 본다.

카파 확인이 끝난 뒤에 추가한 거리 분석이다. 거리로 보겠다는 질문은 plan.md에
이미 있던 본 가설이고, 아래 두 상수는 51–100위를 보기 전에 하나로 고정했다.
포함 곡 수를 본 뒤 가중식이나 임계값을 바꾸지 않는다.
사람 표시는 거리를 학습하는 정답이 아니다.

가중식: 51 - 순위. 1위는 50, 50위는 1. 상위권일수록 크다. 식은 이 하나다.
임계값: 1–50위 각 곡에서 가중 중심까지의 거리 중 90백분위수.
51–100위 거리는 이 값을 만들 때 쓰지 않는다.

특징은 기준 문장의 여섯 칸에 대응하는 수치다. 줄기 네 비중의 합이 1이라 other는 넣지 않는다.
표준화 평균과 표준편차는 1–50위에서만 구한다.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from computer_similarity import FEATURES, ROOT, measure, reference_cuts

# 51–100위를 보기 전에 고정. 실행 후 수정하지 않는다.
WEIGHT_OF_RANK_ONE = 51
DISTANCE_QUANTILE = 0.9
LISTENED_RANKS = range(51, 61)

COLUMNS = [
    "vocals",
    "drums",
    "bass",
    "spectral_centroid_mean",
    "highlight_repeat",
    "rms_std",
    "tempo_bpm",
    "zcr_mean",
]
CONDITION = {
    "앞": lambda coded: coded["앞"].isin([1, 4]),
    "높이": lambda coded: coded["높이"].eq(2),
    "모양": lambda coded: coded["모양"].eq(1),
    "크기": lambda coded: coded["크기"].eq(1),
    "빠르기": lambda coded: coded["빠르기"].isin([1, 2]),
    "색깔": lambda coded: coded["색깔"].eq(1),
}
HUMAN = ROOT / "data" / "human_similarity_51_100.csv"
OUTPUT = ROOT / "data" / "rank_weighted_distance_51_100.csv"


def rank_weight(rank):
    return WEIGHT_OF_RANK_ONE - rank


def weighted_center(scaled, weight):
    share = weight / weight.sum()
    return scaled.mul(share, axis=0).sum(axis=0)


def euclidean(scaled, center):
    gap = scaled - center
    return np.sqrt((gap ** 2).sum(axis=1))


def fit_reference(reference):
    if set(reference["rank"]) != set(range(1, 51)):
        raise ValueError("기준 분포는 1–50위다.")
    mean = reference[COLUMNS].mean()
    spread = reference[COLUMNS].std(ddof=0).replace(0, 1.0)
    scaled = (reference[COLUMNS] - mean) / spread
    weight = reference["rank"].map(rank_weight).astype(float)
    center = weighted_center(scaled, weight)
    distance = euclidean(scaled, center)
    threshold = float(distance.quantile(DISTANCE_QUANTILE))
    return mean, spread, center, threshold


def inclusion_count(values, upper_index, lower_index):
    """상위 묶음으로 중심과 임계값을 만들고, 하위 묶음 중 그 안에 든 곡 수를 센다."""
    upper = values[upper_index]
    lower = values[lower_index]
    mean = upper.mean(axis=0)
    spread = upper.std(axis=0)
    spread = np.where(spread == 0, 1.0, spread)
    scaled_upper = (upper - mean) / spread
    weight = np.arange(WEIGHT_OF_RANK_ONE - 1, WEIGHT_OF_RANK_ONE - 51, -1, dtype=float)
    center = (weight / weight.sum()) @ scaled_upper
    upper_distance = np.sqrt(((scaled_upper - center) ** 2).sum(axis=1))
    threshold = float(np.quantile(upper_distance, DISTANCE_QUANTILE))
    scaled_lower = (lower - mean) / spread
    lower_distance = np.sqrt(((scaled_lower - center) ** 2).sum(axis=1))
    return int((lower_distance <= threshold).sum())


def permutation_inclusion(features, draws, seed):
    """순위 라벨만 섞는다. 가중식과 90백분위수는 그대로다."""
    ordered = features.sort_values("rank")
    if list(ordered["rank"]) != list(range(1, 101)):
        raise ValueError("순열에는 1–100위가 모두 있어야 한다.")
    values = ordered[COLUMNS].to_numpy(dtype=float)
    observed = inclusion_count(values, np.arange(50), np.arange(50, 100))
    rng = np.random.default_rng(seed)
    null = np.empty(draws, dtype=int)
    for i in range(draws):
        order = rng.permutation(100)
        null[i] = inclusion_count(values, order[:50], order[50:])
    greater = int((null >= observed).sum())
    lesser = int((null <= observed).sum())
    return {
        "observed": observed,
        "null_mean": float(null.mean()),
        "null_low": float(np.quantile(null, 0.025)),
        "null_high": float(np.quantile(null, 0.975)),
        "p_greater": (greater + 1) / (draws + 1),
        "p_lesser": (lesser + 1) / (draws + 1),
        "draws": draws,
        "seed": seed,
    }


def song_distance(frame, mean, spread, center):
    scaled = (frame[COLUMNS] - mean) / spread
    return euclidean(scaled, center)


def condition_columns(coded):
    passed = pd.DataFrame({name: rule(coded) for name, rule in CONDITION.items()})
    failed = passed.apply(
        lambda row: ",".join(name for name in CONDITION if not row[name]),
        axis=1,
    )
    return passed.sum(axis=1).astype(int), failed


def listened_kappa(human):
    heard = human.loc[human["순위"].isin(LISTENED_RANKS)].copy()
    if len(heard) != 10:
        raise ValueError("직접 들은 비교 구간은 51–60위 10곡이다.")
    kim = heard["관호 유사 여부"]
    ju = heard["재찬 유사 여부"]
    return float(cohen_kappa_score(kim, ju)), float((kim == ju).mean()), heard


def main():
    features = pd.read_csv(FEATURES)
    reference = features.loc[features["rank"].between(1, 50)].copy()
    target = features.loc[features["rank"].between(51, 100)].copy()
    mean, spread, center, threshold = fit_reference(reference)
    coded = measure(target, reference_cuts(reference))
    passed_count, failed = condition_columns(coded)
    human = pd.read_csv(HUMAN, encoding="utf-8-sig")
    distance = song_distance(target, mean, spread, center)
    table = pd.DataFrame({
        "순위": target["rank"].to_numpy(),
        "제목": target["title"].to_numpy(),
        "가수": target["artist"].to_numpy(),
        "통과 개수": passed_count.to_numpy(),
        "실패 조건": failed.to_numpy(),
        "거리": distance.to_numpy(),
    })
    table["거리 분석 포함 여부"] = np.where(table["거리"] <= threshold, "포함", "밖")
    table = table.merge(
        human[["순위", "유사 여부"]].rename(columns={"유사 여부": "사람 합친 판단"}),
        on="순위",
        how="left",
    )
    if table["사람 합친 판단"].isna().any():
        raise ValueError("사람 합친 판단과 순위가 맞지 않는다.")
    table = table.sort_values("순위")
    table.to_csv(OUTPUT, index=False, encoding="utf-8-sig")
    inside = int((table["거리 분석 포함 여부"] == "포함").sum())
    kappa, agreement, heard = listened_kappa(human)
    song_55 = heard.loc[heard["순위"].eq(55)].iloc[0]
    print(f"가중식: {WEIGHT_OF_RANK_ONE} - 순위")
    print(f"임계값: 1–50위 거리의 {DISTANCE_QUANTILE:.0%} = {threshold:.4f}")
    print(f"저장: {OUTPUT}")
    print(f"51–100위 포함 {inside}곡, 밖 {len(table) - inside}곡")
    print(f"51–60위 사람 사이 kappa {kappa:.4f}, 일치율 {agreement:.0%}")
    print(
        "55위는 직접 들은 구간이다. "
        f"관호 {song_55['관호 유사 여부']}, 재찬 {song_55['재찬 유사 여부']}"
    )
    comparison = permutation_inclusion(features, draws=9999, seed=0)
    summary = pd.DataFrame([{
        "관측 포함 곡 수": comparison["observed"],
        "귀무 평균": comparison["null_mean"],
        "귀무 2.5%": comparison["null_low"],
        "귀무 97.5%": comparison["null_high"],
        "더 많음 p": comparison["p_greater"],
        "더 적음 p": comparison["p_lesser"],
        "순열 횟수": comparison["draws"],
        "난수 씨앗": comparison["seed"],
    }])
    summary_path = ROOT / "data" / "rank_weighted_distance_permutation.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"저장: {summary_path}")
    print(
        f"순열 비교: 관측 {comparison['observed']}곡, "
        f"귀무 평균 {comparison['null_mean']:.1f}, "
        f"가운데 95% {comparison['null_low']:.0f}~{comparison['null_high']:.0f}"
    )
    print(
        f"하위권이 더 많이 포함될 p {comparison['p_greater']:.4f}, "
        f"더 적게 포함될 p {comparison['p_lesser']:.4f}"
    )


if __name__ == "__main__":
    main()
