"""관호와 재찬의 51–100위 유사 판단을 하나로 합친다.

둘 다 유사일 때만 유사다. 하나라도 다름이면 다름이다.
합친 유사 여부와 컴퓨터 분류의 Cohen's kappa를 계산한다.
컴퓨터 절단값은 바꾸지 않는다.
"""

import json
import re
from pathlib import Path

import pandas as pd

from computer_similarity import OUTPUT as COMPUTER, ROOT, kappa_against_human

KIM = ROOT / "notebooks" / "listening_sheet.ipynb"
JU = ROOT / "notebooks" / "listening_sheet_ju.ipynb"
MERGED = ROOT / "data" / "human_similarity_51_100.csv"
LABEL = {1: "유사", 2: "다름"}


def labels_from_notebook(path):
    notebook = json.loads(Path(path).read_text(encoding="utf-8"))
    text = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
    found = {}
    for match in re.finditer(r"기록\((\d+),\s*(\{.*?\})\)", text):
        rank = int(match.group(1))
        if rank < 51 or rank > 100:
            continue
        body = json.loads(match.group(2).replace(" ", ""))
        code = int(body["유사"])
        if code not in LABEL:
            raise ValueError(f"{path.name} {rank}위 유사 번호가 {code}이다.")
        if rank in found:
            raise ValueError(f"{path.name} {rank}위가 두 번 적혀 있다.")
        found[rank] = LABEL[code]
    missing = [rank for rank in range(51, 101) if rank not in found]
    if missing:
        raise ValueError(f"{path.name}에 빈 순위가 있다: {missing}")
    return found


def merge_labels(kim, ju):
    if set(kim) != set(ju):
        raise ValueError("두 사람의 순위가 다르다.")
    rows = []
    for rank in range(51, 101):
        agreed = kim[rank] == "유사" and ju[rank] == "유사"
        rows.append(
            {
                "순위": rank,
                "관호 유사 여부": kim[rank],
                "재찬 유사 여부": ju[rank],
                "유사 여부": "유사" if agreed else "다름",
                "불일치": "아니오" if kim[rank] == ju[rank] else "예",
            }
        )
    return pd.DataFrame(rows)


def main():
    merged = merge_labels(labels_from_notebook(KIM), labels_from_notebook(JU))
    computer = pd.read_csv(COMPUTER, encoding="utf-8-sig")
    merged = computer[["순위", "제목", "가수"]].merge(merged, on="순위", how="left")
    if merged["유사 여부"].isna().any():
        raise ValueError("컴퓨터 분류와 순위가 맞지 않는다.")
    merged.to_csv(MERGED, index=False, encoding="utf-8-sig")
    score, missing = kappa_against_human(computer, merged)
    compared = computer.merge(merged[["순위", "유사 여부"]], on="순위")
    print(f"저장: {MERGED}")
    print(f"합친 유사 {(merged['유사 여부'] == '유사').sum()}곡, 다름 {(merged['유사 여부'] == '다름').sum()}곡")
    print(f"불일치 {(merged['불일치'] == '예').sum()}곡")
    print(compared.groupby(["유사 여부", "컴퓨터 유사 여부"]).size().to_string())
    if missing:
        print(f"카파 보류. 빈 순위 {missing}")
        return
    print(f"Cohen's kappa {score:.4f}")


if __name__ == "__main__":
    main()
