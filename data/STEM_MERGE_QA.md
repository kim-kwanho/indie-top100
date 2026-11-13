# 줄기 정제본 + librosa 병합 점검

- 행 수: 통과 (stem_clean·librosa 각 100행)
- 줄기 비중: 통과 (정제본 합≈1)
- 병합: 통과 (100행, rank·melon_song_id 기준 inner)

## 산출물
- `data/features_merged_1_100.csv` (100행 × 31열)

## 입력
- 줄기 정제본: `data/features_stem_1_100_clean.csv`
- librosa: `data/features_librosa_1_100.csv`

## 결과: 통과
