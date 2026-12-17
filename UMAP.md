# 멜론 인디 Top100 UMAP 탐색

GitHub `main`의 `c6f0795`에 포함된 통합표 `data/songs_analysis.parquet`를 차트의 순위와 곡 ID로 대조한다. 입력은 2026년 9월 멜론 인디 Top100의 100곡이다. 통합표에 저장된 하이라이트 탐지 결과와 MERT 벡터를 재사용한다.

```powershell
python -m pip install -r requirements-analysis.txt
python src/analyze_umap.py
```

`FEATURE_WEIGHTS`의 초기 설정은 RMS 변동성(`rms_std`), 음색 밝기(`spectral_centroid_mean`), 빠르기(`tempo_bpm`)에 같은 가중치를 준다. RMS 변동성은 곡 구조 전체가 아닌 에너지 변화의 간단한 대리 지표다. 템포 추정치는 실제의 두 배나 절반일 수 있다.

먼저 1–50위와 51–100위의 입력 특징 분포를 상자그림으로 비교한다. 그다음 표준화한 특징에서 유클리드 거리를 기준으로 K-means 군집을 만들고, 같은 특징의 UMAP 2차원 좌표에서 군집과 순위 구간을 나란히 확인한다. 순위는 결과를 비교할 때 사용한다. 초기 군집 수는 4이며 `--clusters 3`처럼 바꿔 비교할 수 있다.

하이라이트 분석은 성공한 곡마다 중심 전후 30초의 여섯 MERT 벡터를 시간 순서대로 읽는다. `main`의 거리 함수를 재사용해 두 곡의 같은 상대 위치끼리 코사인 거리를 계산한 뒤 여섯 값을 평균한다. 이 거리 행렬로 평균 연결 계층 군집과 2차원 UMAP을 각각 계산한다. 두 분석 모두 순위는 색과 비율 집계에만 쓴다.

`outputs/umap_main/`에 다음 결과를 생성한다.

- `rank_feature_distributions.png` — 상·하위권 특징 분포
- `umap_overview.png` — 군집과 순위 구간을 표시한 산점도
- `song_clusters.csv` — 각 곡의 특징, 좌표, 군집
- `cluster_summary.csv` — 군집에 속한 곡 수, 순위 구간별 비율, 군집 입력 특징의 중앙값
- `within_cluster_medians.csv` — 전곡 음향 군집과 순위 구간별 표본 수 및 최신 하이라이트 위치·에너지·반복 점수의 중앙값. 위치는 v2 중심 시각을 음원 길이로 나눈 값이다. 반복 점수는 10초 크로마 시퀀스의 반복 유사도다.
- `umap_highlight_mert.png`, `mert_song_clusters.csv`, `mert_cluster_summary.csv` — 하이라이트 전후의 MERT 거리 기반 산점도와 군집 결과.

군집별 상위권 비율을 전체 기준인 50%와 비교하고, 양쪽 순위 구간에 표본이 있는 군집에서 하이라이트 지표를 탐색할 수 있다. 결과는 이달 차트 안에서의 연관성을 보여준다.

`c6f0795`의 기본 실행에서 전곡 음향 4개 군집은 모두 두 순위 구간을 포함했고, 상위 50위 비율은 42.1~55.0%였다. 하이라이트 MERT 시퀀스는 100곡 모두 유효했다. MERT 거리의 평균 연결 군집은 97곡 규모 군집 하나(상위 49곡, 하위 48곡)와 곡 하나씩인 군집 세 개로 나뉘었다. 이 설정에서는 하이라이트 MERT 공간에서 상·하위권의 뚜렷한 분리를 관찰하지 못했다.
