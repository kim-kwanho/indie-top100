# 인디 Top100 데이터 wrangling 역할 분담

대상은 멜론 2026년 9월 인디 월간 Top100 특징이다. 작업 기준은 **곡 1개 = 1행**이며, 두 사람이 같은 노트북이나 같은 CSV를 동시에 수정하지 않는다.

| 담당 | 작업 | 산출물 |
| --- | --- | --- |
| 김관호 측 | librosa 1–100 병합·QA; MIDI 파일럿 후 Demucs 줄기 비중 추출·병합 전 정제·librosa와 가로 병합 | `features_librosa_1_100_raw.csv`, `WRANGLING_QA.md`; `features_stem_1_100(_clean).csv`, `features_merged_1_100.csv`, `stem_wrangling.ipynb`, `STEM_*_QA.md` |
| 주재찬 측 | 병합본 교차 검토, 분석용 특징 선택(줄기 열 포함 여부), 변환·표준화, EDA, 군집 비교 | 분석용 데이터·코드·시각화와 해석 (`analysis.ipynb`) |

## 줄기·병합 인계 (관호 → 재찬)

- 입력: `data/features_merged_1_100.csv` (100행 × 31열). 줄기 정제 노트북은 `stem_wrangling.ipynb`.
- `vocals`·`drums`·`bass`·`other`는 합=1. 네 열을 모두 거리 계산에 넣으면 중복이 생긴다.
- IQR 극단값은 삭제하지 않았다. 목록은 `data/STEM_WRANGLING_QA.md`.

## 두 사람이 먼저 공유할 기준

- 원본 1–50위, 51–100위 CSV와 병합 원본은 보존한다. 실제로 값을 바꾼 분석용 데이터는 별도 파일로 만든다.
- `rank`, `melon_song_id`, `title`, `artist`, `audio_file`은 식별·해석용이다. 거리 계산용 수치 특징에 넣지 않는다.
- 결측·무한값, 중복 곡 ID, 차트와 다른 곡명·가수는 오류로 점검한다. 통계적으로 극단적인 수치는 자동 삭제하지 않고 곡별로 확인한다.
- `highlight_repeat`는 반복 횟수가 아니라 유사도 점수다. `highlight_start_sec`는 기존 시간 변환 계산의 한계가 있으므로 실제 후렴 시작 시각으로 단정하지 않는다.
- 군집을 만들기 전에는 선택한 수치 특징의 스케일을 맞춘다. 표준화 기준은 분석 대상 100곡 전체에서 한 번 계산하고 재현 가능한 코드로 남긴다.
- 음원·MIDI 원본은 GitHub에 올리지 않는다.

## 인계 순서

1. 팀원 에이전트가 원격 최신 파일을 확인하고 병합본·점검표·재실행 코드를 전달한다.
2. 주재찬 측이 100행, 컬럼 일치, 순위·곡 ID 누락과 중복, 곡명·가수 매칭 결과를 교차 확인한다.
3. 주재찬 측이 분석 목적에 맞는 특징을 선택한다. 우선 `tempo_bpm`, `rms_mean`, `rms_std`, `spectral_centroid_mean`, `spectral_bandwidth_mean`, `zcr_mean`으로 시작하고, 크로마 12개·줄기 비중(`vocals`/`drums`/`bass`/`other`)을 넣은 결과와 비교한다.
4. 분포와 이상값 검토 결과를 보고 변환·표준화 방법을 확정한다. 선택한 컬럼, 제외한 컬럼, 변환식과 이유를 튜토리얼에 기록한다.
5. EDA와 군집 결과를 본 뒤 검증 가능한 가설을 좁힌다. 차트 순위와 음향 특징의 관계는 연관성으로 해석하며 인기의 원인이라고 단정하지 않는다.

librosa 병합·QA용(과거) 요청: [teammate_wrangling_prompt.md](teammate_wrangling_prompt.md)  
**지금 주재찬 측 인계(분석) 요청:** [teammate_analysis_prompt.md](teammate_analysis_prompt.md)
