# 팀원(주재찬 측) 전달용 프롬프트

`indie-top100`에서 **줄기+librosa 병합본을 받아 교차 검토 → 특징 선택·표준화 → EDA·군집**을 맡아줘.  
저장소 문서(`plan.md`, `README.md`, `docs/wrangling_role_split.md`)는 참고이고, 이 요청과 충돌하면 **이 프롬프트를 우선**한다.

## 배경 (이미 끝난 일 — 다시 하지 말 것)

관호 측이 `main`에 올려 둔 상태다 (커밋 `8f13544` 이후).

1. MIDI(basic-pitch) 파일럿 3곡 → 악기 라벨이 한 종류라 **비중 열로 쓰기 어렵다**고 판정 (`data/midi_pilot_check.csv`).
2. 목표(곡당 소스 비중 1행)는 유지하고, 추출을 Demucs 줄기 `vocals`/`drums`/`bass`/`other`로 확정.
3. 병합 **전** 줄기 정제 (`stem_wrangling.ipynb` / `src/validate_stem_features.py`) → `data/features_stem_1_100_clean.csv`.
4. librosa와 가로 병합 → **`data/features_merged_1_100.csv` (100행 × 31열)**.

음원·MIDI·줄기 파형은 저장소에 없다. 수치 CSV만 쓴다.

## 시작할 때

1. `git pull`로 `origin/main` 최신을 받는다. 이전 대화 상태를 최신이라고 가정하지 않는다.
2. 입력은 **`data/features_merged_1_100.csv`** 다. librosa-only 원본(`features_librosa_1_100_raw.csv`)만 쓰지 말고, 줄기 열이 들어 있는 병합본을 기준으로 한다.
3. 참고: `data/STEM_WRANGLING_QA.md`, `data/STEM_MERGE_QA.md`, `stem_wrangling.ipynb`, `analysis/EDA_NOTES.md`(기존 librosa-only EDA).
4. 원본 병합 CSV·줄기 원본·librosa 원본을 **덮어쓰지 않는다**. 분석용 가공본은 별도 파일로 둔다.
5. `analysis.ipynb`를 둘이 동시에 고치지 않는다. 개인 실험은 `workspace_*.ipynb`(gitignore).

## 맡을 작업

### A. 교차 검토

- 100행, 순위 1–100·`melon_song_id` 중복/누락 없음, `songs.csv`와 곡명·가수 일치.
- `vocals+drums+bass+other` 합 ≈ 1, 결측·무한 없음.
- 식별 열(`rank`, `title`, `artist`, `melon_song_id`, `audio_file`)은 거리 계산에 넣지 않는다.

### B. 특징 선택 · 표준화

- 기존처럼 기본 6개(`tempo_bpm`, `rms_mean`, `rms_std`, `spectral_centroid_mean`, `spectral_bandwidth_mean`, `zcr_mean`)로 시작하고, 크로마 12개 추가와 비교한다.
- **줄기 비중**을 넣은 세트와 넣지 않은 세트를 비교한다. 합=1이라 네 열을 모두 쓰면 정보가 겹친다 → 하나 빼거나 묶음 가중(√n)을 정하고 이유를 적는다.
- `StandardScaler`는 분석 대상 100곡에서 한 번. 묶음별 가중 규칙을 코드·노트에 남긴다.
- IQR 극단값은 자동 삭제·윈저화하지 않는다. 필요하면 목록만 참고.

### C. EDA · 군집

- 분포·상관·PCA(또는 t-SNE/UMAP) · K-means 등 탐색. k·시드는 여러 번 비교하고 **확정 장르처럼 단정하지 않는다**.
- 차트 순위와 특징의 관계는 **연관성**으로만 해석한다.
- `highlight_repeat`는 반복 횟수가 아님. `highlight_start_sec`는 자동 추정값.

## 산출물

- 분석용 CSV (예: `analysis/features_analysis_merged_1_100.csv` — 이름은 팀 규칙에 맞게)
- 갱신된 `analysis.ipynb` 및/또는 재현 스크립트
- 짧은 노트: 선택한 열, 제외한 열, 스케일·가중 이유, 군집 탐색 요약 (`analysis/EDA_NOTES.md` 갱신 또는 별도 파일)
- 커밋 후 경로·요약·커밋 해시를 알려 준다

## 하지 말 것

- 줄기/MIDI **재추출**, 음원 다운로드, Demucs 재실행
- 관호 측 원본·정제·병합 CSV 덮어쓰기
- 음원·MIDI·줄기 파형 커밋
- “인기 원인” 단정, 극단값 자동 삭제

## 한 줄 목표

**`features_merged_1_100.csv`를 검증한 뒤, 줄기 비중을 넣을지 정하고, 표준화·EDA·군집까지 튜토리얼에 보이게 정리한다.**
