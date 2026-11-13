# 인디 Top100 유사성

숭실대 AI데이터분석및실습(21501755) Final Tutorial  
**김관호 · 주재찬**  
마감: 2026-12-21

멜론 월간 인디음악 Top100(2026년 9월, `GN0500`) 곡들의 **유사성**을 데이터 사이언스 파이프라인으로 본다.

- 단위: **곡 1개 = 표 1행**
- 두 경로: **소스 비중**(줄기) + **librosa**(하이라이트·음향·크로마)
- 이후: 병합 → 정제/표준화 → 상관 · 차원축소 · 군집 → 인사이트

제출은 GitHub Pages(노트북 + HTML)다. 상세 일정·채점 기준은 [`plan.md`](plan.md).

---

## 한눈에 보는 흐름

```text
차트  data/songs.csv
  │
  ├─ 비중 경로
  │     ① MIDI 파일럿 (basic-pitch, 3곡)
  │        → 악기 라벨이 한 종류로만 붙어 비중 열 불가
  │     ② Demucs 줄기 추출  vocals / drums / bass / other
  │        → data/features_stem_1_100.csv
  │     ③ 병합 전 정제  (stem_wrangling.ipynb)
  │        → data/features_stem_1_100_clean.csv
  │
  └─ librosa 경로
        하이라이트(크로마 자기유사도 + 에너지) · 음향 · 크로마 12
          → data/features_librosa_1_100.csv
              ↓
        가로 병합  (키: rank + melon_song_id)
          → data/features_merged_1_100.csv
              ↓
        분석  analysis.ipynb
          표준화 · 거리 · PCA/군집
```

### 비중 경로를 이렇게 잡은 이유

목표는 처음부터 **곡마다 소스(악기·트랙) 비중 1행**이다.  
MIDI는 그 비중을 뽑을 **후보 방법**이었고, 파일럿으로 검증했다. 세 곡 모두 `Electric Piano` 하나로만 나와 악기 비중이 성립하지 않았다 → 목표를 접은 것이 아니라 **추출 방법을 Demucs 줄기로 확정**한 것이다.

| 줄기 | 의미 |
| --- | --- |
| `vocals` | 보컬 에너지 비율 |
| `drums` | 드럼·타악기 |
| `bass` | 베이스 |
| `other` | 그 외(기타·키보드 등) |

네 값의 합은 1이다. 세부 악기명(기타 vs 피아노)이 아니라 **네 소스 그룹** 비율이다.

---

## 저장소에 올리는 것 / 올리지 않는 것

| 올린다 | 올리지 않는다 |
| --- | --- |
| 수치 특징 CSV, QA 마크다운 | 음원 (`audio/`) |
| 노트북·`.py` 스크립트 | MIDI 원본 (`midi/`) |
| `plan.md`, 문서 | Demucs 줄기 파형 |

팀 음원 공유: [Google Drive — indie-top100 audio](https://drive.google.com/drive/folders/1z-rfdb1jnYziGA6kTZAYu-e1DWyJVyDI)  
로컬 파일명: `{melon_song_id}.mp3` (또는 `.wav`, `.flac`)

---

## 디렉터리

```text
indie-top100/
├── plan.md                 # 과제·일정·역할
├── README.md
├── AGENTS.md               # 에이전트 작업 범위
├── requirements.txt
├── analysis.ipynb          # librosa 쪽 분석·EDA
├── stem_wrangling.ipynb    # 줄기 병합 전 정제 (튜토리얼용)
├── data/
│   ├── songs.csv
│   ├── midi_pilot_check.csv
│   ├── features_stem_1_100.csv
│   ├── features_stem_1_100_clean.csv
│   ├── features_librosa_1_50.csv / _51_100.csv / _1_100.csv
│   ├── features_merged_1_100.csv
│   ├── WRANGLING_QA.md / STEM_WRANGLING_QA.md / STEM_MERGE_QA.md
│   └── …
├── analysis/               # EDA 산출·노트
├── docs/                   # 역할 분담 등
└── src/                    # 추출·검증·병합 스크립트
```

---

## 주요 산출물

| 단계 | 파일 | 설명 |
| --- | --- | --- |
| 차트 | `data/songs.csv` | rank, title, artist, album, melon_song_id |
| MIDI 파일럿 | `data/midi_pilot_check.csv` | 3곡 검증 결과 |
| 줄기 원본 | `data/features_stem_1_100.csv` | Demucs 추출 (덮지 않음) |
| 줄기 정제 | `data/features_stem_1_100_clean.csv` | 합=1, 차트 대조·IQR 검토 후 |
| librosa | `data/features_librosa_1_100.csv` | 100곡 음향·하이라이트·크로마 |
| 병합 | `data/features_merged_1_100.csv` | 줄기 + librosa (100×31) |
| 분석용 | `analysis/` · `analysis.ipynb` | 표준화·EDA·군집 탐색 |

식별 열(`rank`, `title`, `artist`, `melon_song_id`, `audio_file`)은 **거리 계산에 넣지 않는다.**

---

## 재현 방법

저장소 루트에서 실행한다.

### 환경

```bash
pip install -r requirements.txt
```

librosa 분석용 기본 의존성은 `requirements.txt`다.  
줄기 추출(Demucs)·MIDI 파일럿(basic-pitch)은 별도 설치가 필요하다.

### 비중 경로 (이미 CSV가 있으면 정제·병합만)

```bash
# 1) 줄기 점검·정제 (원본 보존 → clean 생성)
python src/validate_stem_features.py

# 2) 정제본 + librosa 병합
python src/merge_stem_and_librosa.py
```

같은 정제를 노트북으로 따라가려면: [`stem_wrangling.ipynb`](stem_wrangling.ipynb)

### librosa 경로 (참고)

```bash
# 1–50 / 51–100 병합·QA
python src/merge_and_validate_features.py

# EDA·표준화 재실행
python src/preprocess_and_eda.py
```

공유 분석 노트북: [`analysis.ipynb`](analysis.ipynb)

### 추출·검증 스크립트 (음원 로컬 필요)

| 스크립트 | 역할 |
| --- | --- |
| `src/check_midi_pilot.py` | MIDI 파일럿 3곡 |
| `src/check_stem_proportions.py` | 줄기 비중 파일럿 |
| `src/extract_stem_proportions.py` | 1–100 줄기 비중 |
| `src/validate_stem_features.py` | 줄기 병합 전 정제 |
| `src/merge_stem_and_librosa.py` | 줄기 + librosa 병합 |
| `src/extract_librosa_1_50.py` | 1–50 librosa |
| `src/extract_librosa_51_100.py` | 51–100 librosa |
| `src/merge_and_validate_features.py` | librosa 1–100 병합·QA |

---

## 정제 원칙 (양쪽 공통)

1. 원본 CSV는 보존하고, 고친 값은 별도 파일로 둔다.
2. 차트(`songs.csv`)와 순위·곡명·가수·곡 ID를 대조한다.
3. 결측·무한·범위 오류는 자동으로 “대충 고치지” 않고 실패로 둔다.
4. IQR 극단값은 **목록만** 남기고 삭제·윈저화하지 않는다.
5. 줄기 네 열은 합=1 구성비라, 거리 계산에 네 열을 모두 쓰면 정보가 겹친다 → 분석 단계에서 선택한다.

---

## 역할·문서

| 문서 | 내용 |
| --- | --- |
| [`plan.md`](plan.md) | 주제, 흐름, 일정, 제출 요건 |
| [`docs/wrangling_role_split.md`](docs/wrangling_role_split.md) | librosa wrangling 역할 분담 |
| [`analysis/EDA_NOTES.md`](analysis/EDA_NOTES.md) | 100곡 EDA·정제 결정 요약 |
| [`AGENTS.md`](AGENTS.md) | 에이전트 작업 범위 |

librosa 1–50 / 51–100 추출은 브랜치별로 나눈 뒤 병합했다.  
노트북 하나를 두 사람이 동시에 수정하지 않는다. 개인 실험용 `workspace_*.ipynb`는 로컬 전용이다.

---

## 주의 (분석 해석)

- `highlight_repeat`는 반복 **횟수**가 아니라 크로마 유사도 점수다.
- `highlight_start_sec`는 음원에서 자동 추정한 구간이며, 실제 후렴 시작과 다를 수 있다.
- 템포는 2배·절반 오차가 날 수 있다. 조성은 추정값이다.
- 차트 순위와 음향 특징의 관계는 **연관성**으로 해석하고, 인기의 원인이라고 단정하지 않는다.
