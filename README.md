# 인디 차트, 상위권과 닮은 하위권

숭실대 AI데이터분석및실습(21501755) Final Tutorial.  
김관호(20233122), 주재찬(20231820). 마감 2026-12-21 16:00.

2026년 9월 멜론 인디 월간 차트 100곡을 본다. 월간 순위는 [음원점수](https://faqs2.melon.com/customer/faq/informFaq.htm?faqId=QUES20160825000007)가 높은 순이고, 스트리밍 40%와 다운로드 60%로 계산한다. 발매 연도는 2026년이 아니어도 된다. 1위 「사랑하게 될 거야」(한로로)와 같은 앨범의 99위 「화해」처럼, 차트 순위와 소리의 자리가 늘 같지는 않다.

연구 질문은 이것이다. **1–50위 곡의 소리 평균에 가까운 51–100위 곡을 찾을 수 있는가.** 찾은 15곡은 그 거리 경계 안에 들어온 후보이다. 상위권과 같다는 판정도, 차트에서 과소평가됐다는 판정도 아니다.

공개본은 GitHub Pages 한 주소다.

**https://kim-kwanho.github.io/indie-top100/**

같은 내용이 저장소의 [analysis.ipynb](analysis.ipynb), [analysis.html](analysis.html), [index.html](index.html)에 있다. `index.html`이 Pages 첫 화면이다.

## 지금 읽는 결과

사람 기준 아홉 열만 표준화한 뒤, 순위 숫자는 거리에 넣지 않는다. 1–50위 평균까지의 유클리드 거리가 상위권 거리 중앙값 이하인 51–100위를 후보로 센다.

| 확인 | 값 | 읽는 법 |
| --- | --- | --- |
| 거리 경계 | 2.513 | 1–50위 거리의 중앙값 |
| 경계 안 | 상위권 25곡, 하위권 15곡 | 하위권 15곡이 후보 |
| 가장 가까운 하위권 | 98위 「투게더!」 0.983, 52위 「그댄 행복에 살텐데 (2022)」 1.047, 60위 「위잉위잉」 1.182 | 경계 안에서도 거리는 곡마다 다름 |
| K-means, k=2 | 각 묶음에 상위권 25곡과 하위권 25곡 | 아홉 열로 나눈 묶음이 순위를 가르지 않음 |
| 순열 5,000회 | 경계 안 하위권 평균 23.96곡. 15곡 이하는 4.2% | 우연이라면 드문 값이라 구분의 흔적은 있음. 단측이고, 같은 가수 곡을 따로 섞은 탐색 결과 |
| 후보 15곡의 중심 | 상위권 평균에 더 가까운 곡 9곡, 하위권 평균에 더 가까운 곡 6곡 | 효과는 작음 |

4.2%를 15곡이 상위권과 같다는 확정으로 읽지 않는다. 약하다는 말은 이 비율이 아니라, 묶음이 25/25로 갈리고 후보의 상당수가 하위권 평균에 더 가깝다는 효과 크기다.

## 노트북이 가는 순서

```mermaid
flowchart TD
  A[songs.csv] --> M[features_merged_1_100.csv]
  L[librosa 전곡 특징] --> M
  D[Demucs 소스 비중] --> M
  M --> C[빈칸·ID·비중 합 확인]
  C --> E[사람 기준 아홉 열 EDA]
  E --> K[K-means k=2]
  K --> U[UMAP 그림]
  U --> N[1-50위 평균까지 유클리드 거리]
  N --> P[순열 5,000회]
  P --> R[후보 15곡과 해석 한계]
```

1. **데이터.** `features_merged_1_100.csv`를 읽는다. 100행, 31열이다. 차트, librosa 전곡 특징, Demucs 소스 비중을 `melon_song_id`로 붙였다. 제목이 같은 다른 곡이 있어 제목으로 붙이지 않는다.
2. **정리.** 빈칸, 계산 불가, 곡 ID 중복, 소스 비중 합이 1이 아닌 곡은 없다. 사분위 범위에서 멀리 떨어진 칸은 26개, 21곡이다. 빼지 않는다.
3. **EDA.** 1–50위 하이라이트를 듣고 적은 문장을 아홉 열로 옮긴 뒤, 순위 구간의 평균·상자그림·상관을 본다. 순위 구간만으로 아홉 열이 한꺼번에 갈리지는 않는다. 「좋다고 말해」의 이웃은 관점마다 다르고, 그 목록은 `data/songs_analysis.parquet`에 미리 계산해 두었다.
4. **Prediction.** 아홉 열을 100곡 기준으로 표준화한다. K-means는 순위를 넣지 않고 두 묶음을 만든다. UMAP은 묶음을 만드는 방법이 아니라 위치를 보는 그림이다. 그다음 1–50위 평균까지의 거리로 후보를 세고, 순위 라벨을 5,000번 섞는다.
5. **읽는 한계.** 위 표의 해석을 본문 마지막에 둔다.

## 사람 기준 아홉 열

하이라이트 30초를 듣고 비슷하다고 본 조건을 표의 열에 옮겼다. 짧은 구간을 듣고 닮음을 판단하는 실험은 [Novello, McKinney, Kohlrausch (ISMIR 2006)](https://archives.ismir.net/ismir2006/paper/000148.pdf)에 정리되어 있다.

| 들은 조건 | 열 | 주의 |
| --- | --- | --- |
| 앞에 있는 소리 | `vocals`, `drums`, `bass`, `other` | 네 비중의 합은 1. `other`는 기타 하나가 아니라 나머지 소스 |
| 목소리 높이와 밝기 | `spectral_centroid_mean` | 보컬 음높이 그 자체가 아님 |
| 짧은 구절의 반복 | `highlight_repeat` | 하이라이트는 크로마 자기유사도와 에너지로 잡음 |
| 크기의 일정함 | `rms_std` | 신호 크기 변화 |
| 빠르기 | `tempo_bpm` | 추정값이 2배·절반으로 틀릴 수 있음 |
| 따뜻한 색깔 | `zcr_mean` | 영교차율로 본 거친 정도 |

전곡 음향 여섯 열(`tempo_bpm`, `rms_mean`, `rms_std`, `spectral_centroid_mean`, `spectral_bandwidth_mean`, `zcr_mean`)의 표준화는 EDA에서 단위를 맞추기 위한 단계다. 후보 거리는 그 여섯 열이 아니라 위 아홉 열이다. 조성은 추정값으로 둔다.

## 실행

저장소 루트에서 의존성을 설치하고 노트북을 연다. 공개본은 음원을 다시 읽지 않는다.

```bash
pip install -r requirements.txt
```

필요한 표는 `data/features_merged_1_100.csv`와, 이웃 예시 한 곳의 `data/songs_analysis.parquet`다. 곡 ID는 문자로 읽어 앞자리가 잘리지 않게 한다. 이 환경에서 마지막으로 돌린 커널은 Python 3.12다.

```python
import pandas as pd

songs = pd.read_csv("data/features_merged_1_100.csv", dtype={"melon_song_id": "string"})
songs[["rank", "title", "artist", "tempo_bpm", "vocals"]].head()
```

## 데이터

| 위치 | 역할 |
| --- | --- |
| `data/songs.csv` | 차트. `rank`, `title`, `artist`, `album`, `melon_song_id` |
| `data/features_merged_1_100.csv` | 분석에 읽는 100곡·31열 |
| `data/features_librosa_1_50.csv`, `data/features_librosa_51_100.csv` | 순위 구간별 librosa 결과. 추출 스크립트는 제거했다 |
| `data/features_stem_1_100.csv`, `data/features_stem_1_100_clean.csv` | Demucs 비중과 병합 전 정제본 |
| `data/songs_analysis.parquet` | 세 관점 이웃을 포함한 통합표. 공개 노트북은 「좋다고 말해」 이웃에 쓴다 |
| `data/midi_pilot_check.csv` | MIDI 파일럿. 3곡이 모두 단일 Electric Piano라 악기 구성 표로 쓰지 않음 |
| `analysis.ipynb` | 제출 노트북 |
| `analysis.html`, `index.html` | 같은 노트북의 HTML. Pages는 `index.html`을 연다 |
| `src/` | 추출·병합·검증 코드 |
| `plan.md` | 과제 일정과 제출 요건 |

수집 CSV는 보존한다. 표준화 좌표, 거리, 군집 결과는 노트북 실행 출력으로 본다.

소스 비중을 특징 파일에서 다시 맞출 때는 아래를 쓴다. 음원에서 비중을 다시 뽑을 때만 `src/extract_stem_proportions.py`를 실행한다.

```bash
python src/merge_and_validate_features.py
python src/validate_stem_features.py
python src/merge_stem_and_librosa.py
```

하이라이트와 MERT 시퀀스를 음원에서 다시 뽑는 절차는 공개본의 후보 계산과 분리되어 있다. 그때만 `requirements-mert.txt`와 로컬 `audio/{melon_song_id}.mp3`가 필요하고, 탐지 JSON과 모델 캐시는 저장소에 올리지 않는다. 진입점은 `src/extract_highlight_context.py`, `src/extract_mert_context.py`, `src/preprocess_and_eda.py`다.

## 저장소에 올리지 않는 것

음원, MIDI, Demucs 파형, 모델 가중치, 추출 캐시는 커밋하지 않는다. 수치 CSV와 통합 Parquet, 코드, 노트북, HTML, 문서만 둔다. 팀 음원 사본은 [Google Drive](https://drive.google.com/drive/folders/1z-rfdb1jnYziGA6kTZAYu-e1DWyJVyDI)에 있고, 로컬 작업 폴더 `audio/`는 `.gitignore`에 있다.

Pages 워크플로는 `main`에 푸시되면 저장소 루트를 올린다. 워크플로는 `.github/workflows/deploy-pages.yml`이다.

## 해석할 때

- 순위는 인기의 결과이지, 소리 차이의 원인은 아니다.
- UMAP에서 가깝다는 사실만으로 유사하다고 단정하지 않는다. 축에 음향 단위가 없다.
- 순열은 곡을 독립으로 섞는다. 같은 가수의 곡이 서로 닮은 점은 그 섞기에 들어 있지 않다.
- IQR 밖 값은 검토 표시이며 자동 삭제 기준이 아니다.
- 하이라이트를 고를 때 에너지를 썼으므로, 그 구간의 에너지가 높다는 사실만으로 별도 검증을 만들지 않는다.
