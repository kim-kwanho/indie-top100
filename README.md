# 인디 Top100 유사성

숭실대 AI데이터분석및실습(21501755) Final Tutorial  
**김관호 · 주재찬**  
마감: 2026-12-21

멜론 2026년 9월 인디 월간 Top100(`GN0500`)에서 곡들의 음악적 공통점을 탐색한다. 전곡의 빠르기·에너지·음색을 요약한 librosa 특징, Demucs 소스 구성, 하이라이트 전후 흐름을 표현한 MERT 시퀀스를 비교해 가설을 구체화한다.

기본 관측 단위는 **곡 1개 = 표 1행**이다. 수집·추출 원본은 보존하고, 분석에서 쓰는 원본 특징과 가공값은 **하나의 `analysis_df`**로 연결한다. 제출물은 GitHub Pages의 노트북·HTML이며, 과제 요건과 일정은 [plan.md](plan.md)에 있다.

## 분석 흐름

```text
차트·librosa 특징·Demucs 소스 비중
                 ↓ 곡 ID 대조·범위·결측·구성비 검증
           원본 100곡 × 31열
                 ├─ 음향 6개 → Z-score → PCA 2D·3D
                 ├─ 소스 4개 → 제곱근 변환 → 구성 비교
로컬 음원 ─ 크로마 반복성·에너지로 하이라이트 탐지
                 └─ 전 10초·중심 10초·후 10초 → 순서 있는 MERT 6×768
                 ↓ 곡 ID 일대일 결합
        analysis_df → data/songs_analysis.parquet
                 ↓
        분포·상관·표현별 이웃·검토 후보
                 ↓
         연구 질문 확정 → 가설검정·해석
```

PCA 좌표는 전곡 음향 특징의 요약이며 MERT는 선택한 하이라이트 전후의 흐름을 표현한다. 음향은 표준화한 여섯 특징의 유클리드 거리, 소스 구성은 Hellinger 거리, MERT는 같은 상대 위치 여섯 구간의 코사인 거리 평균으로 비교한다. 새 열을 모두 하나의 거리 계산에 넣지 않는다. 순위는 음악 거리의 입력에서 제외하고, 가공 설정을 순위와의 유의성으로 고르지 않는다.

## 시작하기

저장소 루트에서 실행한다.

```bash
pip install -r requirements.txt
```

[analysis.ipynb](analysis.ipynb)를 위에서부터 실행하면 입력 검증과 기존 EDA, 통합 분석표 작성 과정을 따라갈 수 있다. 기존 재실행 명령 `python src/preprocess_and_eda.py`도 통합 데이터 가공 진입점으로 사용한다.

만들어진 분석표는 다음과 같이 읽는다.

```python
import pandas as pd

analysis_df = pd.read_parquet('data/songs_analysis.parquet')
analysis_df[['rank', 'title', 'artist', 'tempo_bpm', 'vocals']].head()
```

한 행에는 원본 31열, 표준화 음향 특징, PCA 좌표, 변환한 소스 비중, 새 하이라이트 시각, MERT 시퀀스, QA 표시와 곡별 이웃 요약을 함께 둔다. `mert_context_sequence`는 6×768 배열이며 Parquet 안에서 목록형 자료로 보관한다. 분석에서 실제 사용할 열은 질문에 맞춰 선택한다. 원래 단위의 평균 차이를 물을 때는 표준화값이나 PCA 점수로 바꾸지 않는다.

MERT 추출에는 로컬 음원이 필요하다. 1·4·49·63·84위의 다섯 곡으로 위치·구간·추출 방식을 확인한 설정을 전체 곡에 동일하게 적용한다. 모델 revision·layer·구간 길이·거리 규칙은 고정하며 실패한 시퀀스를 0으로 채우지 않는다. 5초 구간 안의 모델 출력을 평균하되, 여섯 구간의 순서는 유지한다.

### 하이라이트와 MERT를 음원에서 다시 추출하기

배포된 통합 Parquet를 읽거나 그 안의 벡터로 분석표를 다시 만들 때는 모델 추론이 필요하지 않다. 음원에서 새로 추출할 때만 MERT 의존성을 설치한다.

```bash
pip install -r requirements-mert.txt
```

음원을 `audio/{melon_song_id}.mp3` 형태로 둔 경우, 먼저 하이라이트 후보를 계산한다. `--audio-dir`는 실제 음원 폴더로 지정하며, 폴더가 여러 개면 같은 옵션을 반복할 수 있다.

```bash
python src/extract_highlight_context.py --chart data/songs.csv --audio-dir audio --output ../audio_job/highlight_context_1_100_detections.json --workers 2
```

탐지기는 실제 프레임 시간을 같은 1초 격자로 집계하고, 10초 크로마 시퀀스의 반복성과 에너지를 함께 평가한다. 겹치는 구간과 너무 가까운 구간을 반복 근거에서 제외하고, 전후 30초를 확보할 수 있는 후보 중 하나를 선택한다. 선택된 중심을 `h`라 하면 여섯 MERT 구간의 시작은 `h−15, h−10, h−5, h, h+5, h+10`초다.

탐지 결과를 입력으로 MERT를 추출한다.

```bash
python src/extract_mert_context.py --chart data/songs.csv --audio-dir audio --detections ../audio_job/highlight_context_1_100_detections.json --cache ../audio_job/mert_context_1_100_cache.parquet --model-cache ../.tools/hf_cache --threads 4
```

특정 곡만 먼저 실행하려면 탐지·MERT 명령에 `--ranks 1,4,49,63,84`를 추가한다. 음원 내용, 하이라이트 위치와 추출 설정이 같은 성공 행만 재사용한다. 캐시와 탐지 JSON은 실행 재개를 위한 로컬 작업 파일이며 후속 분석 인계 파일은 아니다. 모델을 이미 내려받은 환경에서는 MERT 명령에 `--offline`을 추가할 수 있다.

추출 후 캐시를 곡 ID로 연결해 최종 분석표를 만든다.

```bash
python src/preprocess_and_eda.py --mert-cache ../audio_job/mert_context_1_100_cache.parquet
```

사용 모델은 `m-a-p/MERT-v1-95M`의 고정 revision이다. 여섯 5초 구간을 24 kHz로 처리하고 마지막 은닉층을 구간 안에서 시간 평균한 뒤 각각 L2 정규화한다. 여섯 벡터를 다시 평균하지 않는다. 전→중심과 중심→후의 MERT 변화량, 모델 전처리 전 원신호의 구간별 RMS도 함께 확인한다. 설정·행별 fingerprint·시각·배열 차원·유한값을 검사하므로 기존 고정 비율 평균 벡터 캐시를 새 분석에 섞어 사용할 수 없다. 음원 길이가 기존 librosa 입력과 2초 넘게 다르면 자동 삭제하지 않고 검토 표시를 남긴다.

## 데이터와 디렉터리

| 위치 | 역할 |
| --- | --- |
| `data/songs.csv` | 차트와 곡 식별 정보 |
| `data/features_merged_1_100.csv` | librosa와 소스 비중을 합친 100곡·31열 입력 |
| `data/features_librosa_*.csv`, `data/features_stem_*.csv` | 수집·추출·병합 검증을 재현하는 입력 |
| `data/midi_pilot_check.csv`, `data/stem_proportion_pilot.csv` | 추출 방법 파일럿 기록 |
| `data/songs_analysis.parquet` | 후속 EDA·가설검정에 인계할 통합 분석표 |
| `data/*QA.md`, `data/REPORT_LIBROSA_51_100.md` | 추출·병합 점검 기록 |
| `analysis.ipynb` | 공유 분석 노트북 |
| `highlight_context_pilot.ipynb` | 하이라이트·전후 구간 설정을 확인한 5곡 파일럿 |
| `stem_wrangling.ipynb` | 소스 비중의 병합 전 정제 |
| `analysis/` | 원본과 가공값을 구분하는 분석 설명. 그림은 노트북 출력으로 본다 |
| `src/` | 추출·검증·가공 코드 |
| `docs/` | 역할 분담·가설검정 절차 |

수집·추출 단계의 입력 CSV 10개를 보존한다. 분석 단계에서 만들던 표준화·좌표·곡 쌍 거리·군집 요약 CSV는 통합표와 노트북 출력으로 대체한다. 곡 쌍 거리는 필요할 때 통합표의 해당 표현에서 다시 계산한다.

## 소스 비중을 만든 과정

악기 비중 추출 후보로 MIDI 파일럿 3곡을 확인했지만 모두 단일 `Electric Piano`로 나와 악기 구성 표를 만들 수 없었다. 이후 Demucs가 분리한 `vocals`, `drums`, `bass`, `other`의 에너지 비중을 사용했다.

네 비중은 합이 1인 구성비다. `other`는 기타(guitar)만이 아니라 나머지 소스다. 네 값을 독립된 네 악기 변수로 해석하지 않고, 전체 구성의 차이를 Hellinger 거리로 비교한다. 에너지 비중은 악기 개수나 청각적 중요도와 같지 않다.

추출·병합을 다시 확인하려면 다음을 실행한다.

```bash
python src/merge_and_validate_features.py
python src/validate_stem_features.py
python src/merge_stem_and_librosa.py
```

librosa 특징은 순위별 추출을 마친 뒤 `data/features_librosa_*.csv`에 있다. 그 순위 조각 스크립트는 분석 사용자가 다시 실행하지 않으므로 두지 않았다. 음원에서 소스 비중을 다시 뽑을 때만 `src/extract_stem_proportions.py`를 쓴다. Demucs·MIDI 파일럿은 각 추출 도구의 설치 환경이 필요하다.

## 검토와 해석 기준

- 곡 ID로 차트·librosa·소스 표를 일대일 연결하고 원본 수치가 유지되는지 확인한다.
- 결측·무한값·ID 불일치·소스 범위 오류는 원인을 확인한다. IQR 밖 값과 특이한 이웃은 검토 표시이며 자동 삭제·대체 기준이 아니다.
- PCA 2D·3D는 표현의 일부를 보여준다. 그림의 가까움과 원래 특징 공간의 거리를 구분한다.
- 원본 31열의 `highlight_start_sec`·`highlight_repeat`는 이전 추출 기록이다. 현재 구간 선택에는 재계산한 `highlight_center_sec_v2`와 시작·끝 시각을 사용한다. 새 반복성 점수도 후렴 정답이나 반복 횟수는 아니다.
- 경계 조건·낮은 반복성 등의 하이라이트 표시와 IQR 표시는 검토할 대상을 찾는 기준이다. 실제 구간이 부족하면 음원을 복사하거나 0 벡터로 채우지 않는다.
- MERT 시퀀스는 하이라이트 전후의 5초 단위 흐름을 보존한다. 5초 안의 음표 순서, 곡 전체의 반복 횟수, DTW 정렬과 위치별 가중치는 별도의 분석이다.
- 에너지를 하이라이트 선택 기준으로 사용했으므로 중심 에너지가 높게 나온 사실만으로 독립적인 가설 검증 결과를 만들지 않는다.
- 같은 자료의 EDA에서 고른 가설은 탐색적 검정으로 보고한다. 순위와 특징의 연관성을 인기의 원인으로 해석하지 않는다.

## 협업 문서

| 문서 | 내용 |
| --- | --- |
| [역할 분담](docs/wrangling_role_split.md) | 재찬의 통합표 가공과 관호의 가설검정 인계 |
| [EDA 기준](analysis/EDA_NOTES.md) | 원본·파생값의 구분과 곡 관계 해석 |
| [가설검정 파이프라인](docs/hypothesis_testing_pipeline.md) | 입력 계약, 가설 명세, 검정과 결론 작성 |
| [과제 계획](plan.md) | 주제·일정·제출 요건 |

공유 노트북은 한 번에 한 사람이 수정하고 개인 실험용 `workspace_*.ipynb`·`*.local.ipynb`는 로컬에서만 사용한다.

저장소에는 수치 특징 CSV·통합 Parquet, 코드·노트북, 그림과 문서를 올린다. 음원·MIDI·Demucs 파형·모델 가중치는 올리지 않는다. 팀 음원은 [Google Drive](https://drive.google.com/drive/folders/1z-rfdb1jnYziGA6kTZAYu-e1DWyJVyDI)에 있으며 로컬 파일명은 `{melon_song_id}.mp3` 또는 `.wav`, `.flac`다.
