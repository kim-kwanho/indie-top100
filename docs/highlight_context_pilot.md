# 하이라이트 전후 MERT: 파일럿에서 전체 곡으로

곡의 고정 비율 다섯 지점에서 얻은 평균 벡터 대신, 자동 선택한 하이라이트 전후 30초를 여섯 개의 순서 있는 5초 벡터로 표현한다. 1·4·49·63·84위의 다섯 곡에서 위치와 추출 과정을 확인한 설정을 전체 곡에 동일하게 적용한다. 이 다섯 곡은 특징 범위와 극단값을 살펴보기 위한 사례이며 Top100을 대표하는 추론 표본은 아니다.

## 하이라이트 탐지

`src/highlight_context.py`의 `detect_highlight(audio_path)`를 사용한다.

1. 음원을 모노·22,050Hz로 읽고 크로마와 RMS를 같은 프레임 간격으로 계산한다.
2. 원래 프레임의 실제 시간값을 함께 보관하며 두 특징을 동일한 1초 구간으로 집계한다.
3. 시간순 크로마 패턴을 10초씩 비교한다. 두 구간은 겹치지 않고 2초 이상 떨어져 있어야 하므로 시작 시각 차이는 최소 12초다.
4. 후보별로 다른 구간과의 최대 평균 크로마 코사인 유사도를 반복성 점수로 사용한다.
5. 후보의 평균 RMS를 곡 안 후보들의 95백분위 RMS로 나눠 0~1로 제한한다. 반복성 점수와 이 상대 에너지의 곱으로 후보를 선택한다.
6. 전후 30초가 모두 음원 안에 있는 후보 중 가장 높은 점수를 선택한다. 동점은 이른 구간을 택한다.

기존 추출기의 압축 프레임 번호를 초로 환산하는 계산은 사용하지 않는다. 기존 원본 CSV도 변경하지 않는다. 새 중심 시각 `highlight_center_sec_v2`, 중심 10초의 시작·끝, 여섯 구간 시작 시각, 유사 구간 위치, 검토 표시와 설정 해시를 반환한다.

반복성 점수는 후렴 정답이나 반복 횟수가 아니다. 낮은 반복성·평평한 점수·경계 조건 등의 표시는 청취 검토할 대상을 찾는 기준이다. 에너지를 탐지 기준으로 사용했으므로, 중심 에너지가 높다는 사실만으로 독립적인 가설 검증 결과를 만들지 않는다.

## MERT 추출과 거리

`src/extract_mert_context.py`의 `extract_context(audio_path, detection, extractor=model)`를 사용한다. 기존 `FrozenMertExtractor`의 고정 모델·revision·24kHz 입력·마지막 층을 유지한다.

하이라이트 중심을 h라고 할 때 5초 구간의 시작은 h−15, h−10, h−5, h, h+5, h+10초다. 순서는 전①·전②·중심①·중심②·후①·후②다. 각 구간의 모델 시간축을 평균하고 L2 정규화하지만, 여섯 벡터는 다시 평균하지 않는다. `mert_context_sequence`에 6×768 배열로 보관한다. 5초보다 세밀한 음표 순서를 보존하는 설계는 아니다.

각 구간의 RMS는 모델 전처리 이전의 원본 모노 파형에서 계산한다. 구간이 부족하거나 잘못된 경우 음원을 복사·패딩·이동해 채우지 않으며 상태와 오류를 남긴다. 실패한 곡에 부분 벡터나 0 벡터를 넣지 않는다.

주 거리 `context_cosine_distance`는 같은 상대 위치끼리 계산한 여섯 코사인 거리의 평균이다. 단계 변화 요약은 전→중심과 중심→후의 각 2×2 구간 쌍 코사인 거리 평균으로 기록한다. 둘은 서로 다른 질문에 답하는 값이다. 별도의 중심 가중치나 DTW는 이번 기본안에 적용하지 않는다.

하이라이트 설정·모델 설정 해시, 원본 음원 해시, 실제 시각과 요청 시각을 기록한다. 기존 고정 비율 MERT 캐시와 설정이 다르므로 서로 재사용하지 않는다.

## 전체 곡 추출과 인계

`highlight_context_pilot.ipynb`는 다섯 곡에서 시간별 그래프, 실제 시각·RMS, MERT 변화, 순서 뒤집기 예시를 확인한 기록이다. 전체 곡의 현재 분석은 `analysis.ipynb`에서 실행한다. 원본 음원·로컬 검토 음원·모델 가중치는 저장소에 포함하지 않는다.

탐지와 모델 추출은 아래 순서로 실행한다. `--audio-dir`는 반복해서 여러 음원 폴더를 지정할 수 있고, `--ranks 1,4,49,63,84`로 대상 곡을 제한할 수 있다.

```bash
python src/extract_highlight_context.py --chart data/songs.csv --audio-dir audio --output ../audio_job/highlight_context_1_100_detections.json --workers 2
python src/extract_mert_context.py --chart data/songs.csv --audio-dir audio --detections ../audio_job/highlight_context_1_100_detections.json --cache ../audio_job/mert_context_1_100_cache.parquet --model-cache ../.tools/hf_cache --threads 4
python src/preprocess_and_eda.py --mert-cache ../audio_job/mert_context_1_100_cache.parquet
```

모델을 이미 내려받은 환경에서는 MERT 명령에 `--offline`을 추가한다. 탐지 JSON과 MERT 캐시는 재개와 점검을 위한 로컬 작업 파일이다. 입력 음원·설정·하이라이트 위치가 같은 성공 행만 재사용하며, 기존 고정 비율 벡터 캐시와 혼용하지 않는다.

원본 31열은 보존하고, 새 시각·여섯 벡터·구간 RMS·추출 상태·이웃 결과를 `data/songs_analysis.parquet`에 연결한다. 진단 곡선은 `highlight_diagnostics` 한 열에서 읽고, 전체 설정은 파일 메타데이터에 둔다. 후속 인계 파일은 계속 하나의 Parquet이며 중간 CSV를 추가하지 않는다.
