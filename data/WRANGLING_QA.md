# 1–100위 librosa 특징 데이터 Wrangling QA 보고서
숭실대 AI데이터분석및실습 Final Tutorial — 김관호, 주재찬 팀  
작성 일시: 2026-11-04  
담당: 김관호 측 (팀원 에이전트 생성)

---
## 1. 개요 및 요약
| 항목 | 결과 | 판정 |
| :--- | :--- | :--- |
| 총 행 수 | 100행 (1–50위 50행 + 51–100위 50행) | ✅ 정상 |
| 총 컬럼 수 | 27개 (스키마 완전 일치) | ✅ 정상 |
| 순위 1~100 완전성 | 누락 0건, 중복 0건 | ✅ 정상 |
| melon_song_id 고유성 | 중복 0건 (100곡 고유) | ✅ 정상 |
| songs.csv 메타 대조 | 순위/곡명/가수 불일치 0건 | ✅ 일치 |
| 인코딩 손상 () | 0건 (UTF-8 정상) | ✅ 정상 |
| 결측치(NaN) / 무한값(Inf) | NaN 0건, Inf 0건 | ✅ 무결 |
| 물리적 범위 검증 | duration > 0, highlight 구간 적합 | ✅ 정상 |
| 통계적 극단값 (검토 후보) | 총 18건 (수정/삭제 없이 보존) | ⚠️ 검토 대상 |

## 2. 컬럼 스키마 정보 (총 27개)
1. **메타/식별자 (거리 계산 제외)**: `rank`, `title`, `artist`, `melon_song_id`, `audio_file`
2. **음향/시간 특징**: `duration_sec`, `tempo_bpm`, `rms_mean`, `rms_std`, `spectral_centroid_mean`, `spectral_bandwidth_mean`, `zcr_mean`
3. **하이라이트 지표**: `highlight_start_sec`, `highlight_energy`, `highlight_repeat`
4. **크로마 12음계**: `chroma_0` ~ `chroma_11` (C, C#, D, D#, E, F, F#, G, G#, A, A#, B)

## 3. 특징 해석 시 필수 유의사항
1. **`highlight_repeat` 해석**: 이 값은 구간 반복 **횟수(count)**가 아니며, 크로마 자기유사도 행렬 상에서 계산된 **평균 크로마 유사도 점수 (0.0 ~ 1.0)**입니다.
2. **`highlight_start_sec` 한계**: 크로마 자기유사도와 에너지 가중치를 결합해 알고리즘적으로 자동 추정한 시점이므로, 실제 청각적 후렴구(Chorus) 시작점과 일부 차이가 있을 수 있습니다.
3. **이상치 처리 방침**: 현재 단계에서는 왜곡을 방지하기 위해 임의 삭제, 평균 대체, 윈저화, BPM 보정을 하지 않고 전량 원본값 그대로 보존합니다.

## 4. 극단값(검토 후보) 상세 목록 (IQR 1.5 기준)
주재찬 측에서 EDA 및 스케일링/군집화 진행 시 참고할 수 있도록 기록합니다.

| 순위 | 곡 ID | 가수 | 곡명 | 컬럼 | 실제값 | 정상범위 [하한, 상한] |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 88 | 35739509 | 데이먼스 이어 (Damons year) | Mondegreen | `spectral_centroid_mean` | 841.314 | [882.713, 3010.812] |
| 40 | 8036156 | 검정치마 | EVERYTHING | `spectral_bandwidth_mean` | 1585.512 | [1588.414, 2988.477] |
| 47 | 34162394 | 너드커넥션 (Nerd Connection) | 조용히 완전히 영원히 | `spectral_bandwidth_mean` | 1568.108 | [1588.414, 2988.477] |
| 88 | 35739509 | 데이먼스 이어 (Damons year) | Mondegreen | `spectral_bandwidth_mean` | 1365.825 | [1588.414, 2988.477] |
| 63 | 31249401 | 데이먼스 이어 (Damons year) | josee! | `highlight_start_sec` | 39.463 | [-6.713, 35.904] |
| 34 | 31343875 | 백아 | 첫사랑 | `highlight_energy` | 0.182 | [0.192, 0.570] |
| 37 | 4848555 | 잔나비 | 사랑하긴 했었나요 스쳐가는 인연이었나요 짧지않은 우리 함께했던 시간들이 자꾸 내 마음을 가둬두네 | `highlight_energy` | 0.185 | [0.192, 0.570] |
| 67 | 36470970 | PATEKO (파테코), Kid Wine | 보고 싶어질 때면 | `highlight_energy` | 0.139 | [0.192, 0.570] |
| 96 | 3136472 | 10CM | 사랑은 은하수 다방에서 | `highlight_energy` | 0.180 | [0.192, 0.570] |
| 7 | 38635449 | 오반(OVAN) | Flower | `highlight_repeat` | 0.604 | [0.675, 0.926] |
| 63 | 31249401 | 데이먼스 이어 (Damons year) | josee! | `highlight_repeat` | 0.636 | [0.675, 0.926] |
| 59 | 31709523 | 볼빨간사춘기 | 나만, 봄 | `chroma_2` | 0.745 | [0.041, 0.708] |
| 49 | 600676382 | 하모 (hamo) | 아크라포빅 | `chroma_4` | 0.718 | [0.052, 0.710] |
| 27 | 31151836 | 숀 (SHAUN) | Way Back Home | `chroma_5` | 0.679 | [0.080, 0.669] |
| 49 | 600676382 | 하모 (hamo) | 아크라포빅 | `chroma_5` | 0.758 | [0.080, 0.669] |
| 63 | 31249401 | 데이먼스 이어 (Damons year) | josee! | `chroma_6` | 0.072 | [0.091, 0.711] |
| 21 | 31093710 | 볼빨간사춘기 | 여행 | `chroma_8` | 0.730 | [-0.007, 0.715] |
| 35 | 420424 | 델리스파이스 | 고백 | `chroma_11` | 0.702 | [0.015, 0.693] |

## 5. 생성 산출물 및 재현 방법
- **병합본**: `data/features_librosa_1_100_raw.csv` 및 `data/features_librosa_1_100.csv`
- **재실행 검증 코드**: `src/merge_and_validate_features.py`
- **재현 명령**: `python src/merge_and_validate_features.py`
