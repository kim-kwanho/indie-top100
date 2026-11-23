# 인디 Top100 유사성

숭실대 AI데이터분석및실습 Final Tutorial. 김관호, 주재찬.
상세 계획은 `plan.md`를 따른다. 사용자에게는 한국어로 답한다.

## 이번 작업

브랜치 `feat/librosa-1-50`에서 **1–50위만** librosa로 특징을 뽑는다.
51–100위 결과를 다시 계산하거나 수정하지 않고, MIDI, 산문, 배포는 하지 않는다.

차트는 `data/songs.csv`다. 열은 `rank,title,artist,album,melon_song_id`.
음원은 로컬 `audio/{melon_song_id}.wav`(또는 `.mp3`, `.flac`)만 읽는다.
1–50위 librosa 추출 스크립트는 순위 조각 정리로 제거했다. 결과는 `data/features_librosa_1_50.csv`.
곡 하나당 한 행이다. 의존성은 `requirements.txt`다.

하이라이트는 크로마 자기유사도와 에너지로 잡고, 그 구간과 주변 흐름을 행에 남긴다.
템포는 2배·절반으로 틀릴 수 있다. 조성은 추정값으로 둔다.
음원이 없는 순위는 건너뛰고, 끝에 빠진 순위를 출력한다.

## 저장소에 올리지 말 것

음원과 MIDI 원본은 커밋하지 않는다.
수치 특징 CSV만 저장소에 둔다.
