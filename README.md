# rl-team-project
Reinforcement Learning Team Project

## 프로젝트 목적

단일 장비에서 순서에 따라 달라지는 셋업 시간을 고려해 작업 순서를 정하고 총 가중 납기 지연을 줄이는 강화학습 프로젝트입니다. 공식 WTSDS 인스턴스는 최종 테스트에 사용합니다.

## 폴더 구조

| 경로 | 용도 |
| --- | --- |
| `src/` | 데이터 파서, 스케줄 평가 함수, 비교 알고리즘, 강화학습 환경 구현 |
| `scripts/` | 데이터 다운로드 및 실험 실행 스크립트 |
| `data/raw/wtsds/` | 압축을 푼 공식 WTSDS 원본 |
| `results/` | 생성된 실험 결과 |

## WTSDS 다운로드와 검증

저장소 루트에서 아래 명령을 실행합니다. Python 표준 라이브러리만 사용하며, 파일은 실행 위치와 관계없이 저장소의 `data/raw/wtsds/`에 저장됩니다.

```sh
python scripts/download_wtsds.py
```

다운로더는 공식 ZIP을 먼저 시도하고, 실패하면 제작자의 GitHub 저장소 ZIP에서 `wtsds/` 파일을 가져옵니다. 성공하면 사용한 URL을 출력합니다. [공식 배포 페이지](https://www.cicirello.org/datasets/wtsds/) · [공식 ZIP](https://www.cicirello.org/datasets/wtsds/wtsds-instances.zip) · [GitHub WTSDS 디렉터리](https://github.com/cicirello/scheduling-benchmarks/tree/master/wtsds) · [GitHub ZIP](https://codeload.github.com/cicirello/scheduling-benchmarks/zip/refs/heads/master)

초기 데이터 확보에 사용한 경로는 [공식 ZIP](https://www.cicirello.org/datasets/wtsds/wtsds-instances.zip)입니다.

다운로드와 별도로 로컬 파일만 검증할 수 있습니다.

```sh
python scripts/download_wtsds.py --verify-only
```

README와 라이선스 파일을 제외한 인스턴스 120개에서 각각 `Problem Size: 60`을 확인합니다. 대표 파일 `wt_sds_1.instance`에서는 처리 시간, 중요도, 납기, 셋업 시간 섹션과 각 작업의 `-1` 초기 셋업 행을 확인합니다.
