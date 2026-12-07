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

## 파서와 EDD 평가

`src.wtsds.load_instance(path)`는 원본 작업 ID `0`부터 `작업 수 - 1`까지를 배열 인덱스로 그대로 사용합니다. 셋업은 `setup[이전 작업][다음 작업]`이며, 원본의 `-1` 행은 `initial_setup[다음 작업]`에 저장합니다. 원본에 생략된 자기 자신으로의 셋업은 배열에서 0으로 채웁니다. 생성 조건 `Tau`, `R`, `Eta`는 각각 `tau`, `r`, `eta`에 보존합니다.

`src.simulator.evaluate_sequence(instance, sequence)`는 시각 0부터 작업 사이에 대기 없이 순서를 평가합니다. 셋업은 완료 시각에 반영합니다. 총 가중 납기 지연을 목적값으로 사용하며, 초기 셋업을 포함한 총 셋업 시간, makespan, 납기 초과 작업 수도 반환합니다.

저장소 루트에서 다음 명령을 실행하면 납기와 작업 ID 순으로 정렬한 작업별 평가가 `results/wt_sds_1_edd.csv`에 저장됩니다. CSV의 첫 작업은 직전 작업 ID가 `-1`이며, 작업 순번은 1부터 시작합니다.

```sh
python scripts/evaluate_edd.py data/raw/wtsds/wt_sds_1.instance results/wt_sds_1_edd.csv
python -m unittest discover -s tests -v
```

## 비교군 평가

- EDD는 납기가 가장 빠른 작업부터 선택합니다.
- SPT는 처리 시간이 가장 짧은 작업부터 선택합니다.
- Minimum Setup은 첫 작업에 초기 셋업을, 이후에는 직전 작업에서 후보로의 셋업을 사용해 가장 짧은 후보를 선택합니다.
- ATCS는 중요도 대비 처리 시간에 납기 여유 및 셋업 시간의 지수 페널티를 적용해 점수가 가장 높은 후보를 선택합니다. 매 선택에서 남은 후보의 평균 처리 시간과 현재 작업 상태에서 후보로의 평균 셋업 시간을 사용합니다. 평균 셋업 시간이 0이면 셋업 항은 1입니다.

동률은 작업 ID 오름차순으로 결정합니다. ATCS의 기본값 `k1=2.0`, `k2=2.0`은 실행 확인용이며 검증 세트에서 튜닝한 값이 아닙니다. 두 값은 각각 `--k1`, `--k2`로 지정할 수 있으며 양의 유한한 값이어야 합니다. 처리 시간이 0인 양의 중요도 작업은 ATCS에서 처리 시간이 양수인 작업보다 우선하고, 중요도가 0인 작업도 순서에 포함됩니다.

저장소 루트에서 다음 명령을 실행하면 네 방법의 공통 평가 지표와 ATCS 파라미터가 `results/wt_sds_1_baselines.csv`에 저장됩니다. 대표 인스턴스의 결과는 실행 확인용입니다.

```sh
python scripts/evaluate_baselines.py data/raw/wtsds/wt_sds_1.instance results/wt_sds_1_baselines.csv
```
