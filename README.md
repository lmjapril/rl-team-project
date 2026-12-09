# Reinforce_Learning_jimin

[lmjapril/rl-team-project](https://github.com/lmjapril/rl-team-project)를 기반으로 학습량,
상태 정보 확장, 학습률 감소, Double DQN의 추가 실험을 진행한 프로젝트입니다.
기반 저장소의 Git 이력과 기존 실험 설명을 유지합니다.

## 추가 실험 최종 결과

모든 체크포인트는 생성 검증 240개에서 선택한 뒤 고정하고, 공식 테스트 120개에서
평가했습니다. 아래 비용은 학습 시드 42·43·44의 평균 총 가중 납기 지연이며 낮을수록 좋습니다.

| 설정 | 공식 평균 비용 | 시드 간 모집단 표준편차 |
| --- | ---: | ---: |
| 8차원 DQN, lr=0.001 | 217,170.16 | 6,484.79 |
| 28차원 DQN, lr=0.001 | 213,710.50 | 1,543.25 |
| **28차원 DQN, lr=0.0003** | **210,489.41** | 4,303.09 |
| 28차원 Double DQN, lr=0.001 | 211,156.63 | 2,757.81 |
| Static Current | 205,098.77 | — |
| ATCS | 178,595.42 | — |

![추가 실험의 공식 테스트 성능 비교](reports/additional_experiments/official/figures/official_comparison.png)

- 학습량: 8차원 DQN에서 1,200·3,600·6,000에피소드까지 검증으로 선택한 모델은 같았으며,
  학습량 증가에 따른 공식 성능 개선은 나타나지 않았습니다.
- 상태 확장: 8→28차원에서 공식 비용이 1.59% 감소했습니다.
- 학습률 감소: 기존 28차원 DQN보다 1.51% 감소했습니다. 최초 8차원 DQN 대비 누적 감소는 3.08%입니다.
- Double DQN: 기존 28차원 DQN보다 1.20% 감소했습니다. 학습률은 0.001로 유지한 독립 실험입니다.

평균 비용이 가장 낮은 DQN도 Static Current보다 2.63%, ATCS보다 17.86% 높은 비용을
기록했습니다. 시드는 3개이며 오차 막대는 신뢰구간이 아닌 시드 간 표준편차입니다.

[추가 실험의 검증 표·그래프](reports/additional_experiments/validation/)와
[공식 테스트 전체 집계](reports/additional_experiments/official/summary.json),
[검증/공식 개선율 비교](reports/additional_experiments/official/experiment_effects.csv)를
저장소에 포함했습니다. [파일 목록과 SHA-256](reports/additional_experiments/index.json)으로
내보낸 결과를 확인할 수 있습니다. JSON의 서버 절대 경로는 저장소 상대 경로로 바꿨습니다.

원본 데이터와 전체 학습 체크포인트는 로컬 `data/`, `results/`에 보관하며 Git 추적에서
제외합니다. 완료된 로컬 결과를 새 경로에 다시 내보내려면 다음 명령을 사용합니다.

```bash
python scripts/export_additional_reports.py --output reports/additional_experiments_new
```

## 기반 실험과 실행 방법

순서 의존 셋업 시간을 고려해 단일 장비에서 작업 순서를 정하는 강화학습 프로젝트입니다. WTSDS 인스턴스마다 작업 60개를 처리하며, 셋업을 포함한 완료 시각을 기준으로 총 가중 납기 지연 $\sum_j w_j \max(C_j-d_j,0)$을 최소화합니다.

매 단계에서 남은 작업의 납기 긴급도, 셋업 선호도, 중요도/처리 시간 비율을 정규화한 뒤 가중합이 가장 높은 작업을 고릅니다. Static은 고정 가중치 ID를 쓰고, DQN은 현재 상태를 보고 다섯 가중치 ID 중 하나를 고릅니다. Current는 즉시 셋업을, Urgent는 즉시 셋업과 긴급한 다른 작업 최대 3개로의 평균 후속 셋업을 사용합니다.

핵심 질문은 가중치를 상태에 따라 고르는 정책이 고정 규칙보다 비용을 줄이는지, 작업 선택에서 발생하는 손실이 어디에서 오는지입니다. 핵심 기여는 **동일한 스케줄 상태에서 작업 선택 손실을 후보 제한과 후보 내 선택으로 나누는 평가 설계**입니다. 마지막 7개 정확 재배치는 후반부 순서 수정으로 전체 스케줄의 비용 격차를 얼마나 줄일 수 있는지 확인합니다.

| 데이터 | 인스턴스 수 | 용도 |
| --- | ---: | --- |
| 생성 학습 | 1,200 | DQN 학습 및 보상 스케일 산정 |
| 생성 검증 | 240 | ATCS 파라미터, Static 가중치, DQN 체크포인트 선택 |
| 공식 WTSDS 원본 | 120 | 설정을 확정한 후 A·B·C 최종 평가 |

생성 검증에서 ATCS의 25개 조합 중 `k1=8.0, k2=0.5`를 선택했습니다. 이 조합의 **검증** 평균 비용은 179,849.89입니다. Static은 Current에 ID 2, All과 Urgent에 ID 0을 사용했습니다. DQN은 각 시드·모드의 1,200에피소드 CPU 학습 중 200에피소드마다 탐색 없이 검증하고, 평균 비용이 가장 낮은 체크포인트를 선택했습니다. 동률이면 먼저 저장한 체크포인트를 사용했습니다.

| 학습 시드 | Current 선택 에피소드 | Urgent 선택 에피소드 |
| ---: | ---: | ---: |
| 42 | 400 | 600 |
| 43 | 1,000 | 1,000 |
| 44 | 1,000 | 800 |

## 공식 WTSDS 최종 평가

### A. 정책별 평균 총 가중 납기 지연

공식 120개에서 **ATCS의 평균 비용이 가장 낮았습니다**. DQN은 Current와 Urgent 모두 같은 모드의 Static보다 평균 비용이 높았으며, 시드별 비교에서도 같은 결과였습니다.

| 정책 | 평균 비용 | 학습 시드 간 모집단 표준편차 |
| --- | ---: | ---: |
| ATCS | 178,595.42 | — |
| Static Current | 205,098.77 | — |
| DQN Current | 224,710.60 | 10,839.39 |
| Static All | 241,224.33 | — |
| Random Weighted Current | 243,728.59 | — |
| Static Urgent | 250,769.92 | — |
| DQN Urgent | 295,561.74 | 9,936.46 |
| Random Weighted Urgent | 297,891.56 | — |
| Minimum Setup | 381,496.72 | — |
| SPT | 638,452.12 | — |
| EDD | 667,268.90 | — |

![공식 120개에서 정책별 평균 총 가중 납기 지연과 DQN 시드 간 편차](docs/figures/official-policy-costs.png)

DQN은 각 시드에서 공식 120개의 평균 비용을 먼저 구한 후 시드 42·43·44의 평균을 냈습니다. 오차 막대는 학습 시드 3개의 평균 비용 사이의 모집단 표준편차이며, 인스턴스별 비용의 편차와 구분됩니다. Random Weighted는 인스턴스마다 10회 반복한 비용을 먼저 평균했습니다.

### B. 공통 후반부 상태에서의 작업 선택 손실

공식 인스턴스마다 Static Current(ID 2)가 처음 53개를 배치한 상태를 고정했습니다. DQN 시드 42의 Current와 Urgent는 현재 시각, 직전 작업, 남은 7개 작업이 같은 상태에서 첫 작업을 선택했습니다. 첫 작업을 정한 다음에는 남은 순서를 정확히 최적화합니다.

후보 제한 손실은 해당 모드에서 다섯 가중치가 추천한 작업들로 첫 작업을 제한할 때의 최소 비용과 전체 7개를 허용할 때의 최소 비용 차이입니다. 후보 내 선택 손실은 DQN이 고른 첫 작업을 강제했을 때의 최소 비용과 추천 후보를 허용할 때의 최소 비용 차이입니다. 최적 첫 작업 포함률은 동률을 포함한 최적 첫 작업 중 하나라도 추천 후보에 들어 있는 상태의 비율입니다.

| 모드 | 평균 후보 제한 손실 | 평균 후보 내 선택 손실 | 평균 총손실 | 최적 첫 작업 포함률 |
| --- | ---: | ---: | ---: | ---: |
| Current | 27.94 | 279.01 | 306.95 | 89.17% (107/120) |
| Urgent | 45.03 | 335.91 | 380.93 | 84.17% (101/120) |

![Current와 Urgent의 평균 후보 제한 손실 및 후보 내 선택 손실 누적 막대](docs/figures/first-job-decision-loss.png)

총손실은 반올림 전 두 평균을 더해 표시했습니다. 두 모드 모두 평균 후보 내 선택 손실이 더 컸습니다. 이 집계의 적용 범위는 공통 후반부 상태 120개에서의 첫 결정 한 번이며, 60단계 전체 스케줄의 비용 격차는 A에서 별도로 비교합니다.

### C. 마지막 7개 정확 재배치

Static Current와 DQN Current(시드 42)가 **각자 만든 처음 53개 작업**을 고정하고, 해당 상태에서 마지막 7개의 순서를 정확히 최적화했습니다. 최적 비용이 기존과 같으면 기존 순서를 유지했습니다.

| 정책 | 재배치 전 평균 비용 | 재배치 후 평균 비용 | 평균 절대 감소량 | 개선 / 동률 |
| --- | ---: | ---: | ---: | ---: |
| Static Current | 205,098.77 | 204,054.76 | 1,044.01 | 110 / 10 |
| DQN Current (시드 42) | 215,321.10 | 212,907.85 | 2,413.25 | 115 / 5 |

![Static Current와 DQN Current 시드 42의 재배치 전후 평균 비용, 감소량 및 격차](docs/figures/exact-tail-repair.png)

평균 비용 격차(DQN − Static)는 **10,222.33에서 8,853.09로 1,369.24 감소**했습니다. 인스턴스별 효과는 달랐으며 격차가 오히려 커진 경우도 28개였습니다. 그림의 위쪽은 평균 전체 비용과 절대 감소량, 아래쪽의 0 기준 막대는 두 정책의 평균 비용 격차를 표시합니다.

### 결과 근거

실행 기록은 로컬의 `results/final_wtsds/20261207_seeds42_43_44/`에 있습니다. 설정과 체크포인트 선택은 `settings.json`, ATCS 검증 평균은 `atcs_validation/grid.csv`, A의 전체 평균과 짝지은 비교는 `official/A_baselines/means.csv`와 `paired.csv`, B와 C는 각각 `official/B_decision_regret/summary.json`과 `official/C_tail_repair/summary.json`을 사용했습니다. `verification.json`은 공식 원본 120개와 12개 조건에서 A 상세 3,960행, B·C 상세 각 240행을 확인하고 집계를 재계산해 통과한 기록입니다.

## Current 6,000에피소드 학습량 비교 — GPU 4

`configs/current_6000.json`의 설정으로 Current를 시드 42·43·44에서 각각
6,000에피소드 학습합니다. 시드는 GPU 한 장에서 순차 실행합니다. 모델, 보상,
학습률, 배치 크기 등 기존 설정을 유지하며 epsilon 감소도 기존의 36,000스텝을
유지합니다. 각 실행에서 1,200 / 3,600 / 6,000에피소드까지의 최저 검증 cost를
비교합니다. 동률이면 더 이른 체크포인트를 선택합니다.
이 비용은 각 예산까지의 누적 최솟값이므로 학습량이 늘어도 증가하지 않습니다.
실제 일반화 성능의 개선 여부는 설정을 확정한 뒤 공식 평가에서 확인합니다.

Linux에서 CUDA가 지원되는 PyTorch 환경을 사용하세요. 새 환경이 필요하면 다음과
같이 준비할 수 있습니다. 기존 기록과 PyTorch 버전을 맞춘 `2.10.0` CUDA 12.8
패키지를 사용합니다. ([공식 설치 명령](https://pytorch.org/get-started/previous-versions/#v2100))

```bash
cd /mnt/nvme2/jimin/Reinforce_Learning/rl-team-project
python -m venv .venv-gpu
source .venv-gpu/bin/activate
python -m pip install -r requirements-gpu.txt
```

이미 CUDA PyTorch가 설치된 환경이라면 그 환경을 활성화해도 됩니다. 아래 명령은
각각 독립적으로 실행할 수 있습니다. `--check-only`와 `--prepare-only`는 학습하지 않습니다.

```bash
# GPU 4 선택 및 작은 CUDA 행렬 연산 확인
bash scripts/run_current_6000.sh --check-only

# 공식 원본 다운로드, 검증 240개·학습 1,200개 생성 및 중복 확인
bash scripts/run_current_6000.sh --prepare-only

# 데이터가 없으면 준비한 뒤 본 실험 실행
bash scripts/run_current_6000.sh
```

`--gpu 4`가 기본값이며, `nvidia-smi`의 GPU 번호를 UUID로 변환해
`CUDA_VISIBLE_DEVICES`에 지정합니다. 따라서 프로그램 내부의 `cuda:0`은 물리 GPU 4를
가리킵니다. CUDA 접근이 실패하면 중단합니다. 신경망과 배치 연산은 GPU에서,
스케줄링 환경과 데이터 처리는 CPU에서 수행하므로 GPU 사용률은 낮을 수 있습니다.

기본 출력은 `results/dqn/current_6000_gpu4/`입니다. 기존 출력 폴더가 있으면
덮어쓰지 않고 중단하므로 재실험에는 새 `--output`을 지정하세요.

```bash
bash scripts/run_current_6000.sh --output results/dqn/current_6000_gpu4_run2
```

각 `seed_42/`, `seed_43/`, `seed_44/`에 에피소드별 `training.csv`,
200에피소드 간격 체크포인트, 검증 상세 CSV, 최적 선택 `selected.json`을 저장합니다.
`experiment.json`에는 설정, GPU, PyTorch 버전, 데이터 지문, 검증에서 선택한 ATCS
파라미터를 기록합니다. GPU와 Windows CPU의 수치 연산은 달라질 수 있으므로 학습량의
효과는 같은 GPU 실행 안의 세 예산으로 비교합니다.

완료 시 `comparison/validation/`에 다음 파일을 생성합니다.

| 파일 | 내용 |
| --- | --- |
| `budget_summary.csv` | 학습량별 평균 cost, 시드 간 표준편차, 1,200 대비 감소율, Static·ATCS 비용 |
| `budget_details.csv` | 학습량·시드별 선택 에피소드와 검증 비용 |
| `evaluation_details.csv` | 인스턴스별 비용과 작업 순서 |
| `selection.json` | 검증으로 선택한 체크포인트 경로와 SHA-256 |

검증 요약만 다시 만들거나, 검증에서 변경을 확정한 뒤 공식 120개를 평가하려면:

```bash
python scripts/evaluate_learning_budget.py --run results/dqn/current_6000_gpu4
python scripts/evaluate_learning_budget.py --run results/dqn/current_6000_gpu4 --split raw
```

공식 평가는 기본적으로 CPU에서 추론하며 결과를 `comparison/raw/`에 저장합니다.
체크포인트와 ATCS 파라미터 선택에는 항상 생성 검증 240개만 사용합니다.
아래의 기존 `evaluate_final_wtsds.py` 절차는 원래의 CPU 1,200에피소드 실험 전용입니다.

학습량별 비용과 GitHub 기존 CPU 기록을 그래프로 비교하려면 학습 완료 후 실행합니다.

```bash
python scripts/plot_learning_budget.py --run results/dqn/current_6000_gpu4
```

`comparison/validation/figures/`에 비교 그래프 `learning_budget_comparison`과 전체 검증
곡선 `validation_learning_curve`를 PNG·SVG·PDF로 저장하고, 그래프의 원자료 CSV도
함께 기록합니다. 왼쪽 패널은 시드 42·43·44의 평균과 시드 간 표준편차로 해당 시점
모델 및 누적 최적 모델을 비교합니다. 오른쪽은 기록을 확인할 수 있는 시드 42의
GitHub CPU 검증 비용만 같은 시드의 GPU 결과와 비교합니다. 공식 120개 결과는
포함하지 않으며, CPU/GPU와 PyTorch 버전도 달라 학습량 증가만의 효과로 해석하지 않습니다.

## 정성적 결과: 스케줄·행동·후반부 결정 분석

완료된 한 시드의 체크포인트에서 학습 없이 실제 추론 결과를 내보냅니다.
기본값은 시드 42, 생성 검증 240개, 1,200과 6,000에피소드까지의 최적 모델입니다.
해당 시드만 완료되었다면 다른 시드의 학습 중에도 CPU에서 실행할 수 있습니다.

```bash
python -m pip install -r requirements-report.txt
python scripts/export_qualitative.py --run results/dqn/current_6000_gpu4
```

`qualitative/validation_seed42_best/index.html` 보고서와 PNG·SVG 그림, 근거 CSV를 생성합니다.
기본 경로는 위 실행 디렉터리 아래입니다. 이미 존재하는 출력은 덮어쓰지 않으며,
재생성 시 `--output`으로 새 경로를 지정하세요.

| 결과물 | 보여주는 내용 |
| --- | --- |
| `schedule.png`, `.svg` | ATCS·Static·DQN의 셋업/처리 구간, 지각 작업, 누적 지각 비용 |
| `actions.png`, `.svg` | 실제 가중치 선택 ID와 해당 정책 경로에서 관측한 납기 긴급도 |
| `suffix_decision.png`, `.svg` | 동일한 Static Current 후반부 상태에서 첫 작업 선택의 조건부 손실 |
| `schedule.csv`, `metrics.csv` | 작업별 시작·완료·납기·셋업·지각 비용과 정책별 집계 |
| `decisions.csv`, `action_usage.csv` | 8개 관측값, Q값, 선택 ID, ID별 추천 작업과 사용 빈도 |
| `suffix_jobs.csv`, `suffix_choices.csv` | 첫 작업 강제 후 정확 비용 및 후보 제한/후보 내 선택 손실 |

사례는 마지막 예산의 DQN 비용에서 ATCS 비용을 뺀 값을 정렬해 최소·하위 중앙값·최대에서
각각 선택합니다. 동률은 인스턴스 ID로 결정합니다. `case_ranking.csv`에 전체 순위와 비용을
기록하므로 유리한 사례만 선택하지 않습니다. 이 세 사례는 평균적인 성능을 추정하는 표본이
아니며, 사례별 차이를 설명하는 용도입니다. `--reference static_current`로 비교 기준을
바꾸거나 `--instance-ids 1 80 160`처럼 사례를 직접 지정할 수 있습니다.

`manifest.json`에는 데이터 지문, 시드, 모델 선택 기준과 체크포인트 경로·SHA-256를 기록합니다.
가중치 ID가 달라도 같은 작업을 추천할 수 있으므로 `decisions.csv`의 실제 추천 작업도
확인하세요. Q값과 가중치 선택은 관측된 행동이며 모델의 내부 추론 원인을 증명하지 않습니다.

여러 학습 예산이 같은 체크포인트를 선택하면 동일한 그림과 스케줄이 나오는 것이 정상이며
보고서에 이를 명시합니다. 최적 모델 선택과 별도로, 각 시점 자체의 체크포인트를 비교하려면:

```bash
python scripts/export_qualitative.py --checkpoint-choice endpoint
```

기본 추론은 CPU입니다. 검증 사례의 재실행 결과를 원래 저장된 작업 순서와 비용에 대조하며,
장치 차이로 달라지면 중단합니다. 원래의 GPU 4에서 추론하려면 `--gpu 4`를 사용하세요.
공식 120개는 설정을 확정한 후 `--split raw`로 분석할 수 있으며, 모델 선택은 계속 생성
검증 데이터만 사용합니다. 이 출력은 WTSDS 합성 벤치마크의 사례 분석이며 산업 현장 적용
실험이 아닙니다. 정확 풀이의 최적성은 고정된 앞부분 이후 최대 7개 작업에만 적용됩니다.

## Current 입력 정보 보강 실험 — 8개 vs 28개 상태

`configs/current_observation_3600.json`으로 입력 정보의 효과를 비교합니다. Current,
시드 42·43·44, 3,600에피소드, 검증 200에피소드 간격으로 고정합니다. 행동 5개,
보상, 학습률 0.001, 은닉층 64/64 등 기존 설정을 유지합니다.

- `summary`: 기존 요약 상태 8개.
- `recommended`: 기존 8개에 가중치 ID 0~4가 각각 추천한 작업의 4개 특징을 추가한 상태 28개.

각 추천 작업의 특징은 아래 순서로 붙습니다. 같은 작업을 여러 ID가 추천하면 그
특징 블록도 반복합니다. 작업 ID 자체나 최적해, 실제 미래 완료 시각은 입력하지 않습니다.

| 추가 특징 | 정규화 분모 |
| --- | --- |
| 처리 시간 | 에피소드 초기 전체 작업의 평균 처리 시간 |
| 중요도 | 에피소드 초기 전체 작업의 최대 중요도 |
| 현재 선택 시 납기 여유 | 에피소드 초기 전체 작업의 총 처리 시간 |
| 직전 작업에서의 즉시 셋업 시간 | 에피소드 초기 전체 작업의 평균 처리 시간 |

분모가 0이면 1을 사용합니다. 기존 8개 관측은 그대로 유지하며 종료 상태는 첫
시각 특징을 제외한 값이 모두 0입니다. 입력층이 커지므로 총 파라미터 수는
5,061개에서 6,341개로 늘어나며, 이 차이는 `experiment.json`에 기록합니다.

기본 비교군은 `results/dqn/current_6000_gpu4/`에서 **3,600에피소드 이내의 검증
최적 모델**을 선택해 재사용합니다. 원본의 데이터 지문, GPU UUID, PyTorch 버전,
하이퍼파라미터, 검증 기준과 체크포인트 해시를 확인합니다. 이후 6,000에피소드까지의
결과로 비교군을 선택하지 않습니다. 원본 결과 폴더는 재집계·추론에 필요하므로 보관하세요.

```bash
cd /mnt/nvme2/jimin/Reinforce_Learning/rl-team-project

# 데이터와 기존 비교군 검증, 예정 실행 목록만 출력. 학습하지 않음.
PYTHON_BIN=/usr/anaconda3/bin/python bash scripts/run_observation_experiment.sh --plan-only

# 본 실험: 기존 8개 상태 비교군 재사용, 28개 상태만 시드별 3회 새로 학습
PYTHON_BIN=/usr/anaconda3/bin/python bash scripts/run_observation_experiment.sh
```

GPU 4를 기본으로 사용하며 시드는 순차 실행합니다. `--check-only`로 GPU 연산만,
`--prepare-only`로 데이터 준비만 할 수 있습니다. 비교군의 장비나 PyTorch 환경이
현재와 다르거나 원본 결과가 없다면 `--fresh-baseline`으로 8개·28개 상태를 모두
새로 학습하세요. 이 옵션은 총 6회의 학습을 실행합니다.

```bash
PYTHON_BIN=/usr/anaconda3/bin/python bash scripts/run_observation_experiment.sh \
  --fresh-baseline --output results/dqn/current_observation_3600_gpu4_fresh
```

기본 출력은 `results/dqn/current_observation_3600_gpu4/`입니다. 기존 출력이 있으면
덮어쓰지 않으므로 재실험 시 새 `--output`을 지정합니다. 새 모델은
`recommended/seed_42/` 등의 하위 폴더에 저장됩니다. 학습 완료 시 검증 집계를 생성합니다.

| `comparison/validation/` 파일 | 내용 |
| --- | --- |
| `summary.json` | 두 입력 방식의 평균 비용, 감소율, Static·ATCS 기준선 |
| `means.csv`, `per_seed.csv` | 방식별·시드별 평균 비용, 시드 간 편차와 승·무·패 |
| `paired_instances.csv` | 같은 시드·같은 인스턴스의 비용 차이 |
| `paired_averaged.csv` | 시드를 먼저 평균한 인스턴스별 비용 차이 |
| `evaluation_details.csv` | 각 인스턴스의 전체 작업 순서와 평가 지표 |
| `selection.json` | 생성 검증에서 선택한 모델과 체크포인트 해시 |

`recommended_minus_summary`가 음수, `reduction_pct`가 양수이면 비용이 감소한
것입니다. 기존 동일 조건 비교군 평균은 216,429.17입니다. 공식 원본의 수치와
검증 수치를 섞어 비교하지 않습니다. 기존 8개 입력 체크포인트도 계속 읽을 수 있습니다.

```bash
# 검증 집계 재생성
python scripts/evaluate_observation.py --run results/dqn/current_observation_3600_gpu4

# 완료된 한 시드의 정성적 보고서: DQN 28개 상태 − DQN 8개 상태로 사례 선정
python scripts/export_qualitative.py --run results/dqn/current_observation_3600_gpu4 \
  --seed 42 --reference summary

# 설정 확정 후 공식 120개 최종 평가 (학습 없이 CPU 추론)
python scripts/evaluate_observation.py --run results/dqn/current_observation_3600_gpu4 --split raw
```

검증 결과를 확인하고 시드별 비교·학습 곡선·조건별 효과 그래프를 생성하려면:

```bash
python scripts/analyze_observation.py --run results/dqn/current_observation_3600_gpu4
```

`analysis/`에 PNG·SVG·PDF 그림과 `analysis.json`, 조건별 비용 비교 CSV를 저장합니다.
분석은 검증 기록과 저장된 작업 순서를 재확인하며 새 학습이나 공식 평가를 실행하지 않습니다.

## 28개 상태에서 학습률과 Double DQN을 각각 비교

두 실험은 서로 독립적이며 한 번에 한 설정만 바꿉니다. 둘 다 Current, 상태 28개,
행동 5개, GPU 4, 시드 42·43·44, 각 3,600에피소드와 검증 간격 200을 유지합니다.

| 실험 | 알고리즘 | 학습률 | 비교군 |
| --- | --- | ---: | --- |
| 기존 결과 재사용 | DQN | 0.001 | 기존 28개 상태, 평균 검증 비용 213,083.16 |
| **1순위: 학습률 감소** | DQN | **0.0003** | 기존 DQN 0.001 |
| **2순위: Double DQN** | **Double DQN** | 0.001 | 기존 DQN 0.001 |

1순위부터 실행하세요. 이 명령은 학습률 실험만 실행하며 Double DQN은 시작하지 않습니다.

```bash
cd /mnt/nvme2/jimin/Reinforce_Learning/rl-team-project
PYTHON_BIN=/usr/anaconda3/bin/python bash scripts/run_learning_rate_experiment.sh
```

2순위는 나중에 별도 명령으로 실행합니다. 학습률은 0.001을 유지하므로 학습률 감소의
효과와 섞이지 않습니다. 1순위에서 얻은 모델을 초기값으로 사용하지 않고 새로 학습합니다.

```bash
PYTHON_BIN=/usr/anaconda3/bin/python bash scripts/run_double_dqn_experiment.sh
```

설정은 각각 `configs/current_low_lr_3600.json`, `configs/current_double_dqn_3600.json`입니다.
기존 `current_observation_3600_gpu4/recommended/`의 세 시드 결과를 비교군으로 고정하고
선택된 체크포인트 해시, 입력 차원, 알고리즘, 학습률, 데이터 지문과 실행 환경을 확인합니다.
기존 기록에서 알고리즘 필드가 없는 체크포인트는 원래의 DQN으로 해석합니다.

각 명령에 `--plan-only`를 붙이면 데이터와 비교군을 검증하고 실행 계획만 출력합니다.
`--check-only`는 GPU 연산만 확인합니다. 기본 실행은 각 실험당 **새 학습 3회**이며
시드는 GPU 한 장에서 순차 실행합니다. 기존 결과는 보관하세요. 장비나 PyTorch 환경을
변경한 경우 `--fresh-baseline`으로 비교군까지 새로 학습할 수 있으며 이때는 각 실험당 6회입니다.

| 실험 | 기본 출력 폴더 (`results/dqn/` 아래) |
| --- | --- |
| 학습률 감소 | `current_low_lr_3600_gpu4/` |
| Double DQN | `current_double_dqn_3600_gpu4/` |

이미 있는 출력은 덮어쓰지 않으므로 재실험에는 `--output`으로 새 경로를 지정하세요.
새 모델은 각각 `low_lr/seed_42/` 또는 `double_dqn/seed_42/` 형태로 저장합니다.
완료 후 다음 결과가 생성됩니다.

- `comparison/validation/summary.json`: 기존 대비 평균 비용 감소율과 Static·ATCS 기준선.
- `means.csv`, `per_seed.csv`, `paired_averaged.csv`: 방식별·시드별·인스턴스별 비교.
- `analysis/training_comparison.*`, `training_learning_curves.*`, `training_condition_effects.*`:
  비용 비교, 학습 곡선, 조건별 효과의 PNG·SVG·PDF (Matplotlib 설치 시 자동 생성).

Double DQN은 다음 상태의 행동을 온라인 네트워크의 argmax로 선택하고, 해당 행동의
가치를 타깃 네트워크에서 읽습니다. 기존 DQN은 타깃 네트워크의 최댓값을 사용합니다.
종료 전이는 두 방법 모두 부트스트랩하지 않습니다. 보상, 할인율, 탐색, 리플레이,
타깃 갱신 주기, 네트워크 크기는 유지합니다.

학습이 끝난 뒤 수동 재집계·그림 생성·정성적 보고서도 실행할 수 있습니다.

```bash
python scripts/evaluate_observation.py --run results/dqn/current_low_lr_3600_gpu4
python scripts/analyze_observation.py --run results/dqn/current_low_lr_3600_gpu4
python scripts/export_qualitative.py --run results/dqn/current_low_lr_3600_gpu4 \
  --seed 42 --reference baseline
```

Double DQN 결과에는 위 `--run` 경로를 `results/dqn/current_double_dqn_3600_gpu4`로
바꾸면 됩니다. 공식 120개 평가는 자동 실행하지 않으며, 설정을 확정한 뒤 평가 명령에
`--split raw`를 붙여 실행합니다.

## 추가 네 실험을 공식 테스트 120개에서 일괄 평가

완료된 GPU 4 실험들의 검증 선택을 고정하고, 아래 명령 하나로 공식 테스트를 평가합니다.
기존 학습 결과가 있는 환경에서 실행하세요.

```bash
cd /mnt/nvme2/jimin/Reinforce_Learning/rl-team-project
PYTHON_BIN=/usr/anaconda3/bin/python bash scripts/run_additional_official.sh
```

기본 추론 장치는 **물리 GPU 4**입니다. 다음을 모두 포함하며 새 학습은 수행하지 않습니다.

- 8차원 DQN, 28차원 DQN, 28차원 DQN `lr=0.0003`, 28차원 Double DQN `lr=0.001`의
  시드 42·43·44: 각 3,600에피소드 이내에서 검증으로 선택한 모델 12개.
- 1번 실험의 8차원 DQN: 1,200·3,600·6,000에피소드 **정확한 시점 모델**과
  각 학습량 이내에서 **검증으로 선택한 최적 모델**. 중복 체크포인트는 한 번만 평가합니다.
- Static Current와 ATCS: 같은 공식 120개에서 평가. ATCS의 `k1=8`, `k2=0.5`는
  기존 검증 선택을 그대로 사용합니다.

현재 저장된 결과에서는 **고유 체크포인트 21개**를 평가합니다. 데이터 중복·지문,
검증 작업 순서와 비용, 이전에 보고한 선택 기록, 모델의 상태 차원·알고리즘·학습률을
확인한 뒤 `manifest.json`을 저장하고 공식 추론을 시작합니다. 공식 비용으로 모델을
다시 선택하지 않습니다.

공식 추론 없이 준비 상태만 확인하려면 다음을 실행합니다. 결과 파일은 생성하지 않습니다.

```bash
PYTHON_BIN=/usr/anaconda3/bin/python bash scripts/run_additional_official.sh --plan-only
```

결과는 기본적으로 `results/dqn/additional_official_gpu4/`에 저장합니다.

| 파일 | 내용 |
| --- | --- |
| `manifest.json` | 평가 전에 고정한 데이터 지문, 체크포인트 해시, 선택 에피소드, 실행 장치 |
| `summary.json`, `means.csv` | 네 모델 설정과 Static Current·ATCS의 공식 평균 비용, 시드 간 표준편차 |
| `per_seed.csv` | 네 모델 설정의 시드별 공식 비용과 선택 에피소드 |
| `experiment_effects.csv` | 상태 확장·학습률 감소·Double DQN의 검증/공식 개선율, 공식 승·무·패 |
| `learning_budget.csv` | 1,200·3,600·6,000에피소드의 정확한 시점/검증 최적 모델 성능 |
| `paired_instances.csv`, `condition_effects.csv` | 문제별 짝지은 비교와 τ·R·η별 개선율 |
| `evaluation_details.csv`, `models/*.csv` | 모든 공식 작업 순서와 비용·셋업·완료 시간·지연 작업 수 |
| `figures/official_comparison.*` | 네 모델과 두 기준선 비교 (PNG·SVG·PDF) |
| `figures/official_learning_budget.*` | 1번 실험의 공식 테스트 성능 변화 |
| `figures/validation_vs_official_effects.*` | 검증에서 보인 개선이 공식 테스트에서도 나타나는지 비교 |

표준편차는 세 학습 시드의 평균 비용 간 모집단 표준편차이며 신뢰구간이 아닙니다.
결정적 기준선에는 시드 표준편차를 표시하지 않습니다. 문제별 승·패는 세 시드의 비용을
먼저 평균한 뒤 비교합니다. 검증 비용과 공식 비용은 서로 다른 데이터이므로 각각의
동일 데이터 내 비교군에 대한 개선율을 보고합니다.

이미 있는 출력 폴더는 덮어쓰지 않습니다. 다시 실행하려면 `--output`으로 새 경로를
지정하세요. `--cpu`는 CPU 추론을 사용하고, `--gpu N`은 평가 GPU를 바꿉니다.
이 옵션들은 기존 GPU 4 학습 모델을 그대로 사용합니다. CSV/JSON은 Matplotlib 없이도
생성되며 그림만 나중에 만들 수 있습니다.

```bash
python scripts/plot_additional_official.py --run results/dqn/additional_official_gpu4
```

## 기존 CPU 공식 평가 재현

평가 및 데이터 준비 스크립트는 저장소에 있습니다. 공식 원본, 생성 데이터, 체크포인트 및 평가 출력은 Git에서 제외되므로 새 clone에서 아래 순서로 준비합니다. 기존 결과를 재현할 때는 같은 CPU 환경을 사용하세요. 기록된 학습 환경은 Windows와 PyTorch `2.10.0+cpu`이며, 학습 및 평가에서 PyTorch CPU 스레드 1개를 사용했습니다.

저장소 루트에서 CPU PyTorch가 설치된 환경을 활성화하고 PowerShell에서 실행합니다. 아래의 `python`은 해당 환경의 실행 파일 경로로 바꿀 수 있습니다.

```powershell
$python = 'python'
& $python scripts/download_wtsds.py
& $python scripts/download_wtsds.py --verify-only
& $python scripts/generate_validation.py --seed 20261207
& $python scripts/generate_training.py --seed 20261208
& $python scripts/generate_training.py --verify-only
& $python scripts/evaluate_static.py data/validation/wtsds results/wtsds_static_validation.csv
```

각 학습 실행은 검증 비용으로 체크포인트를 선택해 `selected.json`을 기록합니다. 기존 실행을 재사용하는 경우 각 시드·모드의 디렉터리에 완료된 `training.csv`, `selected.json`, 선택된 체크포인트와 그 검증 CSV가 필요합니다. `prepare`는 이 경로를 저장소 루트 기준으로 읽으며 학습 로그, 체크포인트 메타데이터, 검증 점수를 확인합니다.

```powershell
foreach ($seed in 42,43,44) {
    foreach ($mode in 'current','urgent') {
        $checkpointRun = "results/dqn/cpu_seed${seed}/full_${mode}"
        if (!(Test-Path $checkpointRun)) {
            & $python scripts/train_dqn.py --mode $mode --seed $seed --episodes 1200 --output $checkpointRun
            if ($LASTEXITCODE -ne 0) { throw "Training failed for $seed $mode" }
        }
    }
}
$run = 'results/final_wtsds/reproduction'
& $python scripts/evaluate_final_wtsds.py prepare --output $run
if ($LASTEXITCODE -ne 0) { throw 'Validation preparation failed' }
& $python scripts/evaluate_final_wtsds.py official --settings "$run/settings.json" --output "$run/official"
if ($LASTEXITCODE -ne 0) { throw 'Official evaluation failed' }
& $python -m unittest discover -s tests -v
```

`prepare`는 생성 검증에서 ATCS를 탐색하고 체크포인트를 검증한 뒤, 데이터 지문과 체크포인트 경로·SHA-256를 포함한 `settings.json`을 생성합니다. Static 가중치 ID는 검증 선택값이 평가 코드에 고정되어 있습니다. `official`은 설정에 기록된 원본 데이터 지문과 체크포인트 해시를 확인한 후 공식 평가 결과를 저장합니다. 같은 설정과 입력을 보관했다면 새 `--output`으로 `official`부터 재현할 수 있습니다. 두 명령의 출력 디렉터리는 실행 전에 존재하지 않는 경로여야 합니다.

## 생성 검증에서의 작업 선택 손실 분석

저장소 루트에서 아래 PowerShell 명령을 실행합니다. 생성 검증 240개를 인스턴스 ID로 정렬하고, 샘플 시드 42로 Tau/R/Eta 12개 조건에서 각각 2개씩 뽑습니다. Static Current 가중치 ID 2로 53개 작업을 처리한 뒤, 남은 7개 작업의 같은 상태와 관측을 두 모드에 사용합니다. 기본 체크포인트는 시드 42의 Current 400에피소드와 Urgent 600에피소드이며 CPU에서 탐색 없이 평가합니다.

```powershell
python scripts/analyze_decision_regret.py
python -m unittest discover -s tests -v
```

잔여 비용은 현재 시각과 직전 작업에서 이어지는 잔여 작업의 가중 납기 지연 합입니다. 최대 7개까지 모든 순열을 열거하며, 아래의 세 비용 모두 첫 작업 다음에는 최적 잔여 순서를 허용합니다. 동률인 최적 첫 작업은 모두 포함률에 반영하고, 출력하는 대표 순서는 작업 ID 사전순으로 정합니다.

| 비용 | 허용하는 첫 작업 |
| --- | --- |
| `C_all` | 남은 모든 작업 |
| `C_menu` | 해당 모드에서 가중치 ID 0~4가 같은 상태에 추천한 고유 작업 |
| `C_chosen` | DQN이 선택한 가중치 ID가 추천한 작업 |

후보 제한 손실은 `C_menu - C_all`, 후보 내 선택 손실은 `C_chosen - C_menu`, 첫 작업 선택의 총손실은 `C_chosen - C_all`입니다.

`results/decision_regret/details.csv`에 인스턴스·모드별 공통 상태, 추천 작업, DQN 선택과 비용을 기록합니다. `paired.csv`는 인스턴스별 최적 첫 작업 포함 여부와 후보 제한 손실 차이(Urgent − Current)를 담습니다. `summary.json`에는 샘플 시드와 인스턴스 ID, 체크포인트, 손실 평균·중앙값·0 비율, 고유 추천 작업 수 분포가 있습니다. 지표의 적용 범위는 생성 검증 세트에서 Static Current가 만든 공통 후반부 상태입니다.

## 생성 검증에서의 마지막 7개 작업 정확 재배치

Static Current(가중치 ID 2)와 DQN Current(시드 42, 400에피소드, CPU에서 탐색 없이 실행)가 각자 생성한 처음 53개 작업을 고정합니다. 53번째 작업의 완료 시각과 작업 ID에서 시작해 마지막 7개의 최적 순서를 찾습니다. 비용이 같으면 기존 순서를 유지합니다. 비용 감소량은 이 재배치로 만회한 전체 스케줄 비용입니다.

저장소 루트에서 아래 PowerShell 명령을 실행합니다. 예비 실행은 작업 선택 손실 분석에 저장된 샘플 시드 42의 인스턴스 ID를 재사용합니다. `--validation`과 `--checkpoint`로 입력 경로를 지정할 수 있습니다.

```powershell
$tailPython = 'python'
$tailIds = (Get-Content results/decision_regret/summary.json -Raw | ConvertFrom-Json).selected_instance_ids
& $tailPython scripts/evaluate_tail_repair.py --output results/exact_tail_repair/sample_seed42 --instance-ids $tailIds
& $tailPython scripts/evaluate_tail_repair.py --output results/exact_tail_repair/full_validation
& $tailPython -m unittest discover -s tests -v
```

각 결과 디렉터리의 `details.csv`는 인스턴스·정책별 원래 순서와 재배치 결과를 담습니다. `paired.csv`는 각 인스턴스의 재배치 전후 DQN − Static 비용 격차와 변화량(후 − 전)을 담습니다. `summary.json`에는 정책별 평균 비용, 개선·동률·악화 건수, CPU 시간 중앙값 및 평균 격차가 있습니다.

시간은 인스턴스별 프로세스 CPU 밀리초입니다. 원래 순서 생성 시간에는 DQN 환경 스텝과 추론을 포함합니다. 추가 재배치 시간은 앞부분 상태와 비용 추출, 정확 풀이, 개선 시 전체 순서 연결 및 공통 평가를 포함합니다. 동률이면 기존 평가를 재사용합니다. 모델 로딩, 원래 순서의 공통 평가, 재배치 검증, 집계, 파일 입출력은 측정 범위에서 제외합니다. 이번 Windows 실행에서 관측한 CPU 시간 단위는 15.625ms입니다.

## 폴더 구조

| 경로 | 용도 |
| --- | --- |
| `src/` | 데이터 파서, 스케줄 평가 함수, 비교 알고리즘, 강화학습 환경 구현 |
| `scripts/` | 데이터 다운로드 및 실험 실행 스크립트 |
| `data/raw/wtsds/` | 압축을 푼 공식 WTSDS 원본 |
| `data/validation/wtsds/` | 생성한 검증 인스턴스 240개 |
| `data/train/wtsds/` | 생성한 학습 인스턴스 1,200개 |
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

## 고정 가중치 규칙과 검증 세트

세 규칙은 남은 후보끼리 납기 여유의 반대값, 즉시 셋업 비용, 중요도/처리 시간 비율을 min-max 정규화합니다. Static Current는 즉시 셋업을 사용합니다. Static All은 다음 셋업을 모든 다른 후보에 대해, Static Urgent는 현재 납기 여유 순으로 가장 긴급한 다른 후보 최대 3개에 대해 평균 냅니다. All과 Urgent는 정규화한 즉시·후속 셋업 선호도를 각각 0.5로 섞습니다. 동률은 작업 ID로 결정하고, 특징값이 모두 같으면 해당 특징은 모든 후보에 같은 점수를 줍니다.

공식 원본 120개에서 처리 시간 범위는 50~150입니다. 파서가 허용하는 처리 시간 0의 경우, 중요도도 0이면 비율을 0으로 처리합니다. 중요도가 양수이면 무한대 비율로 취급해 해당 후보의 정규화 점수를 1, 유한한 비율의 점수를 0으로 둡니다. 모든 후보의 비율이 동일하면 공통 점수를 적용합니다.

**생성 근거.** 제작자의 2009년 논문 3절에 따라 처리 시간은 50~150, 중요도는 0~10, 셋업은 0~`2 × 100 × Eta`에서 균등 추출합니다. 목표 납기 중심값을 `D = (1 - Tau) × C_max`로 두고, 확률 `Tau`로 `[D × (1 - R), D]`에서, 나머지는 `[D, D + (C_max - D) × R]`에서 납기를 균등 추출합니다. 목표 makespan은 원본 헤더에 맞춰 `60 × (100 + 0.3 × 100 × Eta)`를 사용합니다. 원본 헤더에서 두 셋업 수준의 `C_max`는 6450과 7350입니다. [공식 배포 페이지](https://www.cicirello.org/datasets/wtsds/) · [제작자 논문](https://www.cicirello.org/publications/ApplicationsOfSoftComputing.pdf#page=4)

**프로젝트 설정.** Python 표준 라이브러리 난수 생성기에 시드 `20261207`을 사용합니다. 납기는 각 범위에 포함되는 정수에서 균등 추출하고, 초기 셋업과 작업 간 셋업은 같은 범위에서 별도로 뽑습니다. Java 생성기의 난수열과 끝점 처리 일치 여부는 미확인입니다. `Tau={0.3,0.6,0.9}`, `R={0.25,0.75}`, `Eta={0.25,0.75}`의 12개 조합마다 작업 60개짜리 문제를 20개씩 생성합니다. 작업 벡터, 초기 셋업, 작업 간 셋업을 비교해 검증 세트 내부와 공식 원본 간 중복을 검사합니다.

저장소 루트에서 실행합니다. 단일 인스턴스 모드는 가중치 ID 0으로 실행만 확인합니다. 검증 세트 평가에서는 다섯 가중치를 모두 사용하며, 방법별 평균 비용이 같은 경우 작은 ID를 선택합니다.

```sh
python scripts/generate_validation.py --seed 20261207
python scripts/evaluate_static.py data/validation/wtsds results/wtsds_static_validation.csv
python scripts/evaluate_static.py data/raw/wtsds/wt_sds_1.instance results/wt_sds_1_static.csv
python -m unittest discover -s tests -v
```

검증 문제는 `data/validation/wtsds/`에 저장됩니다. 인스턴스별 지표는 `results/wtsds_static_validation.csv`, 동일 가중치별 평균과 Urgent의 All 대비 승·무·패는 `results/wtsds_static_validation_summary.csv`, 방법별 검증 설정 선택 결과는 `results/wtsds_static_validation_selected.csv`에 기록됩니다. `Urgent - All`이 음수이면 Urgent의 검증 비용이 더 낮습니다.

Static Current는 ID 2에서, Static Urgent는 ID 0에서 검증 평균 비용이 가장 낮았습니다. 같은 ID끼리 비교하면 다섯 조합에서 모두 Current의 평균 비용이 더 낮았습니다. 두 방식 모두 후속 DQN 비교에 사용합니다.

## WTSDS 학습 세트

공식 원본과 기존 검증 세트를 준비한 뒤 저장소 루트에서 실행합니다. 학습 세트의 기본 시드는 `20261208`이며 `--seed`로 바꿀 수 있습니다. 검증 세트의 기본 시드는 `20261207`입니다.

```sh
python scripts/generate_training.py --seed 20261208
python scripts/generate_training.py --verify-only
```

학습 세트는 검증 세트와 같은 생성 함수를 사용해 12개 조건별로 작업 60개짜리 문제를 100개씩 생성합니다. 제작자가 공개한 절차를 기반으로 한 프로젝트의 생성 데이터이며 Java 생성기의 난수열과 정수 구간 끝점 처리의 일치는 미확인입니다. 출력은 Git에서 제외되는 `data/train/wtsds/`에 저장됩니다. 생성 및 검증 명령은 공통 파서로 파일을 읽어 조건별 개수와 작업 수를 확인하고, 처리 시간·중요도·납기 벡터와 초기·작업 간 셋업을 기준으로 학습 내부 및 검증·공식 원본과의 중복을 확인합니다.

## WTSDS 강화학습 환경

```python
from src.scheduling_env import SchedulingEnv
from src.simulator import evaluate_sequence
from src.wtsds import load_instance

instance = load_instance("data/train/wtsds/train_0001.instance")
env = SchedulingEnv("current", K=1)
observation = env.reset(instance)
done = False
while not done:
    observation, reward, done, info = env.step(2)

summary = evaluate_sequence(instance, env.sequence)
```

`current`와 `urgent`는 각각 Static Current와 Static Urgent의 점수식을 사용합니다. Urgent는 `rho=0.5`와 후속 셋업 대상 최대 3개를 유지합니다. 행동은 `src.static_rules.WEIGHTS`에 대응하는 정수 ID 0~4입니다. 스텝마다 남은 작업 하나를 선택하고 셋업과 처리 시간을 반영합니다. `info`는 `job_id`, `completion_time`, `weighted_tardiness`를 담고, `env.sequence`는 지금까지의 작업 ID를 튜플로 제공합니다. 초기화 전이나 종료 후의 스텝은 `RuntimeError`, 진행 중 잘못된 행동 ID는 `ValueError`를 발생시킵니다.

두 모드의 관측은 다음 순서의 8개 실수 튜플입니다. 후보는 남은 작업 전체이며 납기 여유는 납기에서 해당 후보의 예상 완료 시각을 뺀 값입니다.

1. 현재 시각 / 초기 총 처리 시간
2. 남은 작업 수 / 초기 작업 수
3. 납기 여유가 음수인 후보의 비율
4. 최소 납기 여유 / 초기 총 처리 시간
5. 중앙값 납기 여유 / 초기 총 처리 시간
6. 후보로의 평균 즉시 셋업 시간 / 초기 평균 처리 시간
7. 후보로의 최소 즉시 셋업 시간 / 초기 평균 처리 시간
8. 현재 후보 사이에서 중요도/처리 시간 비율을 min-max 정규화한 점수의 평균

초기 총 처리 시간 또는 초기 평균 처리 시간이 0이면 해당 분모를 1로 둡니다. 처리 시간이 0인 작업의 중요도 비율은 고정 규칙과 같은 방식으로 정규화하며, 모든 비율이 같으면 점수는 모두 0입니다. 종료 관측은 첫 항목에 정규화된 최종 완료 시각을 담고 나머지 일곱 항목은 0입니다.

보상은 `-weighted_tardiness / K`입니다. `K`는 환경을 만들 때 지정하는 유한한 양수로 모든 에피소드와 스텝에 공통으로 적용됩니다. 실행 확인은 `K=1`을 사용하고, 향후 학습의 공통 `K`는 학습 데이터만 사용해 정합니다.

```sh
python -m unittest discover -s tests -v
```

## WTSDS CPU DQN

DQN은 기존 환경의 관측값 8개에서 가중치 ID 0~4의 Q값을 계산합니다. 환경이 가중치를 적용해 작업을 선택합니다. 학습과 검증에는 각각 `data/train/wtsds/`의 1,200개와 `data/validation/wtsds/`의 240개를 사용합니다. 공식 원본 120개는 최종 평가용으로 보관합니다.

두 모드와 모든 시드는 학습 세트의 Static Current ID 2 비용으로 계산한 공통 보상 스케일 K를 사용합니다. 현재 학습 세트의 K는 `2115.7166666666667`입니다. 같은 시드의 모드는 같은 인스턴스 순서를 사용하며, 순서와 탐색 및 리플레이 표본 추출에는 별도 난수 생성기를 사용합니다. 기본 설정은 은닉층 64개씩 두 층, ReLU, gamma 1.0, Adam 학습률 0.001, 배치 64, 리플레이 용량 50,000입니다. 워밍업은 1,000스텝이고, epsilon은 36,000스텝에 걸쳐 1.0에서 0.05로 선형 감소하며, 타깃 네트워크는 1,000스텝마다 갱신합니다.

아래 명령으로 실제 기준선 검증과 단위 테스트를 실행했습니다. 기준선 상세 CSV와 요약 JSON은 `results/dqn/baselines/`에 있습니다. 무작위 기준선은 인스턴스당 10회이며, 반복별 고정 시드는 91000~91009입니다.

```sh
python scripts/evaluate_dqn.py --baselines-only --output results/dqn/baselines
python -m unittest discover -s tests -v
```

Windows에서 Miniconda Python과 PyTorch `2.10.0+cpu`로 시드 42 실험을 실행하는 명령입니다. 소규모 학습은 워밍업 64스텝으로 두 에피소드를 실행합니다. 본 학습은 기본 워밍업 1,000스텝을 사용합니다.

```powershell
$dqnPython = 'python'
& $dqnPython -m unittest discover -s tests -v
foreach ($mode in 'current', 'urgent') {
    & $dqnPython scripts/train_dqn.py --mode $mode --seed 42 --episodes 2 --warmup-steps 64 --output "results/dqn/cpu_seed42/smoke_$mode"
}
& $dqnPython scripts/evaluate_dqn.py --current results/dqn/cpu_seed42/smoke_current --urgent results/dqn/cpu_seed42/smoke_urgent --output results/dqn/cpu_seed42/smoke_comparison
foreach ($mode in 'current', 'urgent') {
    & $dqnPython scripts/train_dqn.py --mode $mode --seed 42 --episodes 1200 --output "results/dqn/cpu_seed42/full_$mode"
}
& $dqnPython scripts/evaluate_dqn.py --current results/dqn/cpu_seed42/full_current --urgent results/dqn/cpu_seed42/full_urgent --baseline-details results/dqn/baselines/validation_details.csv --output results/dqn/cpu_seed42/full_comparison
```

매 200 에피소드와 마지막 에피소드에 검증 240개를 epsilon 0으로 평가합니다. **이 검증 결과는 체크포인트 선택에 사용됩니다.** 평균 총 가중 납기 지연이 최소인 체크포인트를 고르며, 동률이면 먼저 저장된 체크포인트를 선택합니다. 각 실행 디렉터리에 `config.json`, `training.csv`, 단계별 체크포인트와 검증 CSV, 선택 경로를 담은 `selected.json`을 저장합니다. 학습 스크립트는 저장한 체크포인트를 다시 읽어 240개 모두의 행동과 평가 결과가 같은지 확인합니다.

본 학습 비교의 상세 CSV와 요약 JSON은 `results/dqn/cpu_seed42/full_comparison/`에 저장합니다. `--baseline-details`에는 같은 검증 데이터와 고정·무작위 설정으로 생성했음을 확인한 상세 CSV를 지정합니다. 이전 기준선 CSV에 작업 순서 열이 없으면 해당 기준선의 작업 순서 칸은 비어 있습니다. 비교 실행에는 `--current`, `--urgent`를 시드별로 반복할 수 있습니다. 여러 학습 시드나 무작위 반복은 인스턴스별로 평균을 낸 뒤 짝지어 비교합니다. 비용 차이는 왼쪽 정책에서 오른쪽 정책의 비용을 뺀 값이며, 왼쪽 정책의 비용이 낮으면 승입니다. `results/dqn/`은 Git 추적 대상에서 제외됩니다.
