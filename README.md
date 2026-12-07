# rl-team-project
Reinforcement Learning Team Project

## WTSDS 공식 최종 평가

저장소 루트에서 CPU PyTorch가 설치된 Python으로 실행합니다. 기존 결과를 보존하려면 실행마다 새 디렉터리를 지정합니다. 데이터가 없으면 아래의 기존 검증·학습 데이터 생성 명령을 사용합니다. 체크포인트가 없으면 해당 시드·모드의 학습을 실행합니다.

```powershell
$python = 'C:\Users\lmjap\miniconda3\python.exe'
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
& $python -m unittest discover -s tests -v
```

`prepare`는 생성 검증 240개에서 ATCS 25개 조합을 비교하고 선택된 DQN 체크포인트의 비용을 다시 계산합니다. 완료된 학습 범위, 체크포인트 경로와 SHA-256, Static 가중치, Random 시드 및 후반부 분석 설정을 `settings.json`에 저장합니다. `official`은 이 설정으로 공식 원본 120개를 평가합니다. 확정된 설정으로 다시 실행하려면 같은 `--settings`와 새로운 `--output`을 지정합니다.

실제 실행 결과는 `results/final_wtsds/20261207_seeds42_43_44/`에 있습니다.

- `atcs_validation/`에는 생성 검증의 조합별 평균과 인스턴스별 비용이 있습니다.
- `official/A_baselines/`에는 정책별 상세, 전체·조건별 평균, 짝지은 비교가 있습니다. Random Weighted 비교는 인스턴스별 10회 반복 평균을 사용하며 시드 간 표준편차는 모집단 기준입니다. Static Urgent와 All은 ID 0을 공유합니다. Urgent와 Current의 차이에는 검증에서 각각 고른 가중치의 차이도 포함됩니다.
- `official/B_decision_regret/`에는 공통 후반부 상태에서 첫 작업 선택의 후보 제한 손실과 후보 내 선택 손실이 있습니다.
- `official/C_tail_repair/`에는 각 정책이 만든 처음 53개를 고정한 재배치 전후 결과와 `perf_counter()` 배치 시간이 있습니다. 시간은 A의 원래 스케줄을 입력으로 받아 정확 재배치에 걸린 경과 시간입니다.

## 프로젝트 목적

단일 장비에서 순서에 따라 달라지는 셋업 시간을 고려해 작업 순서를 정하고 총 가중 납기 지연을 줄이는 강화학습 프로젝트입니다. 공식 WTSDS 인스턴스는 최종 테스트에 사용합니다.

## WTSDS 작업 선택 손실 분석

저장소 루트에서 아래 PowerShell 명령을 실행합니다. 생성 검증 240개를 인스턴스 ID로 정렬하고, 샘플 시드 42로 Tau/R/Eta 12개 조건에서 각각 2개씩 뽑습니다. Static Current 가중치 ID 2로 53개 작업을 처리한 뒤, 남은 7개 작업의 같은 상태와 관측을 두 모드에 사용합니다. 기본 체크포인트는 시드 42의 Current 400에피소드와 Urgent 600에피소드이며 CPU에서 탐색 없이 평가합니다.

```powershell
& 'C:/Users/lmjap/miniconda3/python.exe' scripts/analyze_decision_regret.py
& 'C:/Users/lmjap/miniconda3/python.exe' -m unittest discover -s tests -v
```

잔여 비용은 현재 시각과 직전 작업에서 이어지는 잔여 작업의 가중 납기 지연 합입니다. 최대 7개까지 모든 순열을 열거하며, 아래의 세 비용 모두 첫 작업 다음에는 최적 잔여 순서를 허용합니다. 동률인 최적 첫 작업은 모두 포함률에 반영하고, 출력하는 대표 순서는 작업 ID 사전순으로 정합니다.

| 비용 | 허용하는 첫 작업 |
| --- | --- |
| `C_all` | 남은 모든 작업 |
| `C_menu` | 해당 모드에서 가중치 ID 0~4가 같은 상태에 추천한 고유 작업 |
| `C_chosen` | DQN이 선택한 가중치 ID가 추천한 작업 |

후보 제한 손실은 `C_menu - C_all`, 후보 내 선택 손실은 `C_chosen - C_menu`, 첫 작업 선택의 총손실은 `C_chosen - C_all`입니다.

`results/decision_regret/details.csv`에 인스턴스·모드별 공통 상태, 추천 작업, DQN 선택과 비용을 기록합니다. `paired.csv`는 인스턴스별 최적 첫 작업 포함 여부와 후보 제한 손실 차이(Urgent − Current)를 담습니다. `summary.json`에는 샘플 시드와 인스턴스 ID, 체크포인트, 손실 평균·중앙값·0 비율, 고유 추천 작업 수 분포가 있습니다. 지표의 적용 범위는 생성 검증 세트에서 Static Current가 만든 공통 후반부 상태입니다.

## WTSDS 마지막 7개 작업 정확 재배치

Static Current(가중치 ID 2)와 DQN Current(시드 42, 400에피소드, CPU에서 탐색 없이 실행)가 각자 생성한 처음 53개 작업을 고정합니다. 53번째 작업의 완료 시각과 작업 ID에서 시작해 마지막 7개의 최적 순서를 찾습니다. 비용이 같으면 기존 순서를 유지합니다. 비용 감소량은 이 재배치로 만회한 전체 스케줄 비용입니다.

저장소 루트에서 아래 PowerShell 명령을 실행합니다. 예비 실행은 작업 선택 손실 분석에 저장된 샘플 시드 42의 인스턴스 ID를 재사용합니다. `--validation`과 `--checkpoint`로 입력 경로를 지정할 수 있습니다.

```powershell
$tailPython = 'C:/Users/lmjap/miniconda3/python.exe'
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
$dqnPython = 'C:\Users\lmjap\miniconda3\python.exe'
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
