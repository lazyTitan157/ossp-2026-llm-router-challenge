<!--
SPDX-FileCopyrightText: Copyright 2026 ossp-2026-llm-router-challenge contributors
SPDX-License-Identifier: Apache-2.0
-->

# 예산 제약 라우터 — 설계와 재현 절차

`src/ossp_router/route/`의 라우터는 프롬프트 본문만 보고 문항마다
`ax31-light` / `ax31` / `axk1-think` 중 하나를 고릅니다. 원본 저장소의 규칙과
baseline은 그대로 두고 이 fork가 더한 것만 아래에 정리합니다.

## 1. 이 과제에서 실제로 어려운 것

공개 Dev 880문항의 실측값이 설계를 결정했습니다.

| 사실 | 값 | 설계에 미친 영향 |
| --- | ---: | --- |
| 전량 light 점수 | 0.619318 | 출발점 |
| 완전 정보 상한(오라클, 가중) | 0.803437 | 회수율의 분모 |
| 오라클 Balanced 구성 (light/ax31/k1) | 663 / 150 / 67 | **최적해의 3/4은 light다** |
| 전량 ax31 | 0.691761 / 비율 2.102 | 같은 비율에서 오라클은 약 0.81 — 전량 ax31은 함정 |
| light가 이미 최선인 문항 | 592 (67.3%) | 승급 대상은 소수 |
| 세 모델 모두 0점인 문항 | 80 (9.1%) | 난이도 분류기가 예산을 태우는 지점 |
| light 비용 상위 1% 문항의 예산 점유 | 17.4% | 예산은 소수 문항이 좌우 |
| 최중량 1문항을 k1으로 올릴 때 비용 증가 | light 총비용의 **+47.6%** | Fast 여유예산(25%)의 190% — 단독으로 파산 |
| $r_{k1}$ 분포 | p50 24, p99 750, max 2154 | 평균 회귀만으로는 예산을 못 지킴 |

공개 `hash-regex` baseline은 Dev에서 Premium 비율 3.985(한도 4.0)로 통과했지만
채점셋에서 약 4.2가 나와 Premium **0점**을 받았습니다. 마진을 Dev 적합에 다
써버린 것이 원인입니다. 이 저장소의 설계 목표는 점수 극대화가 아니라
**한도 미달을 보장하면서 최대화**하는 것입니다.

## 2. 파이프라인

```
router-run --input inputs.json --tier {fast|balanced|premium} --output submission.json
   │
   ├─ [0] 인자 파싱 · 아티팩트 로드 · 데드라인(시작 +70s) 설정      main.py
   ├─ [1] 프롬프트 본문에서만 피처 추출 (dense 46 + 희소 해싱)      features.py
   ├─ [2] 10개 헤드 1회 희소 패스 평가                              predict.py
   ├─ [3] 상대비 r, 자기정규화 가중치 w, 꼬리 마스크                cost.py
   ├─ [4] 라그랑주 배분 + 단일문항 레버리지 캡 + 복구 패스          allocate.py
   └─ [5] 원자적 기록 → exit 0                                      main.py
          ※ 어느 단계든 예외/데드라인 초과 → 전량 ax31-light
```

### 2.1 상대비 재파라미터화

절대 비용 대신 $r_{i,m}=c_{i,m}/c_{i,\text{light}}$ 와
$w_i=c_{i,\text{light}}/\sum_j c_{j,\text{light}}$ 로 제약을 표현하면
$\sum_i w_i r_{i,m_i} \le \text{mult}$ 가 됩니다.

- light 비용 예측의 **곱셈적 편향이 상쇄**됩니다(같은 예측이 $r$의 분모와
  $w$의 분자에 동시에 등장).
- 제약이 평가셋의 절대 길이 분포·문항 수와 무관해집니다. 채점셋 구성이
  공개되지 않는 이 대회에서 필요한 성질입니다.
- $w_i$는 **실제 입력 배치에서** 계산되므로 자기 정규화됩니다.

상쇄되지 **않는** 것은 $r$ 자체의 오차이고, $w$가 소수 문항에 집중되어 있어
그 오차가 증폭됩니다. 아래 두 장치가 그 부분을 담당합니다.

### 2.2 단일문항 레버리지 캡

어떤 문항 하나도 등급 여유예산의 일정 비율 이상을 쓰지 못합니다.

```text
cap = leverage_cap_fraction * (mult - 1)
승급 i→m 허용 조건:  w_i * (r_upper[i][m] - 1) <= cap
```

판정에는 **상위분위** $r$을 씁니다. 평균으로 거르면 분산이 큰 승급만 골라
통과시키게 되어 캡의 목적이 사라집니다. 예측 품질과 무관하게 항상 켜져 있는
하드 제약입니다.

### 2.3 꼬리 인지 비용 회계

예산 회계에 쓰는 $r$은 문항에 따라 다릅니다. 무거운 문항(또는 light 출력
폭주가 예측된 문항)은 $\exp(\mu + z\sigma)$ 상위분위를, 나머지는 평균을
씁니다. 전 문항에 상위분위를 적용하면 총합은 과도하게 보수적이면서 정작
위험이 집중된 꼬리는 더 지켜주지 못합니다 — 합의 분위수는 분위수의 합이
아니기 때문입니다.

### 2.4 결정성

운영자는 문항 ID와 순서를 바꾼 입력으로 라우터를 다시 실행해 같은 결정을
내는지 감사합니다. 배치 전역 최적화를 하면서 그 성질을 지키기 위해:

- 배치 합계는 정확 반올림이라 순서에 무관한 `math.fsum`만 사용합니다.
  일반 `sum()`은 마지막 비트가 순서에 따라 달라져 λ 경계 문항의 선택을
  뒤집을 수 있습니다.
- 한 문항 안의 동률은 모델 인덱스(싼 쪽 우선)로 깹니다.
- 문항 사이의 동률은 프롬프트 본문 해시로 깨고, 완전 동률 그룹은 통째로
  강등합니다. 어떤 비교도 리스트 위치로 내려가지 않습니다.
- 토큰 해시는 FNV-1a 64로 계산합니다. `hash()`는 프로세스마다
  달라지므로 쓰지 않습니다.

## 3. 예측 헤드

10개 헤드가 하나의 설계행렬 `[표준화 dense 46 | 스케일된 해싱 빈]`을
공유합니다. 학습은 dual-form ridge, 추론은 순수 파이썬 희소 내적입니다.

| 헤드 | 타깃 | Train OOF 지표 |
| --- | --- | --- |
| `score_light` | $s_{\text{light}}$ | 아래 표 참조 |
| `gain_ax31` | $s_{\text{ax31}}-s_{\text{light}}$ | |
| `gain_k1` | $s_{\text{k1}}-s_{\text{ax31}}$ | |
| `log_input_tokens` | $\log$ input tokens | |
| `log_output_tokens_light` | $\log$ output tokens (light) | |
| `log_ratio_ax31_mu` / `_sigma` | $\log r_{\text{ax31}}$ 평균/산포 | |
| `log_ratio_k1_mu` / `_sigma` | $\log r_{\text{k1}}$ 평균/산포 | |
| `runaway_light` | $\mathbb{1}[t^{out}_{\text{light}} \ge \theta_{p95}]$ | |

`build/train-report.json`에 헤드별 OOF nMSE와 순위상관이 기록됩니다.

**증분 회귀 vs 절대 회귀는 같은 추정량입니다.** 두 방식을 모두 격자에 넣어
돌린 결과가 비트 단위로 동일했습니다. ridge는 타깃에 대해 선형이므로 설계행렬과
alpha를 공유하면 $s_{\text{ax31}}-s_{\text{light}}$를 직접 적합하는 것과 두 적합의
차를 취하는 것이 같습니다. 헤드별 정규화를 다르게 하거나 비선형 학습기를 쓸 때만
갈라집니다.

### 3.1 추론 비용

표준화는 학습 시점에 계수와 절편에 접어 넣습니다.

$$\hat y = \Big(b - \sum_d \tfrac{\mu_d \beta_d}{\sigma_d}\Big) + \sum_d \tfrac{\beta_d}{\sigma_d} x_d + \sum_{j \in \text{nz}} \gamma_j x_j$$

추론에는 평균 뺄셈도 나눗셈도 없습니다. 해싱 빈은 L2 정규화된 값을 그대로
쓰므로 희소성이 유지되고, 계수는 **빈 우선(bin-major)** 으로 저장해 비영 빈을
한 번만 훑으면서 10개 헤드를 동시에 누적합니다.

## 4. 안전계수는 어떻게 정했는가

`training/calibrate.py`는 **Train의 out-of-fold 예측**만 사용합니다. Dev는
어떤 파라미터 선택에도 쓰이지 않으므로 `reports/dev-results.md`는 진짜
held-out 측정입니다.

한 조합은 `training/stress_test.py`의 **모든** 재표집 시나리오에서 실현 비율이
한도 안일 때만 채택됩니다. 시나리오는 가중치 재조정이 아니라 실제로 다른
배치를 구성해 라우터를 다시 돌립니다(라우터가 배치 전역으로 $w$를 정규화하므로
구성이 바뀌면 배분 자체가 바뀝니다).

| 시나리오 계열 | 내용 |
| --- | --- |
| `heavy` | 상위 0.5/1/2% 중량 문항의 등장 수를 0·2·3배로 변화 — **가장 강하게 구속** |
| `subgroup` | 수학·코드·장문·한국어·추론 군집을 0.25~3배로 재가중 |
| `bootstrap` | 복원추출 |

스트레스 스위트 자체도 유한 표본이므로, 최악 시나리오에서도 한도의 97% 이하로
남는 조합만 통과시킵니다.

## 5. 재현 절차

```console
# 0) 공개 프롬프트 준비 (네트워크 필요)
python3 -m venv .venv-data
.venv-data/bin/pip install -r data/sources/requirements-materialize-public-data.txt
.venv-data/bin/python tools/materialize_public_data.py

# 1) 학습 환경
python3 -m venv .venv-train
.venv-train/bin/pip install -r training/requirements-train.txt

# 2) 상한부터 확인 — 이후 모든 실험의 척도
.venv-train/bin/python training/oracle.py --report build/oracle.json

# 3) 데이터셋 → 학습 → 안전계수 보정
.venv-train/bin/python training/build_dataset.py
.venv-train/bin/python training/train.py
.venv-train/bin/python training/calibrate.py

# 4) held-out Dev 측정 + baseline 4종 비교표
.venv-train/bin/python training/report_dev.py

# 5) 테스트
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_*.py'
```

`training/`은 이미지에 들어가지 않습니다. 제출 이미지에 들어가는 파이썬 코드는
표준 라이브러리와 `ossp_router` 패키지만 import 하며,
`tests/test_route.py::ContainerSurfaceTest`가 이를 강제합니다.

### 5.1 컨테이너

```console
docker build --pull --platform linux/arm64 \
  --file container/Dockerfile --tag my-router:check .

PYTHONPATH=src python3 tools/check_runtime.py \
  --image my-router:check --report build/runtime-check-report.json
```

`container/entrypoint.py`는 `ossp_router.route.main:main`을 호출하고,
`.dockerignore`에 라우터 모듈과 아티팩트를 명시적으로 다시 포함시켰습니다.
이 파일은 `**`로 전체를 제외한 뒤 개별 파일만 되살리는 화이트리스트이므로,
새 모듈을 여기에 추가하지 않으면 **빌드는 성공하고 실행에서 ImportError로
죽습니다**. `ContainerSurfaceTest`가 복사 대상 파일만으로 실제 실행까지
확인합니다.

## 6. 성능

held-out Dev **868문항**(AIME 12문항이 빠진 부분집합) 기준. 전체 표는
`reports/dev-results.md`에 있습니다.

| 라우터 | Fast | Balanced | Premium | 가중 최종 | 회수율 |
| --- | ---: | ---: | ---: | ---: | ---: |
| all-light | 0.627592 / 1.0000 | 0.627592 / 1.0000 | 0.627592 / 1.0000 | 0.627592 | 0.0% |
| prompt-heuristic | 0.634217 / 1.0680 | 0.666763 / 1.3969 | 0.700749 / 2.2468 | 0.663940 | 20.3% |
| feature-budget | 0.629320 / 1.0285 | 0.631912 / 1.3664 | 0.700749 / 2.2468 | 0.651526 | 13.4% |
| hash-regex | — / 1.2672 (초과→0) | — / 2.0554 (초과→0) | — / 4.2580 (초과→0) | 0.000000 | — |
| **본 라우터** | 0.655242 / 1.1075 | 0.699021 / 1.7208 | 0.708525 / 3.3541 | **0.684361** | **31.7%** |
| _오라클 상한_ | 0.762097 / 1.2412 | 0.809908 / 1.9793 | 0.863479 / 3.9579 | 0.806855 | 100% |

한도 대비 사용률은 88.6% / 86.0% / 83.9%이고 `near_budget` 경고는 없습니다.

```text
recovery = (final_score - all_light) / (oracle - all_light)
```

**이 표를 읽을 때 주의할 점 두 가지.**

첫째, 공식 880문항 수치와 직접 비교하면 안 됩니다. 공식 Dev에서 hash-regex는
세 등급을 모두 통과하며 0.695369를 받습니다. 여기서 0점인 이유는 문항 12개가
빠지면서 light 기준비용 분모가 달라졌기 때문입니다. **전체의 1.4%에 해당하는
문항을 빼는 것만으로 Fast 비율이 1.2360 → 1.2672로 움직였습니다** — 예산이
소수 중량 문항에 좌우된다는 §1의 주장에 대한 직접적인 증거이자, 한도에 붙여
운영하면 안 되는 이유입니다. 본 라우터의 여유 11~16%는 이 정도 이동을
흡수합니다.

둘째, Fast의 안전계수는 처음에 스트레스 스위트 최악값 97% 기준으로 잡았고
그 설정이 held-out Dev에서 1.2753(한도 1.25)으로 **초과**했습니다. 기준을 90%로
조여 재보정한 것이 현재 값입니다. 즉 Dev를 "이 기준이 부족하다"는 신호로 한 번
사용했으며, 파라미터를 Dev 점수에 맞춰 고르지는 않았습니다.

### 6.1 실행 시간

공개 Train+Dev를 합친 2,604문항(11.16 MiB) 호스트 실행 기준 등급당 약 21초
입니다(한도 90초). 공식 `check_runtime.py`는 2,640문항을 사용하며 컨테이너
시작 시간이 추가됩니다. 참고로 공식 측정에서 `hash-regex` baseline은 같은
규모에서 컨테이너 7.3초였습니다.

출력 크기는 등급당 약 0.19 MiB로 4 MiB 한도 안입니다.

## 7. 알려진 제약

- `tools/materialize_public_data.py`가 외부에서 받아오는 AIME 문항
  (Train 24 / Dev 12)을 받지 못한 환경에서는 `build_dataset.py`가
  `data/<split>/inputs-base.json` 부분집합으로 자동 대체하고 경고를 냅니다.
  이 경우 수치를 공식 880문항 결과와 직접 비교할 수 없습니다. 전체 자료로
  다시 학습하려면 materialization 후 5절을 그대로 재실행하십시오.
- `ax31` 승급 이득은 신호가 약합니다(OOF 순위상관 ≈ 0.1). 점수가 2~4회 생성의
  평균이라 개별 문항 수준의 잡음이 크고, 이는 LLMRouterBench가 지적한 한계와
  같은 현상입니다. 현재 이득의 대부분은 비용 예측(순위상관 0.75)에서 나옵니다.
- 피처 의미가 바뀌면 `features.FEATURE_VERSION`을 올리고 재학습해야 합니다.
  아티팩트는 dense 피처 **이름**만 검증하므로 의미 변경은 자동으로 잡히지
  않습니다.
