# Futsal RL Arena

5v5 미니 축구(Futsal) 강화학습 환경. PettingZoo Parallel API 기반, Stable Baselines3 호환.

## 설치

```bash
conda create -n futsal python=3.12
conda activate futsal
pip install -e ".[train,web]"
```

## 학생 워크플로우 (4단계)

### 1. 실험 초기화

```bash
python -m futsal_env.training.cli init my_agent
```

`configs/my_agent.yaml` 파일이 생성됩니다. 이 파일 하나로 **알고리즘, 신경망, 하이퍼파라미터, 커리큘럼**을 모두 설정합니다.

```yaml
algorithm:
  name: PPO              # PPO 또는 A2C
  learning_rate: 0.0003
  gamma: 0.99
  n_steps: 1024
  batch_size: 128
  ent_coef: 0.01
  # ...

network:
  policy: MlpPolicy
  hidden_sizes: [128, 128]   # 은닉층 크기
  activation: Tanh           # Tanh / ReLU / ELU
  shared_backbone: true      # actor/critic 공유 여부

env:
  num_envs: 8              # 병렬 환경 수
  num_cpus: 1
  max_steps: 1500

curriculum:                # 여러 상대로 단계별 훈련
  - name: warmup
    opponent: random       # 랜덤 상대로 워밍업
    timesteps: 150000
  - name: vs_rule_based
    opponent: rule_based   # 규칙 기반 상대
    timesteps: 350000
  # 셀프플레이는 이전 단계 모델 경로 지정:
  # - name: selfplay
  #   opponent: runs/my_agent/stage_2_vs_rule_based.zip
  #   timesteps: 1000000
```

`configs/example_beginner.yaml`, `configs/example_advanced.yaml`에 참고용 템플릿이 있습니다.

### 2. 훈련

```bash
python -m futsal_env.training.cli train my_agent
```

출력 디렉토리 `runs/my_agent/`에 자동 저장:
```
runs/my_agent/
├── config.yaml                      # 사용된 설정 스냅샷
├── model.zip                        # 최종 모델
├── stage_1_warmup.zip               # 각 단계 체크포인트
├── stage_2_vs_rule_based.zip
├── metrics.json                     # 훈련 통계
├── checkpoints/                     # 50K step마다 자동 저장
└── logs/                            # TensorBoard 로그 (설치된 경우)
```

### 3. 평가

```bash
python -m futsal_env.training.cli eval my_agent
python -m futsal_env.training.cli eval my_agent --opponent random --episodes 20
```

W/D/L, 득점, 승률 출력 후 `runs/my_agent/eval_*.json`에 저장.

### 4. 제출

```bash
python -m futsal_env.training.cli submit my_agent --author 홍길동
```

`submissions/홍길동__my_agent.zip` (모델) + `.json` (설정+메트릭 메타데이터) 생성.

### 추가 명령

```bash
python -m futsal_env.training.cli list     # 모든 실험 상태
python -m futsal_env.training.cli watch my_agent   # 웹에서 내 에이전트 관전
```

## 데모 플레이

프로젝트에 **사전 훈련된 데모 에이전트**(`demo_models/demo_agent.zip`, PPO 500K steps)가 포함되어 있습니다.

```bash
python scripts/watch.py
```

브라우저에서 `http://localhost:8000` 접속 → Start Match 클릭. 드롭다운에서 매치업 선택 가능:
- **Demo AI** (사전 훈련된 PPO)
- **Rule-based** (규칙 기반 휴리스틱)
- **Random** (무작위)

직접 플레이하려면 `Play` 모드 선택 후 WASD/방향키로 조작 (Space: 킥, Shift: 스프린트).

## 토너먼트

```bash
python scripts/tournament.py --models-dir ./submissions/ --format round_robin
```

제출된 `.zip` 모델들 간 자동 대결 + Elo 레이팅 리더보드.

## 환경 사양

| 항목 | 값 |
|------|-----|
| 에이전트 수 | 10 (5v5) |
| 관측 공간 | Box(49,) float32 (egocentric) |
| 행동 공간 | Discrete(13) |
| 에피소드 길이 | 최대 3000 steps (~5분 시뮬레이션) |
| 물리 타임스텝 | 0.1초 |
| 헤드리스 속도 | ~1.8K steps/sec (단일), ~8.6K agent-steps/sec (8개 병렬) |

### 13가지 행동

| ID | 행동 | 설명 |
|----|------|------|
| 0 | IDLE | 정지 |
| 1-8 | 이동 | 8방향 (N, NE, E, SE, S, SW, W, NW) |
| 9 | SHORT_PASS | 가까운 팀원에게 패스 |
| 10 | LONG_PASS | 전방 팀원에게 롱패스 |
| 11 | SHOOT | 상대 골대로 슛 |
| 12 | SPRINT | 가속 (스태미나 소모) |

패스/슛은 공이 `kick_range=1.0m` 이내일 때만 작동합니다.

### 49차원 관측 (자기중심)

자신의 속도/위치, 공의 상대 위치/속도, 팀원 4명과 상대 5명의 상대 위치/속도 (거리순 정렬), 스태미나, 점수차, 남은 시간.

> Team B 에이전트는 X축이 자동 반전되어 두 팀 모두 "+X 방향으로 공격" 하듯이 인식합니다. 한 정책으로 양 팀 모두 제어 가능.

### 보상 함수

| 요소 | 값 |
|------|-----|
| 골 득점 (팀) | +10 |
| 골 실점 (팀) | -10 |
| 득점자 보너스 | +5 |
| 공 전진 (+X) | +0.01 * Δx |
| 공 향한 이동 (프리볼) | +0.005 |
| 패스 성공 | +0.5 |
| 볼 점유 (팀) | +0.002 |
| 분산 보너스 | ±0.001 |
| 존재 비용 | -0.001 |

`futsal_env/env/rewards.py`에서 수정 가능. 학생들은 자체 보상 함수를 시도해 볼 수 있습니다.

## 프로젝트 구조

```
futsal_env/
├── futsal_env/
│   ├── env/              # 핵심 환경 (물리, 관측, 보상)
│   ├── wrappers/         # SingleTeamWrapper, SB3 연동
│   ├── opponents/        # Random, Rule-based, Model 정책
│   ├── training/         # YAML 기반 워크플로우 (CLI, trainer, evaluator)
│   ├── server/           # FastAPI 웹 서버
│   └── tournament/       # 토너먼트 + Elo 리더보드
├── frontend/             # Canvas 레트로 픽셀 아트 렌더러
├── configs/              # YAML 설정 템플릿
├── demo_models/          # 사전 훈련된 데모 에이전트
├── runs/                 # 훈련 출력 (자동 생성)
├── submissions/          # 제출된 모델
├── scripts/              # CLI 보조 스크립트
└── tests/                # 단위 테스트
```

## 권장 훈련 팁

1. **작게 시작**: 처음엔 `num_envs=4`, `hidden_sizes=[64,64]`로 빠른 반복
2. **커리큘럼 준수**: random → rule_based → selfplay 순서
3. **보상 확인**: `metrics.json`으로 `ep_reward_mean` 증가 여부 체크
4. **평가는 결정론적**: `eval` 명령은 `deterministic=True`로 돌아감
5. **저장 자주**: `save_freq` 낮춰서 중간 체크포인트 확보

## 라이선스

MIT
