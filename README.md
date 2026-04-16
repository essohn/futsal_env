# Futsal RL Arena

5v5 미니 축구(Futsal) 강화학습 환경. PettingZoo Parallel API 기반, Stable Baselines3 호환.

## 설치

```bash
conda create -n futsal python=3.12
conda activate futsal
pip install -e ".[train,web]"
```

## 빠른 시작

### 환경 사용

```python
from futsal_env import parallel_env

env = parallel_env()
obs, infos = env.reset(seed=42)

while env.agents:
    actions = {a: env.action_space(a).sample() for a in env.agents}
    obs, rewards, terms, truncs, infos = env.step(actions)
```

### 모델 훈련 (Stable Baselines3)

```python
from futsal_env.wrappers import make_sb3_env
from stable_baselines3 import PPO

env = make_sb3_env(opponent="random", num_envs=8)
model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=1_000_000)
model.save("models/my_agent")
```

또는 스크립트 사용:

```bash
python scripts/train.py --opponent random --timesteps 1000000
python scripts/train.py --opponent rule_based --timesteps 2000000 --load models/ppo_futsal.zip
```

### 평가

```bash
python scripts/evaluate.py --model models/my_agent.zip --opponent rule_based --episodes 10
```

### 웹 뷰어 (AI 관전 / 직접 플레이)

```bash
python scripts/watch.py
```

브라우저에서 `http://localhost:8000` 접속. Watch AI 모드로 관전하거나, Play 모드에서 WASD/방향키로 직접 플레이.

### 토너먼트

```bash
python scripts/tournament.py --models-dir ./submissions/ --format round_robin
```

## 환경 사양

| 항목 | 값 |
|------|-----|
| 에이전트 수 | 10 (5v5) |
| 관측 공간 | Box(49,) float32 |
| 행동 공간 | Discrete(13) |
| 에피소드 길이 | 3000 steps (~5분) |
| 물리 타임스텝 | 0.1초 |

### 행동

| ID | 행동 | 설명 |
|----|------|------|
| 0 | IDLE | 정지 |
| 1-8 | 이동 | 8방향 (N, NE, E, SE, S, SW, W, NW) |
| 9 | SHORT_PASS | 가까운 팀원에게 패스 |
| 10 | LONG_PASS | 전방 팀원에게 롱패스 |
| 11 | SHOOT | 상대 골대로 슛 |
| 12 | SPRINT | 가속 (스태미나 소모) |

### 관측 (49차원 자기중심 벡터)

자신의 속도/위치, 공의 상대 위치/속도, 팀원 4명과 상대 5명의 상대 위치/속도, 스태미나, 점수차, 남은 시간.
팀 B 에이전트는 X축 반전 → 양 팀 동일한 정책 사용 가능.

## 프로젝트 구조

```
futsal_env/
├── futsal_env/
│   ├── env/          # 핵심 환경 (물리, 관측, 보상, PettingZoo 환경)
│   ├── wrappers/     # SingleTeamWrapper, SB3 연동
│   ├── opponents/    # Random, Rule-based, Model 상대 정책
│   ├── server/       # FastAPI 웹 서버
│   └── tournament/   # 토너먼트 시스템
├── frontend/         # 웹 프론트엔드 (Canvas 렌더러)
├── scripts/          # 훈련, 평가, 관전, 토너먼트 스크립트
└── tests/            # 테스트
```

## 훈련 커리큘럼 (권장)

1. **Random 상대** → 1M steps (기본 움직임 학습)
2. **Rule-based 상대** → 2M steps (기본 전술 학습)
3. **셀프플레이** → 5M+ steps (고급 전략)

## 모델 제출

훈련된 `.zip` 모델 파일을 `submissions/` 디렉토리에 제출하면 토너먼트에서 자동으로 평가됩니다.
