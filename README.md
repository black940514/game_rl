# Game RL - SWF 게임 강화학습

PPO(Proximal Policy Optimization) 알고리즘을 사용하여 SWF 게임에서 강화학습을 수행하는 프로젝트입니다.

## 주요 기능

- **PPO 알고리즘**: 최신 강화학습 알고리즘 구현
- **SWF 게임 지원**: Elmedia Player를 통해 SWF 게임과 상호작용
- **화면 캡처**: 게임 화면을 실시간으로 캡처하여 상태로 사용
- **키보드 제어**: 자동으로 키 입력을 전송하여 게임 플레이
- **학습 모니터링**: 학습 곡선 및 통계 실시간 추적

## 프로젝트 구조

```
game_rl/
├── models.py              # Actor-Critic 신경망 모델
├── ppo.py                 # PPO 알고리즘 구현
├── environment.py         # SWF 게임 환경 래퍼
├── train.py              # 학습 스크립트
├── test_environment.py   # 환경 테스트 스크립트
├── config.py             # 하이퍼파라미터 설정
├── requirements.txt      # 의존성 패키지
└── checkpoints/          # 저장된 모델 체크포인트
```

## 설치

### 1. Python 환경 설정

Python 3.8 이상이 필요합니다.

```bash
python -m venv venv
source venv/bin/activate  # Mac/Linux
# 또는
venv\Scripts\activate  # Windows
```

### 2. 의존성 설치

```bash
pip install -r requirements.txt
```

### 3. Elmedia Player 설치 (Mac)

SWF 파일을 실행하기 위해 Elmedia Player가 필요합니다.

```bash
brew install --cask elmedia-player
```

또는 [공식 웹사이트](https://www.elmedia-video-player.com/)에서 다운로드하세요.

## 사용 방법

### 1. 환경 테스트

먼저 환경이 제대로 작동하는지 테스트합니다:

```bash
python test_environment.py
```

테스트 항목:
- 윈도우 감지
- 화면 캡처
- 키 이벤트 전송
- 전체 통합 테스트

### 2. 설정 수정

`config.py` 파일에서 하이퍼파라미터와 환경 설정을 수정합니다:

```python
# SWF 파일 경로
SWF_FILE_PATH = "path/to/your/game.swf"

# 액션 공간 (게임에 맞게 수정)
ACTION_SPACE = ['left', 'right', 'up', 'down', 'space', 'noop']

# PPO 하이퍼파라미터
LEARNING_RATE = 3e-4
GAMMA = 0.99
# ...
```

### 3. 학습 실행

```bash
python train.py
```

학습이 시작되면:
- 게임이 자동으로 실행됩니다
- 에이전트가 게임을 플레이하며 학습합니다
- 주기적으로 체크포인트가 저장됩니다
- 학습 곡선이 `checkpoints/training_curves.png`에 저장됩니다

### 4. 학습된 모델 로드

```python
from ppo import PPO
from environment import SWFGameEnv

# 환경 생성
env = SWFGameEnv(swf_file_path="game.swf")

# PPO 에이전트 생성
ppo = PPO(
    input_shape=env.get_observation_shape(),
    n_actions=env.n_actions
)

# 모델 로드
ppo.load("checkpoints/ppo_episode_100.pth")

# 테스트
state = env.reset()
for _ in range(1000):
    action, _, _ = ppo.select_action(state, deterministic=True)
    state, reward, done, info = env.step(action)
    if done:
        break
```

## 커스터마이징

### 보상 함수 수정

`environment.py`의 `_calculate_reward()` 메서드를 게임에 맞게 수정하세요:

```python
def _calculate_reward(self, observation):
    # 예시: OCR로 점수 읽기
    # score = extract_score_from_screen(observation)
    # reward = score - self.prev_score

    # 예시: 템플릿 매칭으로 특정 패턴 감지
    # if detect_game_over(observation):
    #     reward = -10

    return reward
```

### 종료 조건 수정

`environment.py`의 `_check_done()` 메서드를 게임에 맞게 수정하세요:

```python
def _check_done(self, observation):
    # 예시: Game Over 화면 감지
    # if detect_game_over_screen(observation):
    #     return True

    return False
```

### 액션 공간 수정

게임에 필요한 키를 `config.py`의 `ACTION_SPACE`에 추가하세요:

```python
ACTION_SPACE = ['left', 'right', 'up', 'down', 'space', 'a', 'w', 's', 'd', 'noop']
```

## 주요 파일 설명

### models.py
- `ActorCritic`: Actor-Critic 네트워크
  - 이미지 입력을 위한 CNN
  - 벡터 입력을 위한 FC layers
  - Policy head (Actor)
  - Value head (Critic)

### ppo.py
- `PPOMemory`: 경험 메모리
- `PPO`: PPO 알고리즘 구현
  - GAE (Generalized Advantage Estimation)
  - Clipped surrogate objective
  - Value function loss
  - Entropy bonus

### environment.py
- `SWFGameEnv`: 게임 환경 래퍼
  - 게임 실행 및 제어
  - 화면 캡처
  - 키 입력 전송
  - 보상 계산
  - 종료 조건 체크

### train.py
- `Trainer`: 학습 관리
  - 학습 루프
  - 체크포인트 저장
  - 통계 추적
  - 학습 곡선 플롯

## 하이퍼파라미터 튜닝 가이드

| 파라미터 | 기본값 | 설명 | 조정 방법 |
|---------|--------|------|----------|
| `LEARNING_RATE` | 3e-4 | 학습률 | 학습이 불안정하면 줄이기 (1e-4), 너무 느리면 올리기 (5e-4) |
| `GAMMA` | 0.99 | 감가율 | 장기 보상 중요하면 0.995~0.999, 단기면 0.95~0.98 |
| `GAE_LAMBDA` | 0.95 | GAE 람다 | 분산 줄이려면 낮추기, 편향 줄이려면 높이기 |
| `CLIP_EPSILON` | 0.2 | PPO clip 범위 | 학습 안정성 위해 0.1~0.3 범위 조정 |
| `ENTROPY_COEF` | 0.01 | 탐험 정도 | 탐험 더 하려면 높이기 (0.05), 착취 위주면 낮추기 (0.001) |
| `UPDATE_INTERVAL` | 2048 | 업데이트 주기 | GPU 메모리에 따라 조정 (1024~4096) |
| `BATCH_SIZE` | 64 | 미니배치 크기 | GPU 메모리에 따라 조정 (32~256) |

## 문제 해결

### 화면 캡처가 안 될 때
- Mac: 시스템 환경설정 > 보안 및 개인정보보호 > 개인정보보호 > 화면 기록에서 터미널 또는 IDE 허용

### 키 입력이 안 될 때
- Mac: 시스템 환경설정 > 보안 및 개인정보보호 > 개인정보보호 > 손쉬운 사용에서 터미널 또는 IDE 허용

### 게임 윈도우를 찾을 수 없을 때
- `config.py`에서 `WINDOW_NAME`을 정확한 윈도우 이름으로 수정
- 또는 `SCREEN_REGION`을 수동으로 지정: `(x, y, width, height)`

### GPU 메모리 부족
- `BATCH_SIZE`를 줄이기 (예: 32)
- `UPDATE_INTERVAL`을 줄이기 (예: 1024)
- `RESIZE_SHAPE`를 줄이기 (예: (64, 64))

## 라이선스

MIT License

## 참고 자료

- [PPO Paper](https://arxiv.org/abs/1707.06347)
- [OpenAI Spinning Up](https://spinningup.openai.com/)
- [Stable Baselines3](https://stable-baselines3.readthedocs.io/)
