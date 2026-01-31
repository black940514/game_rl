# 전문가 데이터 수집 가이드

## 개요

`collect_expert_data.py`는 게임을 직접 플레이하면서 state-action 쌍을 수집하는 도구입니다. 수집된 데이터는 Behavioral Cloning이나 Imitation Learning에 사용할 수 있습니다.

## 사용법

### 기본 사용

```bash
python collect_expert_data.py
```

### 옵션

```bash
python collect_expert_data.py \
    --episodes 50 \              # 수집할 에피소드 수 (기본: 50)
    --min-reward -100.0 \        # 저장할 최소 에피소드 보상 (기본: -100.0)
    --save-dir expert_data \     # 데이터 저장 디렉토리 (기본: expert_data)
    --swf path/to/game.swf \     # SWF 파일 경로
    --screen-region screen_region.json  # 화면 영역 설정 파일
```

### 화면 미리보기 없이 실행

```bash
python collect_expert_data.py --no-preview
```

## 조작법

### 기본 조작
- **W / 위 방향키**: 위로 이동
- **S / 아래 방향키**: 아래로 이동
- **A / 왼쪽 방향키**: 왼쪽으로 이동
- **D / 오른쪽 방향키**: 오른쪽으로 이동
- **Space**: 점프/액션
- **Enter**: 대기 (noop)
- **Q / ESC**: 종료

### 대각선 이동
- **W + D**: 오른쪽 위 대각선
- **W + A**: 왼쪽 위 대각선
- **S + D**: 오른쪽 아래 대각선
- **S + A**: 왼쪽 아래 대각선

> **참고**: OpenCV의 `waitKey`는 동시 키 입력을 완벽하게 감지하지 못할 수 있습니다. 대각선 이동이 필요하면 키를 빠르게 연속으로 누르세요.

## 데이터 형식

수집된 데이터는 `.pkl` 파일로 저장되며, 다음 구조를 가집니다:

```python
{
    # 전체 데이터 (하나의 배열)
    'states': np.array,      # (N, H, W, C) - 모든 스텝의 상태
    'actions': np.array,     # (N,) - 모든 스텝의 액션 인덱스
    'rewards': np.array,     # (N,) - 모든 스텝의 보상
    'dones': np.array,       # (N,) - 모든 스텝의 종료 여부
    
    # 에피소드별 데이터 (리스트)
    'episode_states': [np.array, ...],    # 각 에피소드의 상태 배열
    'episode_actions': [np.array, ...],   # 각 에피소드의 액션 배열
    'episode_rewards': [np.array, ...],   # 각 에피소드의 보상 배열
    'episode_dones': [np.array, ...],     # 각 에피소드의 종료 배열
    
    # 메타데이터
    'episode_lengths': [int, ...],       # 각 에피소드의 길이
    'episode_rewards': [float, ...],     # 각 에피소드의 총 보상
    'n_episodes': int,                    # 에피소드 수
    'action_space': list,                 # 액션 공간
    'n_actions': int,                     # 액션 수
    'timestamp': str                      # 수집 시간
}
```

## 데이터 로드 예제

```python
import pickle
import numpy as np

# 데이터 로드
with open('expert_data/expert_data_50ep_20240101_120000.pkl', 'rb') as f:
    data = pickle.load(f)

# 전체 데이터 접근
states = data['states']        # (N, H, W, C)
actions = data['actions']      # (N,)

# 에피소드별 데이터 접근
for i, (ep_states, ep_actions) in enumerate(zip(
    data['episode_states'], 
    data['episode_actions']
)):
    print(f"Episode {i}: {len(ep_states)} steps, reward: {data['episode_rewards'][i]:.2f}")
```

## 수집 팁

### 1. 성공적인 에피소드 위주로 수집
- 게임을 클리어하거나 좋은 성과를 낸 에피소드만 저장하도록 `--min-reward` 옵션을 조정하세요
- 예: `--min-reward 0.0` (양수 보상만 저장)

### 2. 다양한 상황 수집
- 초반, 중반, 후반 등 다양한 게임 상황을 포함하세요
- 다양한 난이도의 레벨을 플레이하세요

### 3. 일관된 플레이 스타일
- 가능한 한 일관된 플레이 스타일을 유지하세요
- 여러 사람이 수집할 경우 스타일이 섞일 수 있습니다

### 4. 충분한 데이터 수집
- 최소 50-100 에피소드 수집을 권장합니다
- 더 많은 데이터가 있으면 학습 성능이 향상됩니다

### 5. 중간 저장 활용
- 10 에피소드마다 자동으로 중간 저장됩니다
- 예상치 못한 종료에 대비할 수 있습니다

## 다음 단계

수집된 데이터를 사용하여:

1. **사전 학습**: `train.py`에서 전문가 데이터로 모델 사전 학습
2. **Behavioral Cloning**: 전문가 행동을 모방하는 정책 학습
3. **Imitation Learning**: 전문가 데이터와 강화학습을 결합

자세한 내용은 `train.py`의 사전 학습 기능을 참조하세요.
