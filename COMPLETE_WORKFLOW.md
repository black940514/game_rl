# 완전한 학습 워크플로우 가이드

## 개요

전문가 데이터 수집부터 Fine-tuning까지의 완전한 워크플로우를 안내합니다.

## 전체 파이프라인

```
Phase 1: 데이터 수집
    ↓
Phase 2: 사전 학습 (선택적)
    ↓
Phase 3: 하이브리드 학습 (선택적)
    ↓
Phase 4: Fine-tuning
    ↓
평가 및 배포
```

## 단계별 실행

### Phase 1: 전문가 데이터 수집

**목적**: 게임을 직접 플레이하면서 state-action 쌍 수집

```bash
python collect_expert_data.py \
    --episodes 50 \
    --min-reward -50.0 \
    --save-dir expert_data
```

**결과**: `expert_data/expert_data_50ep_YYYYMMDD_HHMMSS.pkl`

**팁**:
- 성공적인 에피소드 위주로 수집
- 최소 50-100 에피소드 권장
- 다양한 상황 포함 (초반, 중반, 후반)

### Phase 2: 사전 학습 (선택적)

**목적**: 전문가 데이터로 초기 정책 학습

```bash
python train.py \
    --swf path/to/game.swf \
    --expert-data expert_data/expert_data_50ep_20240101_120000.pkl \
    --pretrain-epochs 100 \
    --skip-training
```

**결과**: `checkpoints/pretrained_model.pth`

**평가 (선택적)**:
```bash
python train.py \
    --swf path/to/game.swf \
    --expert-data expert_data/expert_data_50ep_20240101_120000.pkl \
    --pretrain-epochs 100 \
    --eval-before-pretrain \
    --eval-after-pretrain \
    --skip-training
```

### Phase 3: 하이브리드 학습 (선택적)

**목적**: BC 손실과 PPO를 결합하여 학습 (BC 점진적 감소)

```bash
python train.py \
    --swf path/to/game.swf \
    --load-checkpoint checkpoints/pretrained_model.pth \
    --hybrid-expert-data expert_data/expert_data_50ep_20240101_120000.pkl \
    --bc-warmup-episodes 50 \
    --bc-initial-coef 0.3 \
    --bc-final-coef 0.0 \
    --max-episodes 200
```

**또는 사전 학습 없이**:
```bash
python train.py \
    --swf path/to/game.swf \
    --hybrid-expert-data expert_data/expert_data_50ep_20240101_120000.pkl \
    --bc-warmup-episodes 50 \
    --bc-initial-coef 0.3 \
    --max-episodes 200
```

**결과**: `checkpoints/ppo_episode_200_YYYYMMDD_HHMMSS.pth`

### Phase 4: Fine-tuning

**목적**: 사전 학습된 모델로 추가 학습 (BC 손실 작은 가중치로 유지)

```bash
python train.py \
    --swf path/to/game.swf \
    --load-checkpoint checkpoints/ppo_episode_200_20240101_120000.pth \
    --hybrid-expert-data expert_data/expert_data_50ep_20240101_120000.pkl \
    --finetune-mode \
    --finetune-bc-coef 0.01 \
    --max-episodes 500
```

**또는 순수 PPO Fine-tuning**:
```bash
python train.py \
    --swf path/to/game.swf \
    --load-checkpoint checkpoints/ppo_episode_200_20240101_120000.pth \
    --max-episodes 500
```

**결과**: `checkpoints/ppo_episode_500_YYYYMMDD_HHMMSS.pth`

## 빠른 시작 (최소 워크플로우)

사전 학습과 하이브리드 학습을 건너뛰고 바로 Fine-tuning:

```bash
# 1. 데이터 수집
python collect_expert_data.py --episodes 50

# 2. 사전 학습
python train.py \
    --swf path/to/game.swf \
    --expert-data expert_data/expert_data_50ep_*.pkl \
    --pretrain-epochs 100 \
    --skip-training

# 3. Fine-tuning
python train.py \
    --swf path/to/game.swf \
    --load-checkpoint checkpoints/pretrained_model.pth \
    --hybrid-expert-data expert_data/expert_data_50ep_*.pkl \
    --finetune-mode \
    --finetune-bc-coef 0.01
```

## 권장 설정

### 초보자용 (안정적)

```bash
# Phase 1: 많은 데이터 수집
python collect_expert_data.py --episodes 100 --min-reward 0.0

# Phase 2: 충분한 사전 학습
python train.py \
    --expert-data expert_data/expert_data_100ep_*.pkl \
    --pretrain-epochs 200 \
    --skip-training

# Phase 4: 보수적인 Fine-tuning
python train.py \
    --load-checkpoint checkpoints/pretrained_model.pth \
    --hybrid-expert-data expert_data/expert_data_100ep_*.pkl \
    --finetune-mode \
    --finetune-bc-coef 0.01 \
    --max-episodes 1000
```

### 고급 사용자용 (빠른 학습)

```bash
# Phase 1: 최소 데이터
python collect_expert_data.py --episodes 50

# Phase 2: 빠른 사전 학습
python train.py \
    --expert-data expert_data/expert_data_50ep_*.pkl \
    --pretrain-epochs 50 \
    --skip-training

# Phase 3: 하이브리드 학습
python train.py \
    --load-checkpoint checkpoints/pretrained_model.pth \
    --hybrid-expert-data expert_data/expert_data_50ep_*.pkl \
    --bc-warmup-episodes 30 \
    --bc-initial-coef 0.2 \
    --max-episodes 100

# Phase 4: 순수 PPO Fine-tuning
python train.py \
    --load-checkpoint checkpoints/ppo_episode_100_*.pth \
    --max-episodes 500
```

## 각 Phase의 역할

### Phase 1: 데이터 수집
- **역할**: 전문가 행동 데이터 수집
- **필요 시간**: 1-2시간 (50-100 에피소드)
- **결과**: `.pkl` 파일

### Phase 2: 사전 학습
- **역할**: 전문가 정책 모방 학습
- **필요 시간**: 10-30분 (100 에폭)
- **결과**: 초기 정책 개선

### Phase 3: 하이브리드 학습
- **역할**: BC와 PPO 결합, 점진적 전환
- **필요 시간**: 1-3시간 (50-200 에피소드)
- **결과**: 안정적인 초기 학습

### Phase 4: Fine-tuning
- **역할**: 추가 학습 및 성능 향상
- **필요 시간**: 2-10시간 (200-1000 에피소드)
- **결과**: 최종 정책

## 체크포인트 관리

### 체크포인트 파일명 규칙

- `pretrained_model.pth`: 사전 학습 모델
- `ppo_episode_N_YYYYMMDD_HHMMSS.pth`: 에피소드 N의 모델
- `ppo_episode_final_YYYYMMDD_HHMMSS.pth`: 최종 모델

### 체크포인트 선택 가이드

1. **최고 성능 모델**: `stats_N.npz`에서 평균 보상이 가장 높은 에피소드
2. **최신 모델**: 가장 최근 타임스탬프
3. **안정적인 모델**: 보상 분산이 작은 에피소드

## 평가

학습된 모델 평가:

```bash
python evaluate.py \
    --checkpoint checkpoints/ppo_episode_final_*.pth \
    --swf path/to/game.swf \
    --episodes 10
```

## 문제 해결

### 각 Phase에서 실패할 때

1. **Phase 1 실패**: 더 많은 에피소드 수집, 더 나은 플레이
2. **Phase 2 실패**: 더 많은 사전 학습 에폭, 더 나은 전문가 데이터
3. **Phase 3 실패**: BC 계수 조정, 더 긴 warmup 기간
4. **Phase 4 실패**: BC 계수 조정, 더 많은 에피소드

### 성능이 기대에 못 미칠 때

1. **더 많은 전문가 데이터 수집**
2. **각 Phase를 더 오래 실행**
3. **하이퍼파라미터 튜닝**
4. **환경 설정 확인** (해상도, 액션 공간 등)

## 다음 단계

학습이 완료되면:

1. **모델 평가**: `evaluate.py`로 성능 확인
2. **하이퍼파라미터 튜닝**: 더 나은 성능을 위한 조정
3. **배포**: 학습된 모델을 실제 게임에 적용
