# Fine-tuning 가이드 (Phase 4)

## 개요

Fine-tuning은 사전 학습된 모델을 기반으로 추가 학습을 수행하는 방법입니다. BC 손실을 작은 가중치로 선택적으로 유지하여 전문가 가이드를 장기적으로 활용할 수 있습니다.

## 사용 시나리오

### 시나리오 1: 사전 학습 → Fine-tuning

```bash
# 1. 사전 학습
python train.py \
    --swf path/to/game.swf \
    --expert-data expert_data/expert_data_50ep_20240101_120000.pkl \
    --pretrain-epochs 100 \
    --skip-training

# 2. Fine-tuning (사전 학습된 모델 사용)
python train.py \
    --swf path/to/game.swf \
    --load-checkpoint checkpoints/pretrained_model.pth \
    --hybrid-expert-data expert_data/expert_data_50ep_20240101_120000.pkl \
    --finetune-mode \
    --finetune-bc-coef 0.01
```

### 시나리오 2: 하이브리드 학습 → Fine-tuning

```bash
# 1. 하이브리드 학습
python train.py \
    --swf path/to/game.swf \
    --hybrid-expert-data expert_data/expert_data_50ep_20240101_120000.pkl \
    --bc-warmup-episodes 50 \
    --bc-initial-coef 0.3

# 2. Fine-tuning (학습된 모델 계속 학습)
python train.py \
    --swf path/to/game.swf \
    --load-checkpoint checkpoints/ppo_episode_100_20240101_120000.pth \
    --hybrid-expert-data expert_data/expert_data_50ep_20240101_120000.pkl \
    --finetune-mode \
    --finetune-bc-coef 0.01
```

## 사용법

### 기본 Fine-tuning

```bash
python train.py \
    --swf path/to/game.swf \
    --load-checkpoint checkpoints/pretrained_model.pth \
    --hybrid-expert-data expert_data/expert_data_50ep_20240101_120000.pkl \
    --finetune-mode \
    --finetune-bc-coef 0.01
```

### Fine-tuning 옵션

```bash
python train.py \
    --swf path/to/game.swf \
    --load-checkpoint checkpoints/pretrained_model.pth \
    --hybrid-expert-data expert_data/expert_data_50ep_20240101_120000.pkl \
    --finetune-mode \                    # Fine-tuning 모드 활성화
    --finetune-bc-coef 0.01 \            # BC 손실 가중치 (기본: 0.01)
    --max-episodes 500                   # 추가 학습 에피소드 수
```

## BC 손실 가중치 선택

### 권장 값

| 상황 | BC Coef | 설명 |
|------|---------|------|
| **순수 Fine-tuning** | 0.0 | BC 손실 없이 순수 PPO |
| **약한 가이드** | 0.005-0.01 | 전문가 가이드를 약하게 유지 |
| **중간 가이드** | 0.01-0.05 | 전문가 가이드를 적당히 유지 |
| **강한 가이드** | 0.05-0.1 | 전문가 가이드를 강하게 유지 (비권장) |

### 선택 기준

1. **순수 Fine-tuning (0.0)**
   - 사전 학습이 잘 되었을 때
   - 전문가 데이터와 환경이 많이 다를 때
   - 더 많은 탐험이 필요할 때

2. **약한 가이드 (0.005-0.01)**
   - 전문가 가이드를 장기적으로 유지하고 싶을 때
   - 정책이 전문가에서 벗어나는 것을 방지하고 싶을 때
   - **권장**: 대부분의 경우

3. **중간 가이드 (0.01-0.05)**
   - 전문가 데이터가 매우 품질이 좋을 때
   - 환경이 안정적일 때

## 작동 원리

### Fine-tuning 모드

Fine-tuning 모드에서는 BC 계수가 **일정하게 유지**됩니다:

```
에피소드 1:   bc_coef = 0.01
에피소드 100: bc_coef = 0.01
에피소드 500: bc_coef = 0.01
```

### 손실 함수

```
Total Loss = Policy Loss + Value Loss + Entropy Loss + 0.01 * BC Loss
```

BC 손실이 작은 가중치로 계속 적용되어:
- 전문가 정책에서 크게 벗어나지 않음
- 동시에 PPO로 계속 개선 가능

## 전체 워크플로우 예시

### 완전한 파이프라인

```bash
# Phase 1: 데이터 수집
python collect_expert_data.py \
    --episodes 50 \
    --min-reward -50.0

# Phase 2: 사전 학습
python train.py \
    --swf path/to/game.swf \
    --expert-data expert_data/expert_data_50ep_20240101_120000.pkl \
    --pretrain-epochs 100 \
    --skip-training

# Phase 3: 하이브리드 학습 (선택적)
python train.py \
    --swf path/to/game.swf \
    --load-checkpoint checkpoints/pretrained_model.pth \
    --hybrid-expert-data expert_data/expert_data_50ep_20240101_120000.pkl \
    --bc-warmup-episodes 50 \
    --bc-initial-coef 0.3 \
    --max-episodes 200

# Phase 4: Fine-tuning
python train.py \
    --swf path/to/game.swf \
    --load-checkpoint checkpoints/ppo_episode_200_20240101_120000.pth \
    --hybrid-expert-data expert_data/expert_data_50ep_20240101_120000.pkl \
    --finetune-mode \
    --finetune-bc-coef 0.01 \
    --max-episodes 500
```

## 예상 효과

### Fine-tuning의 장점

1. **안정적인 학습**
   - 사전 학습된 모델로 시작하여 안정적
   - 전문가 가이드로 정책이 크게 벗어나지 않음

2. **지속적인 개선**
   - PPO로 계속 개선 가능
   - 전문가보다 더 나은 성능 달성 가능

3. **빠른 수렴**
   - 좋은 시작점에서 시작하여 빠른 수렴

### BC 손실의 역할

- **bc_coef = 0.0**: 순수 PPO, 완전한 자율 학습
- **bc_coef = 0.01**: 약한 가이드, 전문가에서 크게 벗어나지 않음
- **bc_coef = 0.05**: 중간 가이드, 전문가 정책에 더 가까움

## 문제 해결

### Fine-tuning 후 성능이 개선되지 않을 때

1. **BC 계수 조정**
   - 너무 높으면: `--finetune-bc-coef 0.005` (낮추기)
   - 너무 낮으면: `--finetune-bc-coef 0.02` (높이기)

2. **학습률 조정**
   - Fine-tuning은 더 낮은 학습률이 필요할 수 있음
   - `ppo.py`에서 `lr=1e-4`로 설정 고려

3. **사전 학습 품질 확인**
   - 사전 학습된 모델이 충분히 좋은지 확인
   - 필요시 더 많은 사전 학습 에폭

### BC 손실이 너무 강할 때

- BC 계수를 낮추거나 0.0으로 설정
- 전문가 데이터가 현재 환경과 맞지 않을 수 있음

## 비교: 하이브리드 학습 vs Fine-tuning

| 항목 | 하이브리드 학습 | Fine-tuning |
|------|----------------|-------------|
| BC 계수 | 점진적 감소 (0.3 → 0.0) | 일정 유지 (0.01) |
| 목적 | 초기 가이드 후 자율 학습 | 장기 가이드 유지 |
| 사용 시기 | 초기 학습 단계 | 추가 학습 단계 |
| 탐험 | 많음 (BC 감소 후) | 적당함 (BC 유지) |

## 권장 워크플로우

1. **Phase 1**: 전문가 데이터 수집 (50-100 에피소드)
2. **Phase 2**: 사전 학습 (100 에폭)
3. **Phase 3**: 하이브리드 학습 (50-100 에피소드, BC 0.3 → 0.0)
4. **Phase 4**: Fine-tuning (200+ 에피소드, BC 0.01 유지)

또는 간단하게:

1. **Phase 1**: 전문가 데이터 수집
2. **Phase 2**: 사전 학습
3. **Phase 4**: Fine-tuning (BC 0.01)

## 참고

- Fine-tuning은 **추가 학습** 단계입니다
- 사전 학습이나 하이브리드 학습 후에 사용하는 것이 좋습니다
- BC 계수는 **작게 유지**하는 것이 일반적으로 더 효과적입니다 (0.005-0.01)
- 필요에 따라 BC 계수를 0.0으로 설정하여 순수 PPO로 전환할 수 있습니다
