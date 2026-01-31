# 하이브리드 학습 가이드 (Phase 3)

## 개요

하이브리드 학습은 Behavioral Cloning(BC)과 PPO를 결합한 학습 방법입니다. 초기에는 전문가 데이터로 가이드를 받고, 점진적으로 순수 PPO로 전환합니다.

## 작동 원리

### BC 계수 스케줄링

```
에피소드 1-50:   bc_coef = 0.3 (BC 손실 강하게 적용)
에피소드 51-100: bc_coef = 0.0 (순수 PPO)
```

BC 계수는 선형 또는 지수적으로 감소합니다:
- **선형 감소**: `bc_coef = initial_coef * (1 - progress) + final_coef * progress`
- **지수 감소**: `bc_coef = initial_coef * (final_coef / initial_coef) ^ progress`

### 손실 함수

```
Total Loss = Policy Loss + Value Loss + Entropy Loss + bc_coef * BC Loss
```

- **Policy Loss**: PPO clipped surrogate objective
- **Value Loss**: Value function MSE loss
- **Entropy Loss**: 탐험을 위한 엔트로피 보너스
- **BC Loss**: 전문가 액션과 예측 액션의 Cross-entropy loss

## 사용법

### 기본 사용 (하이브리드 학습)

```bash
python train.py \
    --swf path/to/game.swf \
    --hybrid-expert-data expert_data/expert_data_50ep_20240101_120000.pkl \
    --bc-warmup-episodes 50 \
    --bc-initial-coef 0.3
```

### 전체 옵션

```bash
python train.py \
    --swf path/to/game.swf \
    --hybrid-expert-data expert_data/expert_data_50ep_20240101_120000.pkl \
    --bc-warmup-episodes 50 \        # BC 사용 기간 (기본: 50)
    --bc-initial-coef 0.3 \          # 초기 BC 계수 (기본: 0.3)
    --bc-final-coef 0.0 \            # 최종 BC 계수 (기본: 0.0)
    --bc-decay-type linear           # 감소 방식: linear 또는 exponential
```

### 사전 학습 + 하이브리드 학습

```bash
# 1. 사전 학습
python train.py \
    --swf path/to/game.swf \
    --expert-data expert_data/expert_data_50ep_20240101_120000.pkl \
    --pretrain-epochs 100 \
    --skip-training

# 2. 하이브리드 학습 (사전 학습된 모델 사용)
python train.py \
    --swf path/to/game.swf \
    --hybrid-expert-data expert_data/expert_data_50ep_20240101_120000.pkl \
    --bc-warmup-episodes 50 \
    --bc-initial-coef 0.3
```

## BC 계수 스케줄 예시

### 선형 감소 (기본)

```
에피소드 1:  bc_coef = 0.300
에피소드 10: bc_coef = 0.240
에피소드 25: bc_coef = 0.150
에피소드 50: bc_coef = 0.000
에피소드 51+: bc_coef = 0.000 (순수 PPO)
```

### 지수 감소

```
에피소드 1:  bc_coef = 0.300
에피소드 10: bc_coef = 0.237
에피소드 25: bc_coef = 0.150
에피소드 50: bc_coef = 0.000
에피소드 51+: bc_coef = 0.000 (순수 PPO)
```

## 출력 예시

### 학습 로그

```
[Step 2048] PPO Update (Episode 10, BC Coef: 0.240):
  Loss: 0.5234
  Policy Loss: 0.1234
  Value Loss: 0.2345
  BC Loss: 0.1234
  Entropy: 0.0421

[Step 4096] PPO Update (Episode 25, BC Coef: 0.150):
  Loss: 0.4567
  Policy Loss: 0.1123
  Value Loss: 0.2234
  BC Loss: 0.0890
  Entropy: 0.0320

[Step 6144] PPO Update (Episode 51, BC Coef: 0.000):
  Loss: 0.3456
  Policy Loss: 0.0987
  Value Loss: 0.1987
  Entropy: 0.0482
```

## 하이퍼파라미터 튜닝

### BC Warmup Episodes

- **너무 짧음 (10-20)**: 전문가 가이드를 충분히 받지 못함
- **적절함 (50-100)**: 전문가 가이드와 자율 학습의 균형
- **너무 김 (200+)**: 전문가에 과도하게 의존, 탐험 부족

### BC Initial Coef

- **낮음 (0.1-0.2)**: BC 영향이 약함, 빠른 전환
- **적절함 (0.3-0.5)**: BC와 PPO의 균형
- **높음 (0.6-1.0)**: BC에 과도하게 의존, PPO 학습 방해

### BC Final Coef

- **0.0 (기본)**: 완전히 순수 PPO로 전환
- **0.01-0.05**: 약한 BC 손실 유지 (장기 가이드)

## 예상 효과

### 성공적인 하이브리드 학습의 특징

1. **초기 성능 향상**
   - 에피소드 1-50: BC 손실로 빠른 개선
   - 평균 보상이 빠르게 증가

2. **부드러운 전환**
   - 에피소드 50 이후: 순수 PPO로 자연스럽게 전환
   - 성능이 계속 개선되거나 유지

3. **최종 성능**
   - 순수 PPO보다 더 빠른 수렴
   - 더 높은 최종 성능

## 문제 해결

### BC Loss가 너무 높을 때

- BC 계수를 낮추세요: `--bc-initial-coef 0.2`
- Warmup 기간을 줄이세요: `--bc-warmup-episodes 30`

### BC Loss가 너무 낮을 때

- BC 계수를 높이세요: `--bc-initial-coef 0.5`
- Warmup 기간을 늘리세요: `--bc-warmup-episodes 100`

### 성능이 개선되지 않을 때

1. **전문가 데이터 품질 확인**
   - 데이터가 충분한가?
   - 성공적인 에피소드가 포함되어 있는가?

2. **BC 스케줄 조정**
   - Warmup 기간 조정
   - 초기 계수 조정
   - 감소 방식 변경 (linear ↔ exponential)

3. **사전 학습 추가**
   - Phase 2의 사전 학습을 먼저 수행
   - 사전 학습된 모델로 하이브리드 학습 시작

## 비교: 순수 PPO vs 하이브리드 학습

| 항목 | 순수 PPO | 하이브리드 학습 |
|------|----------|----------------|
| 초기 성능 | 낮음 | 높음 (BC 가이드) |
| 수렴 속도 | 느림 | 빠름 |
| 탐험 | 많음 | 적절함 |
| 최종 성능 | 보통 | 높음 (일반적으로) |
| 안정성 | 보통 | 높음 |

## 다음 단계

하이브리드 학습이 완료되면:

1. **평가**: 학습된 모델의 성능 평가
2. **Fine-tuning**: 필요시 추가 학습
3. **하이퍼파라미터 튜닝**: 더 나은 성능을 위한 조정

## 참고

- 하이브리드 학습은 **초기 학습 단계**에 특히 유용합니다
- 전문가 데이터가 많을수록 더 효과적입니다
- BC 계수는 **점진적으로 감소**해야 합니다 (급격한 변화는 불안정)
