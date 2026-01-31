# 사전 학습 가이드 (Phase 2)

## 개요

전문가 데이터를 사용하여 모델을 사전 학습(pretraining)하는 방법입니다. Behavioral Cloning을 통해 초기 정책을 개선할 수 있습니다.

## 사용법

### 기본 사용 (사전 학습 + 메인 학습)

```bash
python train.py \
    --swf path/to/game.swf \
    --expert-data expert_data/expert_data_50ep_20240101_120000.pkl \
    --pretrain-epochs 100
```

### 사전 학습만 수행 (평가용)

```bash
python train.py \
    --swf path/to/game.swf \
    --expert-data expert_data/expert_data_50ep_20240101_120000.pkl \
    --pretrain-epochs 100 \
    --eval-before-pretrain \
    --eval-after-pretrain \
    --skip-training
```

### 전체 옵션

```bash
python train.py \
    --swf path/to/game.swf \
    --expert-data expert_data/expert_data_50ep_20240101_120000.pkl \
    --pretrain-epochs 100 \          # 사전 학습 에폭 수 (기본: 100)
    --pretrain-lr 1e-3 \             # 사전 학습 학습률 (기본: 1e-3)
    --eval-before-pretrain \         # 사전 학습 전 정책 평가
    --eval-after-pretrain \          # 사전 학습 후 정책 평가
    --skip-training                  # 메인 학습 스킵 (사전 학습만)
```

## 단계별 실행

### 1. 사전 학습 전 평가 (선택적)

초기 정책의 성능을 확인합니다:

```bash
python train.py \
    --swf path/to/game.swf \
    --eval-before-pretrain \
    --skip-training
```

### 2. 사전 학습 실행

전문가 데이터로 모델을 사전 학습합니다:

```bash
python train.py \
    --swf path/to/game.swf \
    --expert-data expert_data/expert_data_50ep_20240101_120000.pkl \
    --pretrain-epochs 100 \
    --skip-training
```

### 3. 사전 학습 후 평가

사전 학습된 정책의 성능을 확인합니다:

```bash
python train.py \
    --swf path/to/game.swf \
    --expert-data expert_data/expert_data_50ep_20240101_120000.pkl \
    --pretrain-epochs 100 \
    --eval-after-pretrain \
    --skip-training
```

### 4. 메인 학습 시작

사전 학습된 모델로 PPO 학습을 시작합니다:

```bash
python train.py \
    --swf path/to/game.swf \
    --expert-data expert_data/expert_data_50ep_20240101_120000.pkl \
    --pretrain-epochs 100
```

## 출력 파일

### 체크포인트
- `checkpoints/pretrained_model.pth`: 사전 학습된 모델

### 학습 곡선
- `checkpoints/pretrain_curves.png`: 사전 학습 손실 곡선

## 예상 결과

### 성공적인 사전 학습의 특징

1. **BC Loss 감소**
   - 초기: 2.0~3.0 (랜덤 정책 수준)
   - 최종: 0.5~1.0 (전문가 정책에 가까움)

2. **정책 성능 개선**
   - 사전 학습 전: 평균 보상 -50 ~ -100
   - 사전 학습 후: 평균 보상 -20 ~ 0 (전문가 데이터 품질에 따라 다름)

3. **학습 속도 향상**
   - 사전 학습된 모델은 더 빠르게 수렴
   - 초기 탐색 시간 단축

## 문제 해결

### BC Loss가 감소하지 않을 때

1. **전문가 데이터 품질 확인**
   - 데이터가 충분한가? (최소 50 에피소드)
   - 성공적인 에피소드가 포함되어 있는가?

2. **학습률 조정**
   - 너무 낮으면: `--pretrain-lr 5e-3`
   - 너무 높으면: `--pretrain-lr 5e-4`

3. **에폭 수 증가**
   - `--pretrain-epochs 200` 또는 더 많이

### 사전 학습 후 성능이 개선되지 않을 때

1. **전문가 데이터와 환경 불일치**
   - 전문가 데이터가 현재 환경 설정과 일치하는가?
   - 해상도, 액션 공간 등이 동일한가?

2. **과적합 가능성**
   - 사전 학습 에폭 수를 줄여보세요
   - 더 다양한 전문가 데이터 수집

3. **전문가 데이터 부족**
   - 더 많은 에피소드 수집 (100+)

## 다음 단계

사전 학습이 완료되면:

1. **Phase 3**: 하이브리드 학습 (BC + PPO)
2. **Phase 4**: Fine-tuning (사전 학습된 모델로 PPO 학습)

## 참고

- 사전 학습은 **초기 정책 개선**을 목적으로 합니다
- 완벽한 정책을 만들기보다는 **좋은 시작점**을 제공합니다
- 메인 학습(PPO)에서 추가로 개선됩니다
