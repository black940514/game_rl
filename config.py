"""
하이퍼파라미터 및 환경 설정
"""

import torch


class Config:
    """학습 및 환경 설정"""

    # ==================== 환경 설정 ====================
    # SWF 파일 경로 (실제 경로로 수정 필요)
    SWF_FILE_PATH = "/Users/kimtaeyoun/Personal/game_rl/game.swf"

    # 윈도우 이름
    WINDOW_NAME = "Elmedia Player"

    # 화면 캡처 영역 (None이면 자동 감지)
    # (x, y, width, height) 형식
    SCREEN_REGION = None

    # 액션 공간 정의 (기본 방향 + 대각선 조합)
    ACTION_SPACE = ['left', 'right', 'up', 'down', 'up+right', 'up+left', 'down+right', 'down+left', 'space', 'noop']

    # 화면 전처리
    GRAYSCALE = False  # 그레이스케일 변환 여부 (False: RGB 사용, 색상 정보 보존)
    RESIZE_SHAPE = (160, 160)  # 리사이즈 크기 (더 높은 해상도로 상세 정보 보존)
    FRAME_SKIP = 4  # 프레임 스킵 (액션을 몇 프레임 동안 유지할지)

    # ==================== PPO 하이퍼파라미터 ====================
    # 학습률
    LEARNING_RATE = 3e-4

    # Discount factor (감가율)
    GAMMA = 0.99

    # GAE lambda
    GAE_LAMBDA = 0.95

    # PPO clip epsilon
    CLIP_EPSILON = 0.2

    # Value function coefficient
    VALUE_COEF = 0.5

    # Entropy coefficient (탐험 정도)
    ENTROPY_COEF = 0.01

    # Gradient clipping
    MAX_GRAD_NORM = 0.5

    # Device
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    # ==================== 학습 설정 ====================
    # 최대 에피소드 수
    MAX_EPISODES = 1000

    # 에피소드당 최대 스텝 수
    MAX_STEPS_PER_EPISODE = 1000

    # PPO 업데이트 간격 (이 스텝마다 업데이트)
    UPDATE_INTERVAL = 2048

    # PPO 업데이트 epoch 수
    N_EPOCHS = 4

    # 미니배치 크기
    BATCH_SIZE = 64

    # ==================== 로깅 및 저장 설정 ====================
    # 체크포인트 디렉토리
    CHECKPOINT_DIR = "checkpoints"

    # 모델 저장 간격 (에피소드 단위)
    SAVE_INTERVAL = 50

    # 로그 출력 간격 (에피소드 단위)
    LOG_INTERVAL = 10

    # ==================== 신경망 구조 설정 ====================
    # Hidden layer 크기
    HIDDEN_DIM = 256

    @classmethod
    def print_config(cls):
        """설정 출력"""
        print("=" * 50)
        print("Configuration")
        print("=" * 50)
        print("\n[Environment]")
        print(f"  SWF File: {cls.SWF_FILE_PATH}")
        print(f"  Action Space: {cls.ACTION_SPACE}")
        print(f"  Grayscale: {cls.GRAYSCALE}")
        print(f"  Resize Shape: {cls.RESIZE_SHAPE}")
        print(f"  Frame Skip: {cls.FRAME_SKIP}")

        print("\n[PPO Hyperparameters]")
        print(f"  Learning Rate: {cls.LEARNING_RATE}")
        print(f"  Gamma: {cls.GAMMA}")
        print(f"  GAE Lambda: {cls.GAE_LAMBDA}")
        print(f"  Clip Epsilon: {cls.CLIP_EPSILON}")
        print(f"  Value Coef: {cls.VALUE_COEF}")
        print(f"  Entropy Coef: {cls.ENTROPY_COEF}")
        print(f"  Device: {cls.DEVICE}")

        print("\n[Training]")
        print(f"  Max Episodes: {cls.MAX_EPISODES}")
        print(f"  Max Steps Per Episode: {cls.MAX_STEPS_PER_EPISODE}")
        print(f"  Update Interval: {cls.UPDATE_INTERVAL}")
        print(f"  N Epochs: {cls.N_EPOCHS}")
        print(f"  Batch Size: {cls.BATCH_SIZE}")

        print("\n[Logging]")
        print(f"  Checkpoint Dir: {cls.CHECKPOINT_DIR}")
        print(f"  Save Interval: {cls.SAVE_INTERVAL}")
        print(f"  Log Interval: {cls.LOG_INTERVAL}")
        print("=" * 50)


if __name__ == "__main__":
    Config.print_config()
