"""
PPO 학습 스크립트
"""

import numpy as np
import torch
import time
from datetime import datetime
import os
import matplotlib.pyplot as plt
from environment import SWFGameEnv
from ppo import PPO


class Trainer:
    """PPO 학습 트레이너"""

    def __init__(
        self,
        env,
        ppo_agent,
        max_episodes=1000,
        max_steps_per_episode=1000,
        update_interval=2048,  # 이 스텝마다 PPO 업데이트
        save_interval=50,  # 이 에피소드마다 모델 저장
        log_interval=10,  # 이 에피소드마다 로그 출력
        checkpoint_dir="checkpoints"
    ):
        self.env = env
        self.ppo = ppo_agent
        self.max_episodes = max_episodes
        self.max_steps_per_episode = max_steps_per_episode
        self.update_interval = update_interval
        self.save_interval = save_interval
        self.log_interval = log_interval
        self.checkpoint_dir = checkpoint_dir

        # 체크포인트 디렉토리 생성
        os.makedirs(checkpoint_dir, exist_ok=True)

        # 학습 통계
        self.episode_rewards = []
        self.episode_lengths = []
        self.losses = []

    def train(self):
        """학습 실행"""
        print("=" * 50)
        print("PPO Training Started")
        print("=" * 50)
        print(f"Max episodes: {self.max_episodes}")
        print(f"Max steps per episode: {self.max_steps_per_episode}")
        print(f"Update interval: {self.update_interval}")
        print(f"Device: {self.ppo.device}")
        print("=" * 50)

        global_step = 0
        start_time = time.time()

        for episode in range(1, self.max_episodes + 1):
            # 에피소드 시작
            state = self.env.reset()
            episode_reward = 0
            episode_steps = 0

            for step in range(self.max_steps_per_episode):
                # 액션 선택
                action, log_prob, value = self.ppo.select_action(state)

                # 환경에서 액션 실행
                next_state, reward, done, info = self.env.step(action)

                # 경험 저장
                self.ppo.store_transition(state, action, log_prob, value, reward, done)

                # 상태 업데이트
                state = next_state
                episode_reward += reward
                episode_steps += 1
                global_step += 1

                # PPO 업데이트
                if global_step % self.update_interval == 0:
                    loss_info = self.ppo.update()
                    self.losses.append(loss_info)

                    if episode % self.log_interval == 0:
                        print(f"\n[Step {global_step}] PPO Update:")
                        print(f"  Loss: {loss_info['loss']:.4f}")
                        print(f"  Policy Loss: {loss_info['policy_loss']:.4f}")
                        print(f"  Value Loss: {loss_info['value_loss']:.4f}")
                        print(f"  Entropy: {loss_info['entropy']:.4f}")

                # 에피소드 종료
                if done:
                    break

            # 에피소드 통계 저장
            self.episode_rewards.append(episode_reward)
            self.episode_lengths.append(episode_steps)

            # 로그 출력
            if episode % self.log_interval == 0:
                avg_reward = np.mean(self.episode_rewards[-self.log_interval:])
                avg_length = np.mean(self.episode_lengths[-self.log_interval:])
                elapsed_time = time.time() - start_time

                print(f"\n{'=' * 50}")
                print(f"Episode {episode}/{self.max_episodes}")
                print(f"{'=' * 50}")
                print(f"Episode Reward: {episode_reward:.2f}")
                print(f"Episode Length: {episode_steps}")
                print(f"Avg Reward (last {self.log_interval}): {avg_reward:.2f}")
                print(f"Avg Length (last {self.log_interval}): {avg_length:.1f}")
                print(f"Global Steps: {global_step}")
                print(f"Elapsed Time: {elapsed_time:.1f}s")
                print(f"{'=' * 50}")

            # 모델 저장
            if episode % self.save_interval == 0:
                self.save_checkpoint(episode)

            # 학습 곡선 플롯
            if episode % (self.save_interval * 2) == 0:
                self.plot_training_curves()

        print("\nTraining completed!")
        self.save_checkpoint("final")
        self.plot_training_curves()

    def save_checkpoint(self, episode):
        """체크포인트 저장"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"ppo_episode_{episode}_{timestamp}.pth"
        filepath = os.path.join(self.checkpoint_dir, filename)

        self.ppo.save(filepath)

        # 통계도 함께 저장
        stats_file = os.path.join(self.checkpoint_dir, f"stats_{episode}.npz")
        np.savez(
            stats_file,
            episode_rewards=self.episode_rewards,
            episode_lengths=self.episode_lengths
        )

    def plot_training_curves(self):
        """학습 곡선 플롯"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # Episode Rewards
        axes[0, 0].plot(self.episode_rewards)
        axes[0, 0].set_title('Episode Rewards')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].grid(True)

        # Moving average rewards (window=50)
        if len(self.episode_rewards) >= 50:
            moving_avg = np.convolve(self.episode_rewards, np.ones(50)/50, mode='valid')
            axes[0, 1].plot(moving_avg)
            axes[0, 1].set_title('Moving Average Rewards (window=50)')
            axes[0, 1].set_xlabel('Episode')
            axes[0, 1].set_ylabel('Avg Reward')
            axes[0, 1].grid(True)

        # Episode Lengths
        axes[1, 0].plot(self.episode_lengths)
        axes[1, 0].set_title('Episode Lengths')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Steps')
        axes[1, 0].grid(True)

        # Loss (if available)
        if self.losses:
            loss_values = [loss['loss'] for loss in self.losses]
            axes[1, 1].plot(loss_values)
            axes[1, 1].set_title('Training Loss')
            axes[1, 1].set_xlabel('Update')
            axes[1, 1].set_ylabel('Loss')
            axes[1, 1].grid(True)

        plt.tight_layout()
        plt.savefig(os.path.join(self.checkpoint_dir, 'training_curves.png'))
        plt.close()

        print(f"Training curves saved to {self.checkpoint_dir}/training_curves.png")


def main():
    """메인 함수"""
    # SWF 파일 경로
    swf_file = input("SWF 파일 경로를 입력하세요: ").strip()

    print("\n환경 설정...")

    # 환경 생성
    env = SWFGameEnv(
        swf_file_path=swf_file,
        action_space=['left', 'right', 'up', 'down', 'space', 'noop'],
        frame_skip=4,
        grayscale=True,
        resize_shape=(84, 84)
    )

    # 게임 실행
    env.launch_game()
    time.sleep(5)

    # 관찰 공간 정보
    obs_shape = env.get_observation_shape()
    n_actions = env.n_actions

    print(f"\n환경 정보:")
    print(f"  Observation shape: {obs_shape}")
    print(f"  Number of actions: {n_actions}")

    # PPO 에이전트 생성
    print("\nPPO 에이전트 초기화...")
    ppo = PPO(
        input_shape=obs_shape,
        n_actions=n_actions,
        lr=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        value_coef=0.5,
        entropy_coef=0.01,
    )

    # 트레이너 생성
    trainer = Trainer(
        env=env,
        ppo_agent=ppo,
        max_episodes=1000,
        max_steps_per_episode=1000,
        update_interval=2048,
        save_interval=50,
        log_interval=10
    )

    try:
        # 학습 시작
        trainer.train()
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
        trainer.save_checkpoint("interrupted")
    except Exception as e:
        print(f"\n\nError during training: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("\nClosing environment...")
        env.close()


if __name__ == "__main__":
    main()
