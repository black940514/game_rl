"""
PPO 학습 스크립트
"""

import numpy as np
import torch
import torch.nn.functional as F
import time
from datetime import datetime
import os
import pickle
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
        checkpoint_dir="checkpoints",
        expert_data=None,  # 전문가 데이터 (하이브리드 학습용)
        bc_schedule=None  # BC 계수 스케줄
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
        
        # 사전 학습 통계
        self.pretrain_losses = []
        
        # 하이브리드 학습 설정
        self.expert_data = expert_data
        if expert_data is not None:
            expert_states, expert_actions = expert_data
            self.ppo.set_expert_data(expert_states, expert_actions)
        
        # BC 스케줄 설정
        if bc_schedule is None:
            bc_schedule = {
                'warmup_episodes': 50,
                'initial_coef': 0.3,
                'final_coef': 0.0,
                'decay_type': 'linear'  # 'linear' or 'exponential'
            }
        self.bc_schedule = bc_schedule

    def compute_bc_coef(self, episode):
        """
        현재 에피소드에 대한 BC 계수 계산
        
        Args:
            episode: 현재 에피소드 번호
            
        Returns:
            bc_coef: BC 손실 가중치
        """
        schedule = self.bc_schedule
        warmup_episodes = schedule['warmup_episodes']
        initial_coef = schedule['initial_coef']
        final_coef = schedule['final_coef']
        decay_type = schedule.get('decay_type', 'linear')
        
        # Fine-tuning 모드: 일정한 BC 계수 유지 (initial_coef == final_coef)
        if abs(initial_coef - final_coef) < 1e-6 and initial_coef > 0:
            # 일정한 BC 계수 (Fine-tuning 모드)
            return initial_coef
        
        if episode <= warmup_episodes:
            # Warmup 기간: 점진적으로 감소
            progress = (episode - 1) / warmup_episodes
            
            if decay_type == 'linear':
                # 선형 감소
                bc_coef = initial_coef * (1 - progress) + final_coef * progress
            elif decay_type == 'exponential':
                # 지수 감소
                if initial_coef > 0 and final_coef > 0:
                    bc_coef = initial_coef * (final_coef / initial_coef) ** progress
                else:
                    bc_coef = initial_coef * (1 - progress) + final_coef * progress
            else:
                # 기본값: 선형 감소
                bc_coef = initial_coef * (1 - progress) + final_coef * progress
        else:
            # Warmup 이후: 최종 BC 계수 (0.0이면 순수 PPO)
            bc_coef = final_coef
        
        return max(0.0, bc_coef)  # 음수 방지
    
    def train(self):
        """학습 실행"""
        print("=" * 50)
        print("PPO Training Started")
        print("=" * 50)
        print(f"Max episodes: {self.max_episodes}")
        print(f"Max steps per episode: {self.max_steps_per_episode}")
        print(f"Update interval: {self.update_interval}")
        print(f"Device: {self.ppo.device}")
        
        # 하이브리드 학습 정보 출력
        if self.expert_data is not None:
            print(f"\n하이브리드 학습 모드:")
            print(f"  BC Warmup Episodes: {self.bc_schedule['warmup_episodes']}")
            print(f"  Initial BC Coef: {self.bc_schedule['initial_coef']}")
            print(f"  Final BC Coef: {self.bc_schedule['final_coef']}")
            print(f"  Decay Type: {self.bc_schedule.get('decay_type', 'linear')}")
        else:
            print(f"\n순수 PPO 모드")
        
        print("=" * 50)

        global_step = 0
        start_time = time.time()

        for episode in range(1, self.max_episodes + 1):
            # BC 계수 계산
            bc_coef = self.compute_bc_coef(episode)
            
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

                # PPO 업데이트 (BC 손실 포함)
                if global_step % self.update_interval == 0:
                    loss_info = self.ppo.update(
                        expert_data=self.expert_data,
                        bc_coef=bc_coef
                    )
                    self.losses.append(loss_info)

                    if episode % self.log_interval == 0:
                        print(f"\n[Step {global_step}] PPO Update (Episode {episode}, BC Coef: {bc_coef:.3f}):")
                        print(f"  Loss: {loss_info['loss']:.4f}")
                        print(f"  Policy Loss: {loss_info['policy_loss']:.4f}")
                        print(f"  Value Loss: {loss_info['value_loss']:.4f}")
                        if bc_coef > 0.0:
                            print(f"  BC Loss: {loss_info['bc_loss']:.4f}")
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
    
    def load_expert_data(self, expert_data_path):
        """
        전문가 데이터 로드
        
        Args:
            expert_data_path: 전문가 데이터 파일 경로 (.pkl)
            
        Returns:
            (states, actions): 전문가 상태와 액션 배열
        """
        print(f"\n전문가 데이터 로드 중: {expert_data_path}")
        
        with open(expert_data_path, 'rb') as f:
            data = pickle.load(f)
        
        # 데이터 형식 확인 및 변환
        if 'states' in data and 'actions' in data:
            # 전체 데이터가 하나의 배열로 저장된 경우
            states = data['states']
            actions = data['actions']
        elif 'episode_states' in data and 'episode_actions' in data:
            # 에피소드별로 저장된 경우
            states = np.concatenate(data['episode_states'], axis=0)
            actions = np.concatenate(data['episode_actions'], axis=0)
        else:
            raise ValueError("전문가 데이터 형식이 올바르지 않습니다.")
        
        print(f"  로드된 데이터:")
        print(f"    총 스텝 수: {len(states)}")
        print(f"    상태 shape: {states.shape}")
        print(f"    액션 shape: {actions.shape}")
        print(f"    액션 공간: {data.get('action_space', 'Unknown')}")
        
        return states, actions
    
    def pretrain_with_expert_data(
        self, 
        expert_data_path, 
        n_epochs=100, 
        batch_size=64, 
        lr=1e-3,
        save_checkpoint=True
    ):
        """
        전문가 데이터로 사전 학습 (Behavioral Cloning)
        
        Args:
            expert_data_path: 전문가 데이터 파일 경로
            n_epochs: 사전 학습 에폭 수
            batch_size: 배치 크기
            lr: 학습률
            save_checkpoint: 사전 학습 후 체크포인트 저장 여부
        """
        print("\n" + "=" * 60)
        print("사전 학습 시작 (Behavioral Cloning)")
        print("=" * 60)
        
        # 전문가 데이터 로드
        expert_states, expert_actions = self.load_expert_data(expert_data_path)
        
        # 데이터 검증
        if len(expert_states) == 0:
            raise ValueError("전문가 데이터가 비어있습니다!")
        
        if len(expert_states) != len(expert_actions):
            raise ValueError(f"상태와 액션의 개수가 일치하지 않습니다: {len(expert_states)} vs {len(expert_actions)}")
        
        print(f"\n사전 학습 설정:")
        print(f"  에폭 수: {n_epochs}")
        print(f"  배치 크기: {batch_size}")
        print(f"  학습률: {lr}")
        print(f"  총 배치 수: {len(expert_states) // batch_size}")
        print("=" * 60)
        
        # 옵티마이저 설정 (사전 학습용, 더 높은 학습률)
        pretrain_optimizer = torch.optim.Adam(self.ppo.model.parameters(), lr=lr)
        
        # 모델을 학습 모드로 설정
        self.ppo.model.train()
        
        # Tensor로 변환
        expert_states_tensor = torch.FloatTensor(expert_states).to(self.ppo.device)
        expert_actions_tensor = torch.LongTensor(expert_actions).to(self.ppo.device)
        
        # 사전 학습 시작
        start_time = time.time()
        
        for epoch in range(1, n_epochs + 1):
            epoch_loss = 0
            n_batches = 0
            
            # 데이터 셔플
            indices = np.arange(len(expert_states))
            np.random.shuffle(indices)
            
            # 미니배치로 학습
            for start_idx in range(0, len(expert_states), batch_size):
                end_idx = min(start_idx + batch_size, len(expert_states))
                batch_indices = indices[start_idx:end_idx]
                
                # 배치 데이터
                batch_states = expert_states_tensor[batch_indices]
                batch_actions = expert_actions_tensor[batch_indices]
                
                # Forward pass
                logits, _ = self.ppo.model.forward(batch_states)
                
                # Behavioral Cloning 손실 (Cross-entropy)
                bc_loss = F.cross_entropy(logits, batch_actions)
                
                # 역전파
                pretrain_optimizer.zero_grad()
                bc_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.ppo.model.parameters(), max_norm=1.0)
                pretrain_optimizer.step()
                
                epoch_loss += bc_loss.item()
                n_batches += 1
            
            # 에폭 평균 손실
            avg_loss = epoch_loss / n_batches
            self.pretrain_losses.append(avg_loss)
            
            # 로그 출력 (10 에폭마다)
            if epoch % 10 == 0 or epoch == 1:
                elapsed_time = time.time() - start_time
                print(f"  Epoch {epoch:3d}/{n_epochs} | BC Loss: {avg_loss:.4f} | Time: {elapsed_time:.1f}s")
        
        elapsed_time = time.time() - start_time
        print("\n" + "=" * 60)
        print("사전 학습 완료!")
        print("=" * 60)
        print(f"총 소요 시간: {elapsed_time:.1f}s")
        print(f"최종 BC Loss: {self.pretrain_losses[-1]:.4f}")
        print(f"초기 BC Loss: {self.pretrain_losses[0]:.4f}")
        print(f"손실 감소: {self.pretrain_losses[0] - self.pretrain_losses[-1]:.4f}")
        print("=" * 60)
        
        # 사전 학습 곡선 저장
        if len(self.pretrain_losses) > 0:
            self.plot_pretrain_curves()
        
        # 체크포인트 저장
        if save_checkpoint:
            checkpoint_path = os.path.join(self.checkpoint_dir, "pretrained_model.pth")
            self.ppo.save(checkpoint_path)
            print(f"\n사전 학습 모델 저장: {checkpoint_path}")
    
    def plot_pretrain_curves(self):
        """사전 학습 곡선 플롯"""
        if len(self.pretrain_losses) == 0:
            return
        
        plt.figure(figsize=(10, 6))
        plt.plot(self.pretrain_losses)
        plt.title('Pretraining Loss (Behavioral Cloning)')
        plt.xlabel('Epoch')
        plt.ylabel('BC Loss')
        plt.grid(True)
        
        filepath = os.path.join(self.checkpoint_dir, 'pretrain_curves.png')
        plt.savefig(filepath)
        plt.close()
        
        print(f"사전 학습 곡선 저장: {filepath}")
    
    def evaluate_initial_policy(self, n_episodes=10, deterministic=True):
        """
        초기 정책 평가 (사전 학습 전/후 비교용)
        
        Args:
            n_episodes: 평가할 에피소드 수
            deterministic: 결정적 정책 사용 여부
            
        Returns:
            dict: 평가 통계
        """
        print("\n" + "=" * 60)
        print("초기 정책 평가")
        print("=" * 60)
        
        self.ppo.model.eval()
        
        episode_rewards = []
        episode_lengths = []
        
        with torch.no_grad():
            for episode in range(1, n_episodes + 1):
                state = self.env.reset()
                episode_reward = 0
                episode_steps = 0
                done = False
                
                while not done and episode_steps < self.max_steps_per_episode:
                    # 액션 선택
                    action, _, _ = self.ppo.select_action(state, deterministic=deterministic)
                    
                    # 환경에서 액션 실행
                    next_state, reward, done, info = self.env.step(action)
                    
                    state = next_state
                    episode_reward += reward
                    episode_steps += 1
                
                episode_rewards.append(episode_reward)
                episode_lengths.append(episode_steps)
                
                if episode % 5 == 0:
                    print(f"  Episode {episode}/{n_episodes} | Reward: {episode_reward:.2f} | Length: {episode_steps}")
        
        # 통계 계산
        stats = {
            'mean_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'min_reward': np.min(episode_rewards),
            'max_reward': np.max(episode_rewards),
            'mean_length': np.mean(episode_lengths),
            'std_length': np.std(episode_lengths),
            'episode_rewards': episode_rewards,
            'episode_lengths': episode_lengths
        }
        
        print("\n" + "=" * 60)
        print("평가 결과:")
        print("=" * 60)
        print(f"평균 보상: {stats['mean_reward']:.2f} ± {stats['std_reward']:.2f}")
        print(f"최소 보상: {stats['min_reward']:.2f}")
        print(f"최대 보상: {stats['max_reward']:.2f}")
        print(f"평균 길이: {stats['mean_length']:.1f} ± {stats['std_length']:.1f}")
        print("=" * 60)
        
        return stats


def main():
    """메인 함수"""
    import argparse
    
    parser = argparse.ArgumentParser(description="PPO 학습 스크립트")
    parser.add_argument(
        '--swf', type=str, default=None,
        help='SWF 파일 경로 (입력하지 않으면 프롬프트 표시)'
    )
    parser.add_argument(
        '--expert-data', type=str, default=None,
        help='전문가 데이터 파일 경로 (.pkl) - 사전 학습용'
    )
    parser.add_argument(
        '--pretrain-epochs', type=int, default=100,
        help='사전 학습 에폭 수 (기본: 100)'
    )
    parser.add_argument(
        '--pretrain-lr', type=float, default=1e-3,
        help='사전 학습 학습률 (기본: 1e-3)'
    )
    parser.add_argument(
        '--eval-before-pretrain', action='store_true',
        help='사전 학습 전 초기 정책 평가'
    )
    parser.add_argument(
        '--eval-after-pretrain', action='store_true',
        help='사전 학습 후 정책 평가'
    )
    parser.add_argument(
        '--skip-training', action='store_true',
        help='사전 학습만 수행하고 메인 학습 스킵'
    )
    parser.add_argument(
        '--bc-warmup-episodes', type=int, default=50,
        help='BC 손실을 사용할 에피소드 수 (기본: 50)'
    )
    parser.add_argument(
        '--bc-initial-coef', type=float, default=0.3,
        help='초기 BC 손실 가중치 (기본: 0.3)'
    )
    parser.add_argument(
        '--bc-final-coef', type=float, default=0.0,
        help='최종 BC 손실 가중치 (기본: 0.0, 순수 PPO)'
    )
    parser.add_argument(
        '--bc-decay-type', type=str, default='linear',
        choices=['linear', 'exponential'],
        help='BC 계수 감소 방식 (기본: linear)'
    )
    parser.add_argument(
        '--hybrid-expert-data', type=str, default=None,
        help='하이브리드 학습용 전문가 데이터 파일 경로 (.pkl)'
    )
    parser.add_argument(
        '--load-checkpoint', type=str, default=None,
        help='사전 학습된 모델 체크포인트 파일 경로 (.pth) - Fine-tuning용'
    )
    parser.add_argument(
        '--finetune-bc-coef', type=float, default=0.0,
        help='Fine-tuning 시 BC 손실 가중치 (기본: 0.0, BC 비활성화)'
    )
    parser.add_argument(
        '--finetune-mode', action='store_true',
        help='Fine-tuning 모드 활성화 (BC 손실을 작은 가중치로 유지)'
    )
    parser.add_argument(
        '--max-episodes', type=int, default=1000,
        help='최대 학습 에피소드 수 (기본: 1000)'
    )
    
    args = parser.parse_args()
    
    # SWF 파일 경로
    if args.swf:
        swf_file = args.swf
    else:
        swf_file = input("SWF 파일 경로를 입력하세요: ").strip()

    print("\n환경 설정...")

    # 환경 생성
    env = SWFGameEnv(
        swf_file_path=swf_file,
        action_space=['left', 'right', 'up', 'down', 'up+right', 'up+left', 'down+right', 'down+left', 'space', 'noop'],
        frame_skip=4,
        grayscale=False,  # RGB 사용 (색상 정보 보존)
        resize_shape=(160, 160)  # 더 높은 해상도로 상세 정보 보존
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
    
    # 사전 학습된 모델 로드 (Fine-tuning용)
    if args.load_checkpoint:
        if os.path.exists(args.load_checkpoint):
            print(f"\n사전 학습된 모델 로드 중: {args.load_checkpoint}")
            ppo.load(args.load_checkpoint)
            print("✅ 모델 로드 완료!")
        else:
            print(f"\n⚠️ 경고: 체크포인트 파일을 찾을 수 없습니다: {args.load_checkpoint}")
            print("랜덤 초기화된 모델로 시작합니다.")

    # 전문가 데이터 로드 (하이브리드 학습용)
    expert_data = None
    if args.hybrid_expert_data:
        if os.path.exists(args.hybrid_expert_data):
            print(f"\n하이브리드 학습용 전문가 데이터 로드 중: {args.hybrid_expert_data}")
            with open(args.hybrid_expert_data, 'rb') as f:
                expert_data_dict = pickle.load(f)
            
            # 데이터 형식 확인 및 변환
            if 'states' in expert_data_dict and 'actions' in expert_data_dict:
                expert_data = (expert_data_dict['states'], expert_data_dict['actions'])
            elif 'episode_states' in expert_data_dict and 'episode_actions' in expert_data_dict:
                expert_states = np.concatenate(expert_data_dict['episode_states'], axis=0)
                expert_actions = np.concatenate(expert_data_dict['episode_actions'], axis=0)
                expert_data = (expert_states, expert_actions)
            else:
                print(f"⚠️ 경고: 전문가 데이터 형식이 올바르지 않습니다.")
                expert_data = None
            
            if expert_data is not None:
                print(f"  로드 완료: {len(expert_data[0])} 샘플")
        else:
            print(f"⚠️ 경고: 전문가 데이터 파일을 찾을 수 없습니다: {args.hybrid_expert_data}")
    
    # BC 스케줄 설정
    # Fine-tuning 모드인 경우 BC 손실을 작은 가중치로 유지
    if args.finetune_mode:
        # Fine-tuning 모드: BC 손실을 작은 가중치로 일정하게 유지
        finetune_bc_coef = args.finetune_bc_coef if args.finetune_bc_coef > 0 else 0.01
        bc_schedule = {
            'warmup_episodes': 1000,  # 전체 에피소드 동안 유지
            'initial_coef': finetune_bc_coef,
            'final_coef': finetune_bc_coef,  # 일정하게 유지
            'decay_type': 'linear'  # 감소하지 않음 (일정)
        }
        print(f"\n🔧 Fine-tuning 모드 활성화:")
        print(f"  BC 손실 가중치: {finetune_bc_coef:.3f} (일정하게 유지)")
        if expert_data is None:
            print(f"  ⚠️ 경고: 전문가 데이터가 없으면 BC 손실이 적용되지 않습니다.")
            print(f"  --hybrid-expert-data 옵션을 추가하세요.")
    else:
        # 일반 하이브리드 학습 모드
        bc_schedule = {
            'warmup_episodes': args.bc_warmup_episodes,
            'initial_coef': args.bc_initial_coef,
            'final_coef': args.bc_final_coef,
            'decay_type': args.bc_decay_type
        }
    
    # 트레이너 생성
    trainer = Trainer(
        env=env,
        ppo_agent=ppo,
        max_episodes=args.max_episodes,
        max_steps_per_episode=1000,
        update_interval=2048,
        save_interval=50,
        log_interval=10,
        expert_data=expert_data,
        bc_schedule=bc_schedule
    )

    try:
        # 사전 학습 전 평가 (선택적)
        if args.eval_before_pretrain:
            print("\n[사전 학습 전] 초기 정책 평가 중...")
            stats_before = trainer.evaluate_initial_policy(n_episodes=10)
        
        # 사전 학습 (전문가 데이터가 제공된 경우)
        if args.expert_data:
            if not os.path.exists(args.expert_data):
                print(f"\n⚠️ 경고: 전문가 데이터 파일을 찾을 수 없습니다: {args.expert_data}")
                print("사전 학습을 건너뜁니다.")
            else:
                trainer.pretrain_with_expert_data(
                    expert_data_path=args.expert_data,
                    n_epochs=args.pretrain_epochs,
                    lr=args.pretrain_lr,
                    save_checkpoint=True
                )
                
                # 사전 학습 후 평가 (선택적)
                if args.eval_after_pretrain:
                    print("\n[사전 학습 후] 정책 평가 중...")
                    stats_after = trainer.evaluate_initial_policy(n_episodes=10)
                    
                    # 비교 출력
                    if args.eval_before_pretrain:
                        print("\n" + "=" * 60)
                        print("사전 학습 전/후 비교")
                        print("=" * 60)
                        print(f"평균 보상:")
                        print(f"  사전 학습 전: {stats_before['mean_reward']:.2f} ± {stats_before['std_reward']:.2f}")
                        print(f"  사전 학습 후: {stats_after['mean_reward']:.2f} ± {stats_after['std_reward']:.2f}")
                        improvement = stats_after['mean_reward'] - stats_before['mean_reward']
                        print(f"  개선: {improvement:+.2f} ({improvement/stats_before['mean_reward']*100:+.1f}%)")
                        print("=" * 60)
        
        # 메인 학습 (스킵하지 않은 경우)
        if not args.skip_training:
            print("\n메인 학습 시작...")
            trainer.train()
        else:
            print("\n메인 학습을 건너뜁니다 (--skip-training 옵션)")
            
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
