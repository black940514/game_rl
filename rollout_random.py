"""
Week 4: 랜덤 정책으로 100 에피소드 굴리기 + 디버그 로그

매 step에서:
- obs 샘플 저장 (가끔)
- reward, done, action 로그
- 에피소드 길이 분포 확인

목표: 학습 이전에 "환경이 믿을만한지" 확정
"""

import os
import time
import json
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict, deque
from datetime import datetime
from environment import SWFGameEnv
import cv2


class RandomPolicyRollout:
    """랜덤 정책으로 에피소드를 실행하고 디버그 정보를 수집"""
    
    def __init__(self, env, num_episodes=100, obs_save_interval=50, log_dir='rollout_logs'):
        """
        Args:
            env: SWFGameEnv 환경 인스턴스
            num_episodes: 실행할 에피소드 수
            obs_save_interval: 몇 스텝마다 obs 샘플을 저장할지
            log_dir: 로그를 저장할 디렉토리
        """
        self.env = env
        self.num_episodes = num_episodes
        self.obs_save_interval = obs_save_interval
        self.log_dir = log_dir
        
        # 로그 디렉토리 생성
        os.makedirs(log_dir, exist_ok=True)
        self.obs_dir = os.path.join(log_dir, 'observations')
        os.makedirs(self.obs_dir, exist_ok=True)
        
        # 통계 수집
        self.episode_lengths = []
        self.episode_rewards = []
        self.step_logs = []  # 모든 스텝의 로그
        
        # 액션 통계
        self.action_counts = defaultdict(int)
        self.reward_stats = {
            'min': float('inf'),
            'max': float('-inf'),
            'sum': 0.0,
            'count': 0
        }
        
        # done 원인 통계
        self.done_reasons = defaultdict(int)
        
        # 타임스탬프
        self.start_time = None
        self.end_time = None
        
    def save_observation(self, obs, episode, step, action_name, reward, done):
        """관찰값 샘플 저장"""
        filename = f"ep{episode:03d}_step{step:04d}_{action_name}_r{reward:.3f}{'_done' if done else ''}.png"
        filepath = os.path.join(self.obs_dir, filename)
        
        # 관찰값을 이미지로 저장 (0~1 범위를 0~255로 변환)
        if obs.ndim == 3 and obs.shape[2] == 1:
            # 그레이스케일
            img = (obs[:, :, 0] * 255).astype(np.uint8)
            cv2.imwrite(filepath, img)
        elif obs.ndim == 3:
            # RGB
            img = (obs * 255).astype(np.uint8)
            cv2.imwrite(filepath, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        else:
            # 2D 그레이스케일
            img = (obs * 255).astype(np.uint8)
            cv2.imwrite(filepath, img)
    
    def log_step(self, episode, step, action_idx, action_name, obs, reward, done, info):
        """스텝 로그 기록"""
        log_entry = {
            'episode': episode,
            'step': step,
            'action_idx': action_idx,
            'action_name': action_name,
            'reward': float(reward),
            'done': bool(done),
            'info': {
                'deaths': info.get('deaths', 0),
                'yellow_collected': info.get('yellow_collected', 0),
                'colors': {k: {'pixels': v.get('pixels', 0), 
                               'center': v.get('center')} 
                          for k, v in info.get('colors', {}).items()}
            },
            'timestamp': time.time()
        }
        
        self.step_logs.append(log_entry)
        
        # 액션 통계
        self.action_counts[action_name] += 1
        
        # 보상 통계
        self.reward_stats['min'] = min(self.reward_stats['min'], reward)
        self.reward_stats['max'] = max(self.reward_stats['max'], reward)
        self.reward_stats['sum'] += reward
        self.reward_stats['count'] += 1
        
        # Done 원인 추적
        if done:
            if info.get('colors', {}).get('red', {}).get('pixels', 0) < 50:
                self.done_reasons['death'] += 1
            elif info.get('colors', {}).get('yellow', {}).get('pixels', 0) < 50:
                self.done_reasons['victory'] += 1
            else:
                self.done_reasons['timeout'] += 1
        
        # 콘솔 출력 (간단한 진행 상황)
        if step % 10 == 0 or done:
            print(f"  Episode {episode:3d}, Step {step:4d}: {action_name:6s} -> "
                  f"Reward: {reward:7.3f}, Done: {done}")
    
    def run_episode(self, episode):
        """단일 에피소드 실행"""
        print(f"\n{'='*60}")
        print(f"Episode {episode+1}/{self.num_episodes}")
        print(f"{'='*60}")
        
        # 리셋
        obs = self.env.reset()
        episode_reward = 0.0
        episode_length = 0
        
        # 에피소드 시작 로그
        print(f"  Reset complete. Observation shape: {obs.shape}")
        
        step_count = 0
        while True:
            # 랜덤 액션 선택
            action_idx = np.random.randint(0, self.env.n_actions)
            action_name = self.env.action_space[action_idx]
            
            # 스텝 실행
            obs, reward, done, info = self.env.step(action_idx)
            
            episode_reward += reward
            episode_length += 1
            step_count += 1
            
            # 로그 기록
            self.log_step(episode, step_count, action_idx, action_name, obs, reward, done, info)
            
            # 관찰값 샘플 저장 (가끔)
            if step_count % self.obs_save_interval == 0 or done:
                self.save_observation(obs, episode, step_count, action_name, reward, done)
            
            # 에피소드 종료
            if done:
                break
        
        # 에피소드 통계 저장
        self.episode_lengths.append(episode_length)
        self.episode_rewards.append(episode_reward)
        
        print(f"\n  Episode {episode+1} finished:")
        print(f"    Length: {episode_length} steps")
        print(f"    Total Reward: {episode_reward:.3f}")
        print(f"    Avg Reward per Step: {episode_reward/episode_length:.6f}")
        
        return episode_length, episode_reward
    
    def run(self):
        """모든 에피소드 실행"""
        print(f"\n{'='*60}")
        print(f"Random Policy Rollout")
        print(f"Episodes: {self.num_episodes}")
        print(f"Observation Save Interval: {self.obs_save_interval} steps")
        print(f"{'='*60}")
        
        self.start_time = time.time()
        
        try:
            for episode in range(self.num_episodes):
                length, reward = self.run_episode(episode)
                
                # 중간 통계 출력 (10 에피소드마다)
                if (episode + 1) % 10 == 0:
                    self.print_intermediate_stats(episode + 1)
        
        except KeyboardInterrupt:
            print("\n\n롤아웃이 중단되었습니다.")
        
        finally:
            self.end_time = time.time()
            self.save_results()
            self.print_final_stats()
            self.plot_statistics()
    
    def print_intermediate_stats(self, num_completed):
        """중간 통계 출력"""
        avg_length = np.mean(self.episode_lengths)
        avg_reward = np.mean(self.episode_rewards)
        std_length = np.std(self.episode_lengths)
        std_reward = np.std(self.episode_rewards)
        
        print(f"\n  [중간 통계] {num_completed} 에피소드 완료:")
        print(f"    평균 길이: {avg_length:.1f} ± {std_length:.1f} steps")
        print(f"    평균 보상: {avg_reward:.3f} ± {std_reward:.3f}")
        print(f"    최소 길이: {min(self.episode_lengths)} steps")
        print(f"    최대 길이: {max(self.episode_lengths)} steps")
    
    def print_final_stats(self):
        """최종 통계 출력"""
        total_time = self.end_time - self.start_time
        
        print(f"\n{'='*60}")
        print(f"최종 통계")
        print(f"{'='*60}")
        print(f"총 에피소드: {len(self.episode_lengths)}")
        print(f"총 스텝: {sum(self.episode_lengths)}")
        print(f"총 실행 시간: {total_time:.1f}초 ({total_time/60:.1f}분)")
        print(f"평균 에피소드 시간: {total_time/len(self.episode_lengths):.2f}초")
        print(f"평균 스텝/초: {sum(self.episode_lengths)/total_time:.1f}")
        
        print(f"\n에피소드 길이:")
        print(f"  평균: {np.mean(self.episode_lengths):.1f} ± {np.std(self.episode_lengths):.1f}")
        print(f"  중앙값: {np.median(self.episode_lengths):.1f}")
        print(f"  최소: {min(self.episode_lengths)}")
        print(f"  최대: {max(self.episode_lengths)}")
        
        print(f"\n에피소드 보상:")
        print(f"  평균: {np.mean(self.episode_rewards):.3f} ± {np.std(self.episode_rewards):.3f}")
        print(f"  중앙값: {np.median(self.episode_rewards):.3f}")
        print(f"  최소: {min(self.episode_rewards):.3f}")
        print(f"  최대: {max(self.episode_rewards):.3f}")
        
        print(f"\n보상 통계 (전체 스텝):")
        if self.reward_stats['count'] > 0:
            avg_reward = self.reward_stats['sum'] / self.reward_stats['count']
            print(f"  평균: {avg_reward:.6f}")
            print(f"  최소: {self.reward_stats['min']:.6f}")
            print(f"  최대: {self.reward_stats['max']:.6f}")
        
        print(f"\n액션 분포:")
        total_actions = sum(self.action_counts.values())
        for action, count in sorted(self.action_counts.items(), key=lambda x: -x[1]):
            percentage = (count / total_actions) * 100
            print(f"  {action:6s}: {count:5d} ({percentage:5.1f}%)")
        
        print(f"\nDone 원인:")
        for reason, count in sorted(self.done_reasons.items(), key=lambda x: -x[1]):
            percentage = (count / len(self.episode_lengths)) * 100
            print(f"  {reason:10s}: {count:3d} ({percentage:5.1f}%)")
    
    def plot_statistics(self):
        """통계 시각화"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 1. 에피소드 길이 분포
        ax = axes[0, 0]
        ax.hist(self.episode_lengths, bins=30, edgecolor='black', alpha=0.7)
        ax.axvline(np.mean(self.episode_lengths), color='r', linestyle='--', 
                   label=f'평균: {np.mean(self.episode_lengths):.1f}')
        ax.axvline(np.median(self.episode_lengths), color='g', linestyle='--', 
                   label=f'중앙값: {np.median(self.episode_lengths):.1f}')
        ax.set_xlabel('에피소드 길이 (steps)')
        ax.set_ylabel('빈도')
        ax.set_title('에피소드 길이 분포')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 2. 에피소드 보상 분포
        ax = axes[0, 1]
        ax.hist(self.episode_rewards, bins=30, edgecolor='black', alpha=0.7)
        ax.axvline(np.mean(self.episode_rewards), color='r', linestyle='--', 
                   label=f'평균: {np.mean(self.episode_rewards):.3f}')
        ax.axvline(np.median(self.episode_rewards), color='g', linestyle='--', 
                   label=f'중앙값: {np.median(self.episode_rewards):.3f}')
        ax.set_xlabel('에피소드 보상')
        ax.set_ylabel('빈도')
        ax.set_title('에피소드 보상 분포')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 3. 에피소드 길이 시계열
        ax = axes[1, 0]
        ax.plot(self.episode_lengths, 'b-', alpha=0.6, linewidth=1)
        ax.axhline(np.mean(self.episode_lengths), color='r', linestyle='--', 
                   label=f'평균: {np.mean(self.episode_lengths):.1f}')
        ax.set_xlabel('에피소드')
        ax.set_ylabel('길이 (steps)')
        ax.set_title('에피소드 길이 시계열')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 4. 에피소드 보상 시계열
        ax = axes[1, 1]
        ax.plot(self.episode_rewards, 'g-', alpha=0.6, linewidth=1)
        ax.axhline(np.mean(self.episode_rewards), color='r', linestyle='--', 
                   label=f'평균: {np.mean(self.episode_rewards):.3f}')
        ax.set_xlabel('에피소드')
        ax.set_ylabel('보상')
        ax.set_title('에피소드 보상 시계열')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # 저장
        plot_path = os.path.join(self.log_dir, 'statistics.png')
        plt.savefig(plot_path, dpi=150)
        print(f"\n통계 그래프 저장: {plot_path}")
        
        # 화면에 표시
        plt.show()
    
    def save_results(self):
        """결과를 JSON으로 저장"""
        results = {
            'metadata': {
                'num_episodes': len(self.episode_lengths),
                'total_steps': sum(self.episode_lengths),
                'start_time': datetime.fromtimestamp(self.start_time).isoformat(),
                'end_time': datetime.fromtimestamp(self.end_time).isoformat(),
                'duration_seconds': self.end_time - self.start_time,
                'obs_save_interval': self.obs_save_interval
            },
            'episode_statistics': {
                'lengths': self.episode_lengths,
                'rewards': self.episode_rewards,
                'mean_length': float(np.mean(self.episode_lengths)),
                'std_length': float(np.std(self.episode_lengths)),
                'mean_reward': float(np.mean(self.episode_rewards)),
                'std_reward': float(np.std(self.episode_rewards)),
            },
            'step_statistics': {
                'total_steps': self.reward_stats['count'],
                'min_reward': float(self.reward_stats['min']),
                'max_reward': float(self.reward_stats['max']),
                'mean_reward': float(self.reward_stats['sum'] / self.reward_stats['count']) if self.reward_stats['count'] > 0 else 0.0
            },
            'action_distribution': dict(self.action_counts),
            'done_reasons': dict(self.done_reasons)
        }
        
        # JSON 저장
        json_path = os.path.join(self.log_dir, 'results.json')
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"결과 JSON 저장: {json_path}")
        
        # 스텝 로그 저장 (큰 파일이므로 선택적)
        if len(self.step_logs) < 10000:  # 10k 스텝 이하일 때만 저장
            log_path = os.path.join(self.log_dir, 'step_logs.json')
            with open(log_path, 'w', encoding='utf-8') as f:
                json.dump(self.step_logs, f, indent=2, ensure_ascii=False)
            print(f"스텝 로그 저장: {log_path}")
        else:
            print(f"스텝 로그가 너무 큽니다 ({len(self.step_logs)} entries). JSON 저장을 건너뜁니다.")


def main():
    """메인 함수"""
    import argparse
    
    parser = argparse.ArgumentParser(description='랜덤 정책으로 에피소드 롤아웃')
    parser.add_argument('--swf', type=str, default='/Users/kimtaeyoun/Personal/game_rl/game.swf',
                       help='SWF 파일 경로')
    parser.add_argument('--episodes', type=int, default=100,
                       help='실행할 에피소드 수')
    parser.add_argument('--obs-interval', type=int, default=50,
                       help='관찰값 샘플 저장 간격 (스텝)')
    parser.add_argument('--screen-region', type=str, default=None,
                       help='화면 영역 JSON 파일 경로 (선택적)')
    parser.add_argument('--frame-skip', type=int, default=4,
                       help='프레임 스킵')
    parser.add_argument('--log-dir', type=str, default='rollout_logs',
                       help='로그 저장 디렉토리')
    
    args = parser.parse_args()
    
    # 화면 영역 로드 (있는 경우)
    screen_region = None
    if args.screen_region and os.path.exists(args.screen_region):
        with open(args.screen_region, 'r') as f:
            screen_region = json.load(f)
        print(f"화면 영역 로드: {screen_region}")
    
    # 환경 생성
    print("환경 초기화 중...")
    env = SWFGameEnv(
        swf_file_path=args.swf,
        screen_region=screen_region,
        action_space=['left', 'right', 'up', 'down', 'up+right', 'up+left', 'down+right', 'down+left', 'noop'],
        frame_skip=args.frame_skip,
        grayscale=True,
        resize_shape=(84, 84)
    )
    
    print(f"관찰 공간 shape: {env.get_observation_shape()}")
    print(f"액션 공간 크기: {env.n_actions}")
    print(f"액션 리스트: {env.action_space}")
    
    # 롤아웃 실행
    rollout = RandomPolicyRollout(
        env=env,
        num_episodes=args.episodes,
        obs_save_interval=args.obs_interval,
        log_dir=args.log_dir
    )
    
    try:
        rollout.run()
    finally:
        env.close()


if __name__ == "__main__":
    main()
