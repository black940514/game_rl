"""
학습된 모델 평가 스크립트
"""

import numpy as np
import torch
import time
from environment import SWFGameEnv
from ppo import PPO


def evaluate(env, ppo_agent, n_episodes=10, deterministic=True, render=True):
    """
    학습된 에이전트 평가

    Args:
        env: 게임 환경
        ppo_agent: PPO 에이전트
        n_episodes: 평가할 에피소드 수
        deterministic: 결정론적 정책 사용 여부
        render: 렌더링 여부
    """
    episode_rewards = []
    episode_lengths = []

    print("=" * 50)
    print(f"Evaluating agent for {n_episodes} episodes")
    print(f"Deterministic: {deterministic}")
    print("=" * 50)

    for episode in range(1, n_episodes + 1):
        state = env.reset()
        episode_reward = 0
        episode_steps = 0
        done = False

        print(f"\nEpisode {episode}/{n_episodes}")

        while not done:
            # 액션 선택
            action, _, _ = ppo_agent.select_action(state, deterministic=deterministic)

            # 환경에서 액션 실행
            state, reward, done, info = env.step(action)

            episode_reward += reward
            episode_steps += 1

            if render:
                env.render()
                time.sleep(0.05)  # 관찰을 위한 약간의 딜레이

        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_steps)

        print(f"  Reward: {episode_reward:.2f}")
        print(f"  Steps: {episode_steps}")

    # 통계 출력
    print("\n" + "=" * 50)
    print("Evaluation Results")
    print("=" * 50)
    print(f"Average Reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"Average Length: {np.mean(episode_lengths):.1f} ± {np.std(episode_lengths):.1f}")
    print(f"Max Reward: {np.max(episode_rewards):.2f}")
    print(f"Min Reward: {np.min(episode_rewards):.2f}")
    print("=" * 50)

    return {
        'episode_rewards': episode_rewards,
        'episode_lengths': episode_lengths,
        'mean_reward': np.mean(episode_rewards),
        'std_reward': np.std(episode_rewards),
        'mean_length': np.mean(episode_lengths),
        'std_length': np.std(episode_lengths)
    }


def main():
    """메인 함수"""
    print("학습된 모델 평가 스크립트")
    print("=" * 50)

    # 모델 경로 입력
    model_path = input("모델 체크포인트 경로를 입력하세요: ").strip()

    # SWF 파일 경로 입력
    swf_file = input("SWF 파일 경로를 입력하세요: ").strip()

    # 평가 에피소드 수
    n_episodes = int(input("평가할 에피소드 수를 입력하세요 (기본: 10): ").strip() or "10")

    # 환경 생성
    print("\n환경 생성 중...")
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

    # PPO 에이전트 생성 및 로드
    print("\n모델 로드 중...")
    ppo = PPO(
        input_shape=obs_shape,
        n_actions=n_actions
    )
    ppo.load(model_path)

    try:
        # 평가 실행
        results = evaluate(
            env=env,
            ppo_agent=ppo,
            n_episodes=n_episodes,
            deterministic=True,
            render=True
        )

        # 결과 저장 (선택사항)
        save_results = input("\n결과를 저장하시겠습니까? (y/n): ").strip().lower()
        if save_results == 'y':
            import json
            output_file = "evaluation_results.json"
            with open(output_file, 'w') as f:
                json.dump({
                    'model_path': model_path,
                    'n_episodes': n_episodes,
                    'mean_reward': results['mean_reward'],
                    'std_reward': results['std_reward'],
                    'mean_length': results['mean_length'],
                    'std_length': results['std_length']
                }, f, indent=2)
            print(f"결과가 {output_file}에 저장되었습니다.")

    except KeyboardInterrupt:
        print("\n\n평가가 사용자에 의해 중단되었습니다.")
    except Exception as e:
        print(f"\n\n평가 중 오류 발생: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("\n환경 종료 중...")
        env.close()


if __name__ == "__main__":
    main()
