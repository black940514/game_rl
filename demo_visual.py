"""
시각적 데모 스크립트 - World's Hardest Game
실시간으로 게임 화면과 색상 감지 결과를 표시합니다.
"""
import numpy as np
import cv2
import time
import matplotlib.pyplot as plt
from environment import SWFGameEnv


def visualize_colors(rgb_image, colors):
    """
    색상 감지 결과를 시각화

    Args:
        rgb_image: 원본 RGB 이미지
        colors: detect_colors()의 결과
    """
    # 이미지 복사
    vis = rgb_image.copy()

    # 각 색상의 중심에 원 그리기
    color_map = {
        'red': (255, 0, 0),
        'blue': (0, 0, 255),
        'yellow': (255, 255, 0),
        'green': (0, 255, 0),
    }

    for color_name, color_info in colors.items():
        if color_info['center'] is not None:
            center = color_info['center']
            pixels = color_info['pixels']
            rgb_color = color_map.get(color_name, (255, 255, 255))

            # 중심에 원 그리기
            cv2.circle(vis, center, 10, rgb_color, 2)

            # 텍스트 표시
            text = f"{color_name}: {pixels}px"
            cv2.putText(vis, text, (center[0] + 15, center[1]),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, rgb_color, 1)

    return vis


def run_demo(episodes=3, steps_per_episode=100, action_mode='random'):
    """
    시각적 데모 실행

    Args:
        episodes: 실행할 에피소드 수
        steps_per_episode: 에피소드당 최대 스텝
        action_mode: 'random' (랜덤 액션) 또는 'manual' (수동 조작)
    """
    print("=" * 60)
    print("Visual Demo - World's Hardest Game")
    print("=" * 60)

    # 환경 생성
    env = SWFGameEnv(
        swf_file_path='/Users/kimtaeyoun/Personal/game_rl/game.swf',
        action_space=['left', 'right', 'up', 'down', 'noop'],
        frame_skip=2,  # 더 빠른 시각화를 위해 frame_skip 줄임
        grayscale=True,
        resize_shape=(84, 84)
    )

    try:
        # 게임 실행
        print("\n게임을 실행합니다...")
        env.launch_game()
        time.sleep(5)

        # Matplotlib 창 설정
        plt.ion()
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        ax_game, ax_detection = axes

        for episode in range(episodes):
            print(f"\n{'=' * 60}")
            print(f"Episode {episode + 1}/{episodes}")
            print("=" * 60)

            # 환경 리셋
            observation = env.reset()
            print(f"Initial yellow pixels: {env.initial_yellow_pixels}")

            total_reward = 0
            done = False
            step = 0

            while not done and step < steps_per_episode:
                # 액션 선택
                if action_mode == 'random':
                    action = np.random.randint(0, env.n_actions)
                else:
                    # 수동 조작 (TODO: 키보드 입력)
                    action = 4  # noop

                action_name = env.action_space[action]

                # 액션 실행 전 화면 캡처 (시각화용)
                _, rgb_before = env.capture_screen(return_rgb=True)
                colors_before = env.detect_colors(rgb_before)

                # 액션 실행
                observation, reward, done, info = env.step(action)
                total_reward += reward
                step += 1

                # 정보 출력
                print(f"\nStep {step}/{steps_per_episode}")
                print(f"  Action: {action_name}")
                print(f"  Reward: {reward:.3f} (Total: {total_reward:.3f})")
                print(f"  Yellow pixels: {info['colors']['yellow']['pixels']}")
                print(f"  Red pixels: {info['colors']['red']['pixels']}")
                print(f"  Deaths: {info['deaths']}")
                print(f"  Done: {done}")

                # 시각화
                vis_image = visualize_colors(rgb_before, colors_before)

                # 그레이스케일 관찰값 표시
                obs_display = observation[:, :, 0] if observation.ndim == 3 else observation

                # 이미지 업데이트
                ax_game.clear()
                ax_game.imshow(cv2.cvtColor(rgb_before, cv2.COLOR_RGB2BGR))
                ax_game.set_title(f"Game Screen (Step {step})")
                ax_game.axis('off')

                ax_detection.clear()
                ax_detection.imshow(cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR))
                ax_detection.set_title(f"Color Detection\nReward: {reward:.3f} | Total: {total_reward:.3f}")
                ax_detection.axis('off')

                plt.suptitle(f"Episode {episode + 1} | Action: {action_name} | Deaths: {info['deaths']}")
                plt.pause(0.1)

                # 에피소드 종료 시 잠시 대기
                if done:
                    print(f"\n{'=' * 60}")
                    print(f"Episode {episode + 1} finished!")
                    print(f"Total reward: {total_reward:.3f}")
                    print(f"Total steps: {step}")
                    print(f"Total deaths: {info['deaths']}")
                    print("=" * 60)
                    time.sleep(2)

            # 에피소드 간 대기
            if episode < episodes - 1:
                print("\nNext episode in 3 seconds...")
                time.sleep(3)

        plt.ioff()
        plt.show()

        print("\n" + "=" * 60)
        print("Demo completed!")
        print("=" * 60)

    except KeyboardInterrupt:
        print("\n\nDemo interrupted by user.")
    except Exception as e:
        print(f"\n\nError during demo: {e}")
        import traceback
        traceback.print_exc()
    finally:
        env.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Visual Demo for World\'s Hardest Game')
    parser.add_argument('--episodes', type=int, default=3, help='Number of episodes')
    parser.add_argument('--steps', type=int, default=100, help='Steps per episode')
    parser.add_argument('--mode', type=str, default='random', choices=['random', 'manual'],
                       help='Action mode: random or manual')

    args = parser.parse_args()

    run_demo(
        episodes=args.episodes,
        steps_per_episode=args.steps,
        action_mode=args.mode
    )
