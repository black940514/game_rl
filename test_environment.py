"""
SWF 게임 환경 테스트 스크립트
화면 캡처, 키 이벤트 전송 등을 테스트합니다.
"""

import time
import numpy as np
from environment import SWFGameEnv
import matplotlib.pyplot as plt


def test_screen_capture():
    """화면 캡처 테스트"""
    print("\n" + "=" * 50)
    print("Test 1: 화면 캡처 테스트")
    print("=" * 50)

    # SWF 파일 경로 (실제 경로로 수정 필요)
    swf_file = input("SWF 파일 경로를 입력하세요: ").strip()

    # 환경 생성
    env = SWFGameEnv(
        swf_file_path=swf_file,
        grayscale=True,
        resize_shape=(84, 84)
    )

    try:
        # 게임 실행
        env.launch_game()

        print("\n게임이 실행되었습니다. 5초 후 화면을 캡처합니다...")
        time.sleep(5)

        # 화면 캡처
        print("화면 캡처 중...")
        screenshot = env.capture_screen()

        print(f"캡처 성공! Shape: {screenshot.shape}, dtype: {screenshot.dtype}")
        print(f"Min value: {screenshot.min()}, Max value: {screenshot.max()}")

        # 화면 표시
        plt.figure(figsize=(8, 8))
        if screenshot.shape[-1] == 1:
            plt.imshow(screenshot[:, :, 0], cmap='gray')
        else:
            plt.imshow(screenshot)
        plt.title("Captured Screen")
        plt.axis('off')
        plt.savefig('captured_screen.png')
        print("화면이 'captured_screen.png'로 저장되었습니다.")

        # 연속 캡처 테스트
        print("\n10프레임 연속 캡처 테스트...")
        start_time = time.time()
        for i in range(10):
            screenshot = env.capture_screen()
            print(f"Frame {i+1}/10 captured")
        elapsed = time.time() - start_time
        fps = 10 / elapsed
        print(f"평균 FPS: {fps:.2f}")

        print("\n✓ 화면 캡처 테스트 성공!")
        return True

    except Exception as e:
        print(f"\n✗ 화면 캡처 테스트 실패: {e}")
        import traceback
        traceback.print_exc()
        return False

    finally:
        env.close()


def test_key_events():
    """키 이벤트 전송 테스트"""
    print("\n" + "=" * 50)
    print("Test 2: 키 이벤트 전송 테스트")
    print("=" * 50)

    # SWF 파일 경로
    swf_file = input("SWF 파일 경로를 입력하세요: ").strip()

    # 환경 생성
    env = SWFGameEnv(
        swf_file_path=swf_file,
        action_space=['left', 'right', 'up', 'down', 'space']
    )

    try:
        # 게임 실행
        env.launch_game()

        print("\n게임이 실행되었습니다. 5초 후 키 입력을 시작합니다...")
        time.sleep(5)

        # 각 키 테스트
        test_keys = ['left', 'right', 'up', 'down', 'space']

        for key in test_keys:
            print(f"\n'{key}' 키를 누릅니다...")
            env.send_key(key)
            time.sleep(1)

        print("\n모든 키 입력 완료!")

        # 연속 입력 테스트
        print("\n연속 입력 테스트: 오른쪽 화살표를 5번 누릅니다...")
        for i in range(5):
            env.send_key('right')
            time.sleep(0.5)
            print(f"  {i+1}/5 완료")

        print("\n✓ 키 이벤트 전송 테스트 성공!")
        return True

    except Exception as e:
        print(f"\n✗ 키 이벤트 전송 테스트 실패: {e}")
        import traceback
        traceback.print_exc()
        return False

    finally:
        env.close()


def test_full_integration():
    """전체 통합 테스트 (게임 플레이 시뮬레이션)"""
    print("\n" + "=" * 50)
    print("Test 3: 전체 통합 테스트")
    print("=" * 50)

    # SWF 파일 경로
    swf_file = input("SWF 파일 경로를 입력하세요: ").strip()

    # 환경 생성
    env = SWFGameEnv(
        swf_file_path=swf_file,
        action_space=['left', 'right', 'up', 'down', 'space', 'noop'],
        frame_skip=4,
        grayscale=True,
        resize_shape=(84, 84)
    )

    try:
        # 게임 실행
        env.launch_game()
        time.sleep(5)

        print("\n환경 정보:")
        print(f"  관찰 공간 shape: {env.get_observation_shape()}")
        print(f"  액션 공간 크기: {env.n_actions}")
        print(f"  액션 리스트: {env.action_space}")

        # 초기 상태
        print("\n환경 리셋...")
        obs = env.reset()
        print(f"초기 관찰 shape: {obs.shape}")

        # 랜덤하게 10 스텝 진행
        print("\n10 스텝 동안 랜덤 액션 실행...")
        for step in range(10):
            # 랜덤 액션 선택
            action = np.random.randint(0, env.n_actions)
            action_name = env.action_space[action]

            print(f"\nStep {step+1}/10: Action = {action_name}")

            # 액션 실행
            obs, reward, done, info = env.step(action)

            print(f"  Observation shape: {obs.shape}")
            print(f"  Reward: {reward}")
            print(f"  Done: {done}")

            if done:
                print("  에피소드 종료!")
                break

            time.sleep(0.5)

        print("\n✓ 전체 통합 테스트 성공!")
        return True

    except Exception as e:
        print(f"\n✗ 전체 통합 테스트 실패: {e}")
        import traceback
        traceback.print_exc()
        return False

    finally:
        env.close()


def test_window_detection():
    """윈도우 감지 테스트"""
    print("\n" + "=" * 50)
    print("Test 0: 윈도우 감지 테스트")
    print("=" * 50)

    # SWF 파일 경로
    swf_file = input("SWF 파일 경로를 입력하세요: ").strip()

    env = SWFGameEnv(swf_file_path=swf_file)

    try:
        env.launch_game()
        time.sleep(3)

        print("\n윈도우 정보 찾기...")
        window_info = env.find_window()

        if window_info:
            print("윈도우 감지 성공!")
            print(f"  위치: ({window_info['left']}, {window_info['top']})")
            print(f"  크기: {window_info['width']} x {window_info['height']}")
            return True
        else:
            print("윈도우를 찾을 수 없습니다.")
            return False

    except Exception as e:
        print(f"윈도우 감지 실패: {e}")
        import traceback
        traceback.print_exc()
        return False

    finally:
        env.close()


def main():
    """메인 테스트 함수"""
    print("=" * 50)
    print("SWF 게임 환경 테스트")
    print("=" * 50)

    print("\n어떤 테스트를 실행하시겠습니까?")
    print("0. 윈도우 감지 테스트")
    print("1. 화면 캡처 테스트")
    print("2. 키 이벤트 전송 테스트")
    print("3. 전체 통합 테스트")
    print("4. 모두 실행")

    choice = input("\n선택 (0-4): ").strip()

    if choice == '0':
        test_window_detection()
    elif choice == '1':
        test_screen_capture()
    elif choice == '2':
        test_key_events()
    elif choice == '3':
        test_full_integration()
    elif choice == '4':
        results = []
        results.append(("윈도우 감지", test_window_detection()))
        results.append(("화면 캡처", test_screen_capture()))
        results.append(("키 이벤트 전송", test_key_events()))
        results.append(("전체 통합", test_full_integration()))

        print("\n" + "=" * 50)
        print("테스트 결과 요약")
        print("=" * 50)
        for test_name, result in results:
            status = "✓ 성공" if result else "✗ 실패"
            print(f"{test_name}: {status}")
    else:
        print("잘못된 선택입니다.")


if __name__ == "__main__":
    main()
