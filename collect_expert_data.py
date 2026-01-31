"""
전문가 데이터 수집 스크립트
게임을 직접 플레이하면서 state-action 쌍을 저장
"""

import numpy as np
import pickle
import time
import argparse
import os
from datetime import datetime
from collections import deque
import cv2

from environment import SWFGameEnv
from config import Config


class ExpertDataCollector:
    """전문가 플레이 데이터 수집기"""
    
    def __init__(self, env, save_dir="expert_data", min_episode_reward=-100):
        """
        Args:
            env: SWFGameEnv 환경 인스턴스
            save_dir: 데이터 저장 디렉토리
            min_episode_reward: 저장할 최소 에피소드 보상 (필터링용)
        """
        self.env = env
        self.save_dir = save_dir
        self.min_episode_reward = min_episode_reward
        
        # 저장 디렉토리 생성
        os.makedirs(save_dir, exist_ok=True)
        
        # 액션 매핑 (키보드 입력 -> 액션 인덱스)
        self.action_map = {
            'left': 0,
            'right': 1,
            'up': 2,
            'down': 3,
            'up+right': 4,
            'up+left': 5,
            'down+right': 6,
            'down+left': 7,
            'space': 8,
            'noop': 9
        }
        
        # 현재 누른 키 추적 (대각선 이동용)
        self.pressed_keys = set()
        
        print(f"Expert Data Collector initialized")
        print(f"Action space: {env.action_space}")
        print(f"Save directory: {save_dir}")
        print(f"Min episode reward: {min_episode_reward}")
    
    def _get_keyboard_action(self):
        """
        키보드 입력을 받아서 액션 인덱스로 변환
        macOS에서 작동하도록 구현
        
        Returns:
            action_idx: 액션 인덱스 또는 -1 (종료), 기본값은 noop
        """
        try:
            import sys
            import select
            import tty
            import termios
            
            # 비블로킹 입력 설정
            if not sys.stdin.isatty():
                return self.action_map['noop']
            
            old_settings = termios.tcgetattr(sys.stdin)
            try:
                tty.setcbreak(sys.stdin.fileno())
                
                # 키 입력 확인 (비블로킹, 10ms)
                if select.select([sys.stdin], [], [], 0.01)[0]:
                    key = sys.stdin.read(1)
                    
                    # ESC 또는 'q'로 종료
                    if key == '\x1b':
                        # ESC 시퀀스인지 확인
                        if select.select([sys.stdin], [], [], 0.01)[0]:
                            key2 = sys.stdin.read(1)
                            if key2 == '[':
                                if select.select([sys.stdin], [], [], 0.01)[0]:
                                    key3 = sys.stdin.read(1)
                                    if key3 == 'A':  # Up
                                        return self.action_map['up']
                                    elif key3 == 'B':  # Down
                                        return self.action_map['down']
                                    elif key3 == 'C':  # Right
                                        return self.action_map['right']
                                    elif key3 == 'D':  # Left
                                        return self.action_map['left']
                        else:
                            # 단독 ESC
                            return -1
                    elif key == 'q' or key == 'Q':
                        return -1
                    # 일반 키 처리
                    elif key == 'w' or key == 'W':
                        return self.action_map['up']
                    elif key == 's' or key == 'S':
                        return self.action_map['down']
                    elif key == 'a' or key == 'A':
                        return self.action_map['left']
                    elif key == 'd' or key == 'D':
                        return self.action_map['right']
                    elif key == ' ':
                        return self.action_map['space']
                    elif key == '\n' or key == '\r':
                        return self.action_map['noop']
                
                # 입력 없으면 noop
                return self.action_map['noop']
            finally:
                termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
            
        except Exception as e:
            # 에러 발생 시 noop 반환
            return self.action_map['noop']
    
    def collect_episode(self, episode_num, show_preview=True):
        """
        단일 에피소드 데이터 수집
        
        Args:
            episode_num: 에피소드 번호
            show_preview: 화면 미리보기 표시 여부
            
        Returns:
            (states, actions, rewards, done, cleared): 수집된 데이터 또는 None (저장 안 함)
            cleared: 게임 클리어 여부 (True면 1 스테이지 클리어)
        """
        print(f"\n{'='*60}")
        print(f"Episode {episode_num} 시작")
        print(f"{'='*60}")
        print("조작법:")
        print("  WASD 또는 방향키: 이동")
        print("  Space: 점프/액션")
        print("  Q 또는 ESC: 종료")
        print(f"{'='*60}\n")
        
        # 환경 리셋
        state = self.env.reset()
        episode_states = []
        episode_actions = []
        episode_rewards = []
        episode_dones = []
        
        # 현재 누른 키 추적 (대각선 이동용)
        current_keys = set()
        
        # 게임 클리어 여부 추적
        game_cleared = False
        
        # 화면 변화 감지용 (스테이지 클리어 감지)
        prev_frame = None
        frame_change_threshold = 0.3  # 화면 변화 임계값 (30% 이상 변화 시 클리어로 간주)
        
        total_reward = 0
        step = 0
        done = False
        
        # 화면 미리보기 창 생성
        if show_preview:
            cv2.namedWindow("Expert Play - Press Q to quit", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Expert Play - Press Q to quit", 640, 480)
            cv2.setWindowProperty("Expert Play - Press Q to quit", cv2.WND_PROP_TOPMOST, 1)  # 항상 위에 표시
            
            # 첫 화면 즉시 표시 (지연 없이)
            try:
                _, rgb_image = self.env.capture_screen(return_rgb=True)
                prev_frame = rgb_image.copy()  # 화면 변화 감지용 초기 프레임 저장
                display_img = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
                display_img = cv2.resize(display_img, (640, 480))
                cv2.putText(display_img, "Ready - Press WASD to play", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow("Expert Play - Press Q to quit", display_img)
                cv2.waitKey(1)  # 창이 표시되도록 강제 업데이트
            except Exception as e:
                print(f"⚠️ 초기 화면 표시 오류: {e}")
                prev_frame = None
        
        try:
            while not done and step < 2000:  # 최대 스텝 제한
                # 환경에서 RGB 이미지 가져오기 (화면 표시 및 변화 감지용)
                rgb_image = None
                if show_preview:
                    try:
                        _, rgb_image = self.env.capture_screen(return_rgb=True)
                        
                        # 화면 변화 감지 (스테이지 클리어 감지)
                        if prev_frame is not None and step > 5:  # 초기 프레임 제외
                            # 그레이스케일로 변환하여 비교 (계산 속도 향상)
                            current_gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
                            prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_RGB2GRAY)
                            
                            # 프레임 차이 계산
                            frame_diff = cv2.absdiff(current_gray, prev_gray)
                            diff_ratio = np.sum(frame_diff > 30) / (frame_diff.shape[0] * frame_diff.shape[1])
                            
                            # 화면이 크게 바뀌었는지 확인 (임계값 이상 변화)
                            if diff_ratio > frame_change_threshold:
                                print(f"\n🎉 화면 크게 변화 감지! (변화율: {diff_ratio*100:.1f}%)")
                                print(f"   스테이지 클리어로 간주합니다.")
                                game_cleared = True
                                done = True
                                # 클리어 시 창 닫기
                                cv2.destroyAllWindows()
                                # 클리어 시 루프 종료
                                break
                        
                        # 현재 프레임 저장 (다음 비교용)
                        prev_frame = rgb_image.copy()
                        
                        # 화면 표시
                        # RGB -> BGR 변환 (OpenCV 표시용)
                        display_img = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
                        # 리사이즈하여 표시
                        display_img = cv2.resize(display_img, (640, 480))
                    except Exception as e:
                        # RGB 이미지 가져오기 실패 시 프레임 스택에서 추출
                        print(f"⚠️ RGB 이미지 가져오기 실패, 프레임 스택에서 추출: {e}")
                        try:
                            # 프레임 스택에서 첫 번째 프레임만 표시
                            is_grayscale = self.env.grayscale
                            frame_stack_size = self.env.frame_stack_size
                            
                            if len(state.shape) == 3:
                                h, w, c = state.shape
                                
                                if is_grayscale:
                                    # 그레이스케일: (H, W, 4) -> 첫 1채널만 사용
                                    if c >= frame_stack_size:
                                        display_frame = state[:, :, 0:1]
                                    else:
                                        display_frame = state[:, :, 0:1] if c > 0 else state
                                else:
                                    # RGB: (H, W, 12) -> 첫 3채널만 사용
                                    if c >= frame_stack_size * 3:
                                        display_frame = state[:, :, 0:3]
                                    elif c == 3:
                                        display_frame = state
                                    else:
                                        display_frame = state[:, :, :min(3, c)]
                            elif len(state.shape) == 2:
                                display_frame = np.expand_dims(state, axis=-1)
                            else:
                                display_frame = state[:, :, :3] if state.shape[-1] >= 3 else np.expand_dims(state[:, :, 0], axis=-1)
                            
                            # 정규화 해제 (0~1 -> 0~255)
                            display_img = (display_frame * 255).astype(np.uint8)
                            
                            # 채널 수에 따라 변환
                            if len(display_img.shape) == 2 or display_img.shape[2] == 1:
                                display_img = cv2.cvtColor(display_img, cv2.COLOR_GRAY2BGR)
                            elif display_img.shape[2] == 3:
                                display_img = cv2.cvtColor(display_img, cv2.COLOR_RGB2BGR)
                            else:
                                display_img = cv2.cvtColor(display_img[:, :, :3], cv2.COLOR_RGB2BGR)
                            
                            # 리사이즈
                            display_img = cv2.resize(display_img, (640, 480))
                        except Exception as e2:
                            print(f"⚠️ 프레임 스택 처리도 실패: {e2}")
                            # 화면 표시 실패해도 데이터 수집은 계속
                            display_img = np.zeros((480, 640, 3), dtype=np.uint8)
                            cv2.putText(display_img, "Display Error", (10, 30),
                                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    
                    # 현재 액션 표시
                    if episode_actions:
                        action_name = self.env.action_space[episode_actions[-1]]
                        cv2.putText(display_img, f"Action: {action_name}", (10, 30),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.putText(display_img, f"Step: {step}, Reward: {total_reward:.2f}", (10, 60),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    
                    cv2.imshow("Expert Play - Press Q to quit", display_img)
                    cv2.waitKey(1)  # 화면 즉시 업데이트
                    
                    # OpenCV 창에서 키 입력 확인 (비블로킹)
                    key = cv2.waitKey(1) & 0xFF  # 1ms 대기 (빠른 반응)
                    
                    # 종료 체크
                    if key == ord('q') or key == 27:  # 'q' 또는 ESC
                        print("수집 중단!")
                        return None
                    
                    # 키 입력 처리
                    # OpenCV의 waitKey는 키가 눌렸을 때만 키 코드를 반환합니다.
                    # 키를 떼면 -1 (255)을 반환하지만, 키를 누르고 있으면
                    # 매 프레임마다 같은 키 코드가 반환되지 않을 수 있습니다.
                    # 따라서 키가 감지되면 current_keys에 추가하고,
                    # 일정 시간 동안 감지되지 않으면 제거하는 방식으로 처리합니다.
                    
                    # 현재 프레임에서 감지된 키
                    if key != 255 and key != 0:  # 키가 눌렸을 때
                        if key == ord('w'):
                            current_keys.add('w')
                        elif key == ord('s'):
                            current_keys.add('s')
                        elif key == ord('a'):
                            current_keys.add('a')
                        elif key == ord('d'):
                            current_keys.add('d')
                        elif key == ord(' '):
                            current_keys.add('space')
                    
                    # 키가 감지되지 않으면 일정 프레임 후 자동으로 해제
                    # (키를 떼었을 때를 시뮬레이션)
                    if step > 0 and step % 3 == 0:  # 3프레임마다 확인
                        if key == 255 or key == 0:  # 키가 감지되지 않음
                            # 모든 키를 한 번에 해제하지 않고, 
                            # 실제로는 키를 누르고 있으면 다음 프레임에서 다시 감지됨
                            # 따라서 여기서는 해제하지 않음
                            pass
                    
                    # 대각선 이동 체크 (우선순위: 대각선 > 단일 방향 > noop)
                    action_idx = self.action_map['noop']  # 기본값
                    
                    if 'w' in current_keys and 'd' in current_keys:
                        action_idx = self.action_map['up+right']
                    elif 'w' in current_keys and 'a' in current_keys:
                        action_idx = self.action_map['up+left']
                    elif 's' in current_keys and 'd' in current_keys:
                        action_idx = self.action_map['down+right']
                    elif 's' in current_keys and 'a' in current_keys:
                        action_idx = self.action_map['down+left']
                    elif 'w' in current_keys:
                        action_idx = self.action_map['up']
                    elif 's' in current_keys:
                        action_idx = self.action_map['down']
                    elif 'a' in current_keys:
                        action_idx = self.action_map['left']
                    elif 'd' in current_keys:
                        action_idx = self.action_map['right']
                    elif 'space' in current_keys:
                        action_idx = self.action_map['space']
                    
                    # 키 상태 자동 해제 (키를 떼었을 때를 시뮬레이션)
                    # 키가 감지되지 않으면 점진적으로 해제
                    if key == 255 or key == 0:
                        # 키가 감지되지 않으면, 일정 프레임 후 해제
                        # 하지만 키를 빠르게 누르고 떼는 경우를 고려하여
                        # 즉시 해제하지 않고 약간의 지연을 둠
                        if step > 0 and len(current_keys) > 0:
                            # 매 10프레임마다 키 상태 확인 및 해제
                            if step % 10 == 0:
                                current_keys.clear()
                    
                else:
                    # 터미널에서 키 입력 받기
                    action_idx = self._get_keyboard_action()
                    if action_idx == -1:
                        print("수집 중단!")
                        return None
                
                # 데이터 저장 (state는 프레임 스택된 형태)
                episode_states.append(state.copy())
                episode_actions.append(action_idx)
                
                # 액션 유효성 검사
                if action_idx < 0 or action_idx >= len(self.env.action_space):
                    print(f"⚠️ 잘못된 액션 인덱스: {action_idx}, noop으로 대체")
                    action_idx = self.action_map['noop']
                    episode_actions[-1] = action_idx
                
                # 환경에서 액션 실행
                try:
                    next_state, reward, done, info = self.env.step(action_idx)
                except Exception as e:
                    print(f"⚠️ 환경 step 오류: {e}")
                    break
                
                episode_rewards.append(reward)
                episode_dones.append(done)
                
                total_reward += reward
                step += 1
                
                # 상태 업데이트
                state = next_state
                
                # 게임 클리어 감지 (done이 True이고 승리 조건을 만족하는지 확인)
                if done and not game_cleared:  # 이미 화면 변화로 감지되지 않은 경우만
                    # 마지막 스텝의 색상 정보로 클리어 여부 확인
                    try:
                        if rgb_image is None:
                            _, rgb_image = self.env.capture_screen(return_rgb=True)
                        colors = self.env.detect_colors(rgb_image)
                        yellow_pixels = colors['yellow']['pixels']
                        green_pixels = colors['green']['pixels']
                        red_center = colors['red']['center']
                        
                        # 클리어 조건: 모든 코인 수집 + 초록 영역 도달
                        if yellow_pixels < 50 and green_pixels > 1000 and red_center is not None:
                            game_cleared = True
                            print(f"\n🎉 게임 클리어 감지! (코인: {yellow_pixels}, 초록: {green_pixels})")
                            # 클리어 시 창 닫기
                            if show_preview:
                                cv2.destroyAllWindows()
                            # 클리어 시 루프 종료
                            break
                    except Exception as e:
                        print(f"클리어 감지 중 오류: {e}")
                
                # 진행 상황 출력 (10스텝마다)
                if step % 10 == 0:
                    action_name = self.env.action_space[action_idx]
                    print(f"Step: {step}, Reward: {total_reward:.2f}, Action: {action_name} (idx: {action_idx})")
                    print(f"  State shape: {state.shape}, Collected: {len(episode_states)} states")
                
                # 키 상태 초기화 (매 프레임마다, 다음 프레임에서 다시 감지)
                # 실제로는 키가 눌려있으면 다음 프레임에서도 감지됨
                # 하지만 더 정확한 처리를 위해 약간의 지연 추가
                if show_preview:
                    time.sleep(0.01)  # 작은 지연으로 키 입력 처리 안정화
            
            # 에피소드 종료
            # 게임 클리어 여부 최종 확인 (루프에서 감지하지 못한 경우)
            if not game_cleared and done:
                try:
                    _, rgb_image = self.env.capture_screen(return_rgb=True)
                    colors = self.env.detect_colors(rgb_image)
                    yellow_pixels = colors['yellow']['pixels']
                    green_pixels = colors['green']['pixels']
                    red_center = colors['red']['center']
                    
                    # 클리어 조건: 모든 코인 수집 + 초록 영역 도달
                    if yellow_pixels < 50 and green_pixels > 1000 and red_center is not None:
                        game_cleared = True
                except:
                    pass
            
            print(f"\n에피소드 완료!")
            print(f"  총 스텝: {step}")
            print(f"  총 보상: {total_reward:.2f}")
            print(f"  완료 여부: {done}")
            if game_cleared:
                print(f"  🎉 게임 클리어!")
            
            # 데이터 검증
            print(f"\n데이터 검증:")
            print(f"  States: {len(episode_states)}개")
            print(f"  Actions: {len(episode_actions)}개")
            print(f"  Rewards: {len(episode_rewards)}개")
            print(f"  Dones: {len(episode_dones)}개")
            
            if len(episode_states) > 0:
                print(f"  State shape: {episode_states[0].shape}")
                print(f"  State dtype: {episode_states[0].dtype}")
                print(f"  State range: [{episode_states[0].min():.3f}, {episode_states[0].max():.3f}]")
            
            # 액션 분포 확인
            if len(episode_actions) > 0:
                unique_actions, counts = np.unique(episode_actions, return_counts=True)
                print(f"\n액션 분포:")
                for action_idx, count in zip(unique_actions, counts):
                    action_name = self.env.action_space[int(action_idx)]
                    percentage = count / len(episode_actions) * 100
                    print(f"  {action_name} (idx {int(action_idx)}): {count}회 ({percentage:.1f}%)")
            
            if show_preview:
                cv2.destroyAllWindows()
            
            # 최소 보상 필터링
            if total_reward < self.min_episode_reward:
                print(f"\n⚠️ 보상이 너무 낮아 저장하지 않습니다 (최소: {self.min_episode_reward})")
                return None
            
            # 데이터 변환 및 반환
            try:
                states_array = np.array(episode_states)
                actions_array = np.array(episode_actions)
                rewards_array = np.array(episode_rewards)
                dones_array = np.array(episode_dones)
                
                print(f"\n✅ 데이터 변환 성공:")
                print(f"  States shape: {states_array.shape}")
                print(f"  Actions shape: {actions_array.shape}")
                print(f"  Rewards shape: {rewards_array.shape}")
                print(f"  Dones shape: {dones_array.shape}")
                
                return (
                    states_array,
                    actions_array,
                    rewards_array,
                    dones_array,
                    game_cleared  # 클리어 여부 반환
                )
            except Exception as e:
                print(f"\n❌ 데이터 변환 실패: {e}")
                import traceback
                traceback.print_exc()
                return None
            
        except KeyboardInterrupt:
            print("\n\n수집 중단!")
            if show_preview:
                cv2.destroyAllWindows()
            return None
        except Exception as e:
            print(f"\n에러 발생: {e}")
            if show_preview:
                cv2.destroyAllWindows()
            return None
    
    def collect(self, n_episodes=50, show_preview=True):
        """
        여러 에피소드 데이터 수집
        
        Args:
            n_episodes: 수집할 에피소드 수
            show_preview: 화면 미리보기 표시 여부
        """
        print("="*60)
        print("전문가 데이터 수집 시작")
        print("="*60)
        print(f"목표 에피소드 수: {n_episodes}")
        print(f"최소 에피소드 보상: {self.min_episode_reward}")
        print("="*60)
        
        all_states = []
        all_actions = []
        all_rewards = []
        all_dones = []
        all_episode_lengths = []
        all_episode_rewards = []
        
        successful_episodes = 0
        
        for episode in range(1, n_episodes + 1):
            print(f"\n[{episode}/{n_episodes}] 에피소드 수집 중...")
            
            data = self.collect_episode(episode, show_preview=show_preview)
            
            if data is not None:
                # 반환값에 클리어 여부 포함 (5개 또는 4개)
                if len(data) == 5:
                    states, actions, rewards, dones, game_cleared = data
                else:
                    # 이전 버전 호환성
                    states, actions, rewards, dones = data
                    game_cleared = False
                
                # 데이터 추가
                all_states.append(states)
                all_actions.append(actions)
                all_rewards.append(rewards)
                all_dones.append(dones)
                
                # 에피소드 통계
                episode_length = len(states)
                episode_reward = rewards.sum()
                all_episode_lengths.append(episode_length)
                all_episode_rewards.append(episode_reward)
                
                successful_episodes += 1
                
                if game_cleared:
                    print(f"  ✅ 저장됨 (길이: {episode_length}, 보상: {episode_reward:.2f}) 🎉 클리어!")
                    print(f"\n{'='*60}")
                    print(f"🎉 1 스테이지 클리어! 데이터 수집을 마무리합니다.")
                    print(f"{'='*60}")
                    # 창 닫기
                    if show_preview:
                        cv2.destroyAllWindows()
                    break  # 클리어 시 수집 중단
                else:
                    print(f"  ✅ 저장됨 (길이: {episode_length}, 보상: {episode_reward:.2f})")
            else:
                print(f"  ❌ 저장 안 됨")
            
            # 중간 저장 (10 에피소드마다)
            if successful_episodes > 0 and successful_episodes % 10 == 0:
                self._save_intermediate(
                    all_states, all_actions, all_rewards, all_dones,
                    all_episode_lengths, all_episode_rewards,
                    successful_episodes
                )
        
        # 최종 저장
        if successful_episodes > 0:
            self._save_final(
                all_states, all_actions, all_rewards, all_dones,
                all_episode_lengths, all_episode_rewards,
                successful_episodes
            )
        else:
            print("\n⚠️ 저장된 에피소드가 없습니다!")
        
        # 모든 창 닫기 (안전장치)
        if show_preview:
            cv2.destroyAllWindows()
    
    def _save_intermediate(self, states, actions, rewards, dones,
                          episode_lengths, episode_rewards, n_episodes):
        """중간 저장"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"expert_data_intermediate_{n_episodes}ep_{timestamp}.pkl"
        filepath = os.path.join(self.save_dir, filename)
        
        data = {
            'states': states,
            'actions': actions,
            'rewards': rewards,
            'dones': dones,
            'episode_lengths': episode_lengths,
            'episode_rewards': episode_rewards,
            'n_episodes': n_episodes,
            'action_space': self.env.action_space,
            'timestamp': timestamp
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        
        print(f"\n💾 중간 저장: {filepath}")
        print(f"   저장된 에피소드: {n_episodes}")
        print(f"   평균 보상: {np.mean(episode_rewards):.2f}")
        print(f"   평균 길이: {np.mean(episode_lengths):.1f}")
    
    def _save_final(self, states, actions, rewards, dones,
                   episode_lengths, episode_rewards, n_episodes):
        """최종 저장"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"expert_data_{n_episodes}ep_{timestamp}.pkl"
        filepath = os.path.join(self.save_dir, filename)
        
        # 모든 에피소드를 하나의 배열로 합치기
        all_states_array = np.concatenate(states, axis=0)
        all_actions_array = np.concatenate(actions, axis=0)
        all_rewards_array = np.concatenate(rewards, axis=0)
        all_dones_array = np.concatenate(dones, axis=0)
        
        data = {
            # 전체 데이터 (하나의 배열)
            'states': all_states_array,
            'actions': all_actions_array,
            'rewards': all_rewards_array,
            'dones': all_dones_array,
            
            # 에피소드별 데이터 (리스트)
            'episode_states': states,
            'episode_actions': actions,
            'episode_rewards': rewards,
            'episode_dones': dones,
            
            # 메타데이터
            'episode_lengths': episode_lengths,
            'episode_rewards': episode_rewards,
            'n_episodes': n_episodes,
            'action_space': self.env.action_space,
            'n_actions': self.env.n_actions,
            'timestamp': timestamp
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        
        print("\n" + "="*60)
        print("최종 저장 완료!")
        print("="*60)
        print(f"파일: {filepath}")
        print(f"저장된 에피소드: {n_episodes}")
        print(f"총 스텝 수: {len(all_states_array)}")
        print(f"평균 에피소드 길이: {np.mean(episode_lengths):.1f}")
        print(f"평균 에피소드 보상: {np.mean(episode_rewards):.2f}")
        print(f"최대 에피소드 보상: {np.max(episode_rewards):.2f}")
        print(f"최소 에피소드 보상: {np.min(episode_rewards):.2f}")
        print("="*60)


def main():
    parser = argparse.ArgumentParser(description="전문가 데이터 수집")
    parser.add_argument(
        '--swf', type=str, default=Config.SWF_FILE_PATH,
        help='SWF 파일 경로'
    )
    parser.add_argument(
        '--episodes', type=int, default=50,
        help='수집할 에피소드 수'
    )
    parser.add_argument(
        '--min-reward', type=float, default=-100.0,
        help='저장할 최소 에피소드 보상'
    )
    parser.add_argument(
        '--save-dir', type=str, default='expert_data',
        help='데이터 저장 디렉토리'
    )
    parser.add_argument(
        '--no-preview', action='store_true',
        help='화면 미리보기 비활성화'
    )
    parser.add_argument(
        '--screen-region', type=str, default=None,
        help='화면 영역 (x,y,width,height 형식 또는 JSON 파일 경로)'
    )
    
    args = parser.parse_args()
    
    # 화면 영역 로드
    screen_region = None
    if args.screen_region:
        if args.screen_region.endswith('.json'):
            import json
            with open(args.screen_region, 'r') as f:
                region_data = json.load(f)
                screen_region = tuple(region_data['region'])
        else:
            screen_region = tuple(map(int, args.screen_region.split(',')))
    
    # 환경 생성
    print("환경 초기화 중...")
    env = SWFGameEnv(
        swf_file_path=args.swf,
        screen_region=screen_region,
        action_space=Config.ACTION_SPACE,
        frame_skip=4,
        grayscale=Config.GRAYSCALE,
        resize_shape=Config.RESIZE_SHAPE
    )
    
    # 게임 실행
    print("게임 실행 중...")
    env.launch_game()
    time.sleep(3)  # 게임 로딩 대기
    
    # 데이터 수집기 생성
    collector = ExpertDataCollector(
        env=env,
        save_dir=args.save_dir,
        min_episode_reward=args.min_reward
    )
    
    # 데이터 수집
    try:
        collector.collect(
            n_episodes=args.episodes,
            show_preview=not args.no_preview
        )
    finally:
        # 정리
        env.close()
        print("\n프로그램 종료")


if __name__ == "__main__":
    main()
