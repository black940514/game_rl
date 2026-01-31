import numpy as np
import pyautogui
import mss
import time
from PIL import Image
import subprocess
import os
import cv2
from collections import deque


class SWFGameEnv:
    """
    SWF 게임 환경 래퍼
    Elmedia Player로 실행되는 SWF 게임과 상호작용
    """

    def __init__(
        self,
        swf_file_path,
        window_name="Elmedia Player",
        screen_region=None,  # (x, y, width, height) 또는 None (자동 감지)
        action_space=None,  # 사용 가능한 액션 리스트 (예: ['left', 'right', 'up', 'down', 'space'])
        frame_skip=4,  # 몇 프레임마다 action을 실행할지
        grayscale=False,  # 그레이스케일 변환 여부 (False: RGB 사용, 색상 정보 보존)
        resize_shape=(160, 160),  # 리사이즈 크기 (더 높은 해상도로 상세 정보 보존)
    ):
        self.swf_file_path = swf_file_path
        self.window_name = window_name
        self.screen_region = screen_region
        self.frame_skip = frame_skip
        self.grayscale = grayscale
        self.resize_shape = resize_shape

        # 액션 공간 정의 (기본값: 방향키 + 대각선 조합 + 스페이스)
        if action_space is None:
            self.action_space = ['left', 'right', 'up', 'down', 'up+right', 'up+left', 'down+right', 'down+left', 'space', 'noop']
        else:
            self.action_space = action_space

        self.n_actions = len(self.action_space)

        # 화면 캡처 도구
        self.sct = mss.mss()

        # 게임 실행 여부
        self.game_running = False
        self.game_process = None  # 게임 프로세스 추적

        # 프레임 스택 설정 (최근 4프레임을 쌓아 속도/방향 정보 제공)
        self.frame_stack_size = 4
        self.frame_stack = deque(maxlen=self.frame_stack_size)

        # 게임 상태 추적 (World's Hardest Game)
        self.prev_yellow_pixels = 0  # 이전 프레임의 노란색 픽셀 수
        self.initial_yellow_pixels = 0  # 초기 노란색 픽셀 수
        self.deaths = 0  # 사망 횟수
        self.total_steps = 0  # 총 스텝 수
        self.prev_red_position = None  # 이전 빨간 사각형 위치
        self.initial_red_position = None  # 초기 빨간 사각형 위치 (리셋 감지용)
        self.prev_distance_to_goal = None  # 이전 프레임의 목표(초록 영역)까지의 거리
        self.reset_detected = False  # 리셋 감지 플래그 (중복 감지 방지)
        self.consecutive_reset_frames = 0  # 연속 리셋 프레임 수
        
        # Restart 버튼 좌표 (선택적)
        self.restart_key = 'r'  # 기본값: R 키
        self.restart_click_pos = None  # 또는 클릭 좌표 (x, y)

        print(f"Environment initialized with {self.n_actions} actions: {self.action_space}")

    def launch_game(self):
        """Elmedia Player로 SWF 게임 실행"""
        if not os.path.exists(self.swf_file_path):
            raise FileNotFoundError(f"SWF file not found: {self.swf_file_path}")

        print(f"Launching game: {self.swf_file_path}")

        # macOS에서 open 명령어로 Elmedia Player 실행
        try:
            self.game_process = subprocess.Popen(['open', '-a', 'Elmedia Player', self.swf_file_path])
            time.sleep(3)  # 게임이 로드될 때까지 대기
            self.game_running = True
            print("Game launched successfully")
        except Exception as e:
            print(f"Failed to launch game: {e}")
            raise
    
    def restart_game_process(self):
        """게임 프로세스 재시작 (가장 쉬운 방법)"""
        print("Restarting game process...")
        
        # 기존 프로세스 종료
        if self.game_process is not None:
            try:
                self.game_process.terminate()
                self.game_process.wait(timeout=5)
            except:
                pass
        
        # Elmedia Player 종료
        try:
            script = f'''
            tell application "{self.window_name}"
                quit
            end tell
            '''
            subprocess.run(['osascript', '-e', script], timeout=2)
            time.sleep(1)
        except:
            pass
        
        # 새로 시작
        self.launch_game()
        time.sleep(2)  # 게임이 로드될 때까지 대기
    
    def restart_game_internal(self):
        """게임 내 Restart 버튼 클릭/키로 리셋 (가능하면)"""
        print("Attempting internal game restart...")
        
        # 윈도우 포커스
        self.focus_window()
        time.sleep(0.3)
        
        # 방법 1: Restart 키 전송 (R 키 등)
        if self.restart_key:
            try:
                pyautogui.press(self.restart_key)
                print(f"  Sent restart key: {self.restart_key}")
                time.sleep(0.5)
                return True
            except Exception as e:
                print(f"  Failed to send restart key: {e}")
        
        # 방법 2: Restart 버튼 클릭 (좌표 지정 시)
        if self.restart_click_pos:
            try:
                x, y = self.restart_click_pos
                pyautogui.click(x, y)
                print(f"  Clicked restart button at ({x}, {y})")
                time.sleep(0.5)
                return True
            except Exception as e:
                print(f"  Failed to click restart button: {e}")
        
        return False

    def find_window(self):
        """게임 윈도우 찾기 (AppleScript 사용)"""
        # 먼저 프로세스가 실행 중인지 확인
        check_process_script = f'''
        tell application "System Events"
            exists process "{self.window_name}"
        end tell
        '''
        try:
            result = subprocess.run(
                ['osascript', '-e', check_process_script],
                capture_output=True,
                text=True,
                timeout=10
            )
            if result.stdout.strip() != "true":
                print(f"프로세스 '{self.window_name}'가 실행되지 않았습니다.")
                return None
        except Exception as e:
            print(f"프로세스 확인 실패: {e}")
            return None

        # 윈도우 정보 가져오기 (position과 size를 별도로)
        try:
            # Position 가져오기
            position_script = f'''
            tell application "System Events"
                tell process "{self.window_name}"
                    get position of window 1
                end tell
            end tell
            '''
            result_pos = subprocess.run(
                ['osascript', '-e', position_script],
                capture_output=True,
                text=True,
                timeout=10
            )

            # 에러 체크
            if result_pos.returncode != 0:
                stderr = result_pos.stderr.strip()
                if "(-25211)" in stderr or "보조 접근" in stderr or "not allowed assistive access" in stderr.lower():
                    print("\n" + "=" * 60)
                    print("⚠️  접근 권한 오류!")
                    print("=" * 60)
                    print("macOS Accessibility 권한이 필요합니다.")
                    print("\n해결 방법:")
                    print("1. System Settings > Privacy & Security > Accessibility")
                    print("2. 왼쪽 하단 자물쇠를 클릭해서 잠금 해제")
                    print("3. 터미널 앱(iTerm2, Terminal 등)을 추가하고 체크")
                    print("4. 터미널을 재시작")
                    print("\n또는 config.py에서 SCREEN_REGION을 수동으로 설정할 수 있습니다.")
                    print("=" * 60)
                else:
                    print(f"윈도우 위치 가져오기 실패: {stderr}")
                return None

            # Size 가져오기
            size_script = f'''
            tell application "System Events"
                tell process "{self.window_name}"
                    get size of window 1
                end tell
            end tell
            '''
            result_size = subprocess.run(
                ['osascript', '-e', size_script],
                capture_output=True,
                text=True,
                timeout=10
            )

            if result_size.returncode != 0:
                print(f"윈도우 크기 가져오기 실패: {result_size.stderr.strip()}")
                return None

            # 파싱
            pos_output = result_pos.stdout.strip()
            size_output = result_size.stdout.strip()

            if not pos_output or not size_output:
                print(f"'{self.window_name}' 프로세스에 윈도우가 없습니다.")
                return None

            pos = [int(x.strip()) for x in pos_output.split(',')]
            size = [int(x.strip()) for x in size_output.split(',')]

            if len(pos) != 2 or len(size) != 2:
                print(f"윈도우 정보 파싱 실패 - pos: {pos_output}, size: {size_output}")
                return None

            window_info = {
                'left': pos[0],
                'top': pos[1],
                'width': size[0],
                'height': size[1]
            }

            print(f"윈도우 감지 성공: {window_info}")
            return window_info

        except Exception as e:
            print(f"윈도우 찾기 중 오류 발생: {e}")
            import traceback
            traceback.print_exc()

        return None

    def capture_screen(self, return_rgb=False):
        """
        화면 캡처 및 전처리
        
        Week 3 요구사항:
        - obs 전처리 후 반환

        Args:
            return_rgb: True이면 원본 RGB 이미지도 함께 반환

        Returns:
            img_array: 전처리된 관찰값 (정규화됨, 0~1 범위)
            rgb_array (optional): 원본 RGB 이미지 (return_rgb=True일 때)
        """
        if self.screen_region is None:
            # 자동으로 윈도우 영역 찾기
            window_info = self.find_window()
            if window_info is None:
                raise RuntimeError("Cannot find game window")
            monitor = window_info
        else:
            # 수동으로 지정된 영역 사용
            if isinstance(self.screen_region, dict):
                monitor = self.screen_region
            else:
                x, y, w, h = self.screen_region
                monitor = {'left': x, 'top': y, 'width': w, 'height': h}

        # 화면 캡처 (mss 사용)
        screenshot = self.sct.grab(monitor)
        
        # BGRA -> RGB 변환 (mss는 BGRA를 반환)
        img_array_bgra = np.array(screenshot)
        img_array_rgb = cv2.cvtColor(img_array_bgra, cv2.COLOR_BGRA2RGB)
        
        # RGB 원본 저장 (색상 감지용)
        if return_rgb:
            rgb_array = img_array_rgb.copy()

        # 전처리: 그레이스케일 변환
        if self.grayscale:
            img_array = cv2.cvtColor(img_array_rgb, cv2.COLOR_RGB2GRAY)
        else:
            img_array = img_array_rgb

        # 전처리: 리사이즈
        if self.resize_shape:
            img_array = cv2.resize(img_array, self.resize_shape, interpolation=cv2.INTER_AREA)

        # 정규화 (0~1 범위)
        img_array = img_array.astype(np.float32) / 255.0

        # 채널 차원 추가 (그레이스케일인 경우)
        if self.grayscale and img_array.ndim == 2:
            img_array = np.expand_dims(img_array, axis=-1)

        if return_rgb:
            return img_array, rgb_array
        return img_array

    def detect_colors(self, rgb_image):
        """
        게임 화면에서 색상 감지 (World's Hardest Game)

        Returns:
            dict: 각 색상의 픽셀 수와 중심 좌표
        """
        # RGB to HSV 변환
        hsv = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)

        # 색상 범위 정의 (HSV)
        # 빨간색 (플레이어)
        lower_red1 = np.array([0, 100, 100])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([160, 100, 100])
        upper_red2 = np.array([180, 255, 255])
        mask_red = cv2.inRange(hsv, lower_red1, upper_red1) | cv2.inRange(hsv, lower_red2, upper_red2)

        # 파란색 (적)
        lower_blue = np.array([100, 100, 50])
        upper_blue = np.array([130, 255, 255])
        mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)

        # 노란색 (코인)
        lower_yellow = np.array([20, 100, 100])
        upper_yellow = np.array([30, 255, 255])
        mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)

        # 초록색 (안전지대/목표)
        lower_green = np.array([40, 50, 50])
        upper_green = np.array([80, 255, 255])
        mask_green = cv2.inRange(hsv, lower_green, upper_green)

        # 흰색 (시작 지점/안전 영역)
        # HSV에서 흰색: S(채도)가 낮고 V(명도)가 높음
        lower_white = np.array([0, 0, 200])  # 채도 낮음, 명도 높음
        upper_white = np.array([180, 30, 255])
        mask_white = cv2.inRange(hsv, lower_white, upper_white)

        # 픽셀 수 계산
        red_pixels = np.sum(mask_red > 0)
        blue_pixels = np.sum(mask_blue > 0)
        yellow_pixels = np.sum(mask_yellow > 0)
        green_pixels = np.sum(mask_green > 0)
        white_pixels = np.sum(mask_white > 0)

        # 중심 좌표 계산
        def get_center(mask):
            moments = cv2.moments(mask)
            if moments['m00'] > 0:
                cx = int(moments['m10'] / moments['m00'])
                cy = int(moments['m01'] / moments['m00'])
                return (cx, cy)
            return None

        return {
            'red': {'pixels': red_pixels, 'center': get_center(mask_red), 'mask': mask_red},
            'blue': {'pixels': blue_pixels, 'center': get_center(mask_blue), 'mask': mask_blue},
            'yellow': {'pixels': yellow_pixels, 'center': get_center(mask_yellow), 'mask': mask_yellow},
            'green': {'pixels': green_pixels, 'center': get_center(mask_green), 'mask': mask_green},
            'white': {'pixels': white_pixels, 'center': get_center(mask_white), 'mask': mask_white},
        }

    def send_key(self, key, hold_duration=0.04):
        """
        키 이벤트 전송 (표준: 눌렀다 떼기)
        
        ✅ 입력은 "키 눌렀다 떼기"를 표준으로
        계속 누름(keyDown 유지)은 버그가 잘 납니다(특히 포커스 흔들릴 때)
        기본은: keyDown → 짧게(20~60ms) → keyUp
        
        조합 액션 지원: 'up+right', 'up+left', 'down+right', 'down+left'
        """
        try:
            # 조합 액션 처리 (예: 'up+right')
            if '+' in key:
                keys = key.split('+')
                # 두 키를 동시에 누름
                for k in keys:
                    pyautogui.keyDown(k.strip())
                time.sleep(hold_duration)  # 20~60ms (기본 40ms)
                # 역순으로 키를 떼기 (중요: 입력 순서와 반대로)
                for k in reversed(keys):
                    pyautogui.keyUp(k.strip())
            else:
                # 단일 키 입력
                pyautogui.keyDown(key)
                time.sleep(hold_duration)  # 20~60ms (기본 40ms)
                pyautogui.keyUp(key)
            time.sleep(0.01)  # 키 입력 후 짧은 대기
        except Exception as e:
            print(f"Failed to send key '{key}': {e}")
    
    def send_key_hold(self, key, duration):
        """
        키를 일정 시간 동안 누르고 있기 (비권장)
        
        ⚠️ 이 함수는 버그가 발생할 수 있으므로 사용하지 않는 것을 권장합니다.
        대신 send_key()를 여러 번 호출하세요.
        """
        try:
            pyautogui.keyDown(key)
            time.sleep(duration)
            pyautogui.keyUp(key)
        except Exception as e:
            print(f"Failed to hold key '{key}': {e}")

    def focus_window(self):
        """게임 윈도우에 포커스"""
        script = f'''
        tell application "{self.window_name}"
            activate
        end tell
        '''
        try:
            subprocess.run(['osascript', '-e', script], timeout=2)
        except Exception as e:
            print(f"Failed to focus window: {e}")

    def step(self, action_idx):
        """
        액션 실행 및 다음 상태 반환
        
        Week 3 요구사항:
        - action → 키 down/up 시퀀스 전송
        - frame_skip 만큼 기다리며 캡처
        - obs 전처리 후 반환
        - reward 계산
        - done 판정

        Returns:
            observation: 다음 상태 (화면, 전처리됨)
            reward: 보상
            done: 에피소드 종료 여부
            info: 추가 정보
        """
        # 액션 매핑
        action = self.action_space[action_idx]

        # ✅ 표준 방식: 키 눌렀다 떼기 (keyDown → 짧게 → keyUp)
        # frame_skip 동안 각 프레임마다 키 입력을 반복
        frame_time = 0.016  # ~60 FPS (16ms per frame)
        
        # frame_skip 만큼 프레임 캡처
        observations = []
        rgb_images = []
        
        for i in range(self.frame_skip):
            # 각 프레임마다 키 입력 (noop가 아닐 때만)
            if action != 'noop':
                # 키 눌렀다 떼기 (20~60ms, 기본 40ms)
                self.send_key(action, hold_duration=0.04)
            
            # 프레임 대기
            time.sleep(frame_time)
            
            # 각 프레임마다 캡처
            try:
                obs, rgb_img = self.capture_screen(return_rgb=True)
                observations.append(obs)
                rgb_images.append(rgb_img)
            except Exception as e:
                print(f"Failed to capture frame {i}: {e}")
                # 이전 프레임 재사용
                if observations:
                    observations.append(observations[-1])
                    rgb_images.append(rgb_images[-1])
                else:
                    # 첫 프레임 실패 시 기본값
                    obs, rgb_img = self.capture_screen(return_rgb=True)
                    observations.append(obs)
                    rgb_images.append(rgb_img)
        
        # 마지막 관찰값 사용
        if observations:
            observation = observations[-1]  # 마지막 프레임 사용
            rgb_image = rgb_images[-1]
        else:
            # 캡처 실패 시 기본값
            observation, rgb_image = self.capture_screen(return_rgb=True)
        
        # 프레임 스택에 새 프레임 추가
        # observation shape: (H, W, C) 또는 (H, W)
        if observation.ndim == 2:
            # 그레이스케일 2D -> 3D로 변환
            observation = np.expand_dims(observation, axis=-1)
        
        self.frame_stack.append(observation.copy())
        
        # 프레임 스택이 아직 채워지지 않았으면 마지막 프레임으로 채움
        while len(self.frame_stack) < self.frame_stack_size:
            self.frame_stack.append(observation.copy())
        
        # 프레임 스택을 하나의 관찰값으로 결합
        # (H, W, C) * 4 -> (H, W, C*4)
        stacked_observation = np.concatenate(list(self.frame_stack), axis=-1)

        # 색상 감지
        colors = self.detect_colors(rgb_image)

        # 보상 계산
        reward = self._calculate_reward(observation, colors)

        # 종료 조건 체크
        done = self._check_done(observation, colors)

        # 스텝 카운트 증가
        self.total_steps += 1

        info = {
            'colors': colors,
            'deaths': self.deaths,
            'yellow_collected': self.initial_yellow_pixels - colors['yellow']['pixels'] if self.initial_yellow_pixels > 0 else 0,
            'action': action,
            'step': self.total_steps
        }

        return stacked_observation, reward, done, info

    def reset(self):
        """
        환경 리셋
        
        Week 3 요구사항:
        - (가장 쉬움) SWF 실행 프로세스 재시작
        - (가능하면) 게임 내 Restart 버튼 클릭/키로 리셋
        """
        # 방법 1: 게임 내 Restart 시도 (더 빠름)
        if self.game_running:
            if self.restart_game_internal():
                print("  Internal restart successful")
                time.sleep(1)  # 게임이 리셋될 때까지 대기
            else:
                # 방법 2: 프로세스 재시작 (더 확실함)
                print("  Internal restart failed, restarting process...")
                self.restart_game_process()
        else:
            # 게임이 실행되지 않았으면 시작
            self.launch_game()
            time.sleep(2)

        # 상태 초기화
        self.deaths = 0
        self.total_steps = 0
        self.prev_red_position = None
        self.initial_red_position = None
        self.prev_yellow_pixels = 0
        self.initial_yellow_pixels = 0
        self.prev_distance_to_goal = None
        self.prev_progress = 0.0  # 이전 진행도 (진행도 보상용)
        self.reset_detected = False  # 리셋 감지 플래그 초기화
        self.consecutive_reset_frames = 0  # 연속 리셋 프레임 수 초기화

        # 프레임 스택 초기화
        self.frame_stack.clear()
        
        # 초기 화면 캡처 및 색상 감지
        time.sleep(0.5)  # 게임이 안정화될 때까지 대기
        
        try:
            observation, rgb_image = self.capture_screen(return_rgb=True)
            colors = self.detect_colors(rgb_image)

            # 초기 노란색 픽셀 수 저장 (코인 개수)
            self.initial_yellow_pixels = colors['yellow']['pixels']
            self.prev_yellow_pixels = colors['yellow']['pixels']

            # 빨간 사각형 초기 위치 저장
            if colors['red']['center'] is not None:
                self.initial_red_position = colors['red']['center']
                self.prev_red_position = colors['red']['center']
        except Exception as e:
            print(f"Warning: Failed to capture initial state: {e}")
            # 기본 관찰값 반환
            observation = self.capture_screen(return_rgb=False)
        
        # 프레임 스택을 초기 프레임으로 채움
        # observation shape: (H, W, C) 또는 (H, W)
        if observation.ndim == 2:
            observation = np.expand_dims(observation, axis=-1)
        
        # 같은 프레임으로 스택 채우기
        for _ in range(self.frame_stack_size):
            self.frame_stack.append(observation.copy())
        
        # 프레임 스택을 하나의 관찰값으로 결합
        stacked_observation = np.concatenate(list(self.frame_stack), axis=-1)

        print(f"Environment reset complete (initial coins: {self.initial_yellow_pixels} pixels)")
        return stacked_observation

    def _calculate_reward(self, observation, colors):
        """
        보상 계산 (World's Hardest Game)

        보상 설계:
        - 노란 코인 수집: +1.0 per coin
        - 초록 영역 도달 (모든 코인 수집 후): +10.0
        - 파란 적과 충돌 (사망): -5.0 or -2.0
        - 목표(초록 영역)로의 거리 감소: +0.01 per 픽셀 (최대 +0.1)
        - 시간 경과: -0.001 * (1 + steps * 0.001) (스텝 수에 비례하여 증가)
        """
        reward = 0.0

        # 1. 코인 수집 보상 (즉시 보상)
        yellow_pixels = colors['yellow']['pixels']
        if yellow_pixels < self.prev_yellow_pixels:
            coins_collected = (self.prev_yellow_pixels - yellow_pixels)
            # 코인 하나당 약 100-300 픽셀 정도 (크기에 따라)
            # 큰 변화가 있으면 코인 수집으로 간주
            if coins_collected > 50:  # 최소 임계값
                reward += 1.0
                print(f"  [Reward] Coin collected! +1.0")

        self.prev_yellow_pixels = yellow_pixels

        # 1-1. 진행도 보상: 코인 수집 진행도에 따른 보상
        if self.initial_yellow_pixels > 0:
            # 진행도 계산: (초기 코인 - 현재 코인) / 초기 코인
            progress = (self.initial_yellow_pixels - yellow_pixels) / self.initial_yellow_pixels
            progress = max(0.0, min(1.0, progress))  # 0~1 사이로 클리핑
            
            # 진행도에 따라 보상 제공 (진행도가 높을수록 더 큰 보상)
            # 예: 0% -> 0, 25% -> 0.5, 50% -> 1.0, 75% -> 1.5, 100% -> 2.0
            progress_reward = progress * 2.0  # 최대 2.0 보상
            
            # 이전 진행도와 비교하여 증가분만 보상 (중복 보상 방지)
            if not hasattr(self, 'prev_progress'):
                self.prev_progress = 0.0
            
            progress_increase = progress - self.prev_progress
            if progress_increase > 0.01:  # 1% 이상 진행도 증가 시
                # 진행도 증가분에 비례한 보상 (최대 0.1 per step)
                incremental_reward = min(progress_increase * 10.0, 0.1)
                reward += incremental_reward
                if progress_increase > 0.05:  # 5% 이상 증가 시 로그
                    print(f"  [Reward] Progress reward! +{incremental_reward:.3f} (Progress: {progress*100:.1f}%)")
                self.prev_progress = progress
        else:
            self.prev_progress = 0.0

        # 2. 초록 영역 도달 보상 (모든 코인 수집 후)
        red_center = colors['red']['center']
        green_pixels = colors['green']['pixels']
        green_mask = colors['green'].get('mask')
        
        # 게임 클리어 여부 확인 (초록 영역에 플레이어가 있는지)
        game_cleared = False
        if yellow_pixels < 50:  # 거의 모든 코인 수집
            if green_pixels > 1000 and red_center is not None and green_mask is not None:
                # 빨간 사각형이 초록 영역에 있는지 확인
                h, w = green_mask.shape[:2]
                if 0 <= red_center[0] < w and 0 <= red_center[1] < h:
                    if green_mask[red_center[1], red_center[0]] > 0:
                        # 목표 도달 (게임 클리어)
                        game_cleared = True
                        reward += 10.0
                        print(f"  [Reward] Reached goal! +10.0")

        # 3. 충돌 및 리셋 감지 (게임 클리어 시 스킵)
        red_center = colors['red']['center']
        red_pixels = colors['red']['pixels']
        blue_center = colors['blue']['center']
        blue_pixels = colors['blue']['pixels']
        
        collision_detected = False
        reset_detected_this_step = False
        
        # 게임 클리어 시 충돌 감지 스킵
        if not game_cleared:
            # 정확한 리셋 감지 (여러 조건 조합)
            reset_detected_this_step = self._detect_reset(colors, red_center, red_pixels, yellow_pixels)
            
            if reset_detected_this_step and not self.reset_detected:
                # 리셋 감지 (중복 방지)
                self.reset_detected = True
                self.consecutive_reset_frames += 1
                collision_detected = True
                reward -= 5.0
                self.deaths += 1
                print(f"  [Reward] Reset detected! -5.0 (Total deaths: {self.deaths})")
                # 리셋 감지 후 상태 초기화
                self._handle_reset(colors)
            elif not reset_detected_this_step:
                # 리셋이 아닌 경우 플래그 초기화
                self.reset_detected = False
                self.consecutive_reset_frames = 0
            
            # 충돌 감지 (리셋 감지와 중복되지 않도록)
            if not reset_detected_this_step:
                # 방법 1: 플레이어가 사라지거나 크기가 크게 줄어듦 → -5.0 점 (게임 리셋)
                if red_pixels < 50 and self.total_steps > 5:
                    collision_detected = True
                    reward -= 5.0
                    self.deaths += 1
                    print(f"  [Reward] Death! -5.0 (Player disappeared, Total deaths: {self.deaths})")
                
                # 방법 2: 플레이어와 적의 중심 거리가 30px 이하 → -2.0 점 (직접 충돌)
                elif (red_center is not None and blue_center is not None and blue_pixels > 100):
                    distance = np.sqrt((red_center[0] - blue_center[0])**2 + 
                                     (red_center[1] - blue_center[1])**2)
                    collision_threshold = 30  # 픽셀 단위
                    if distance < collision_threshold:
                        collision_detected = True
                        reward -= 2.0
                        print(f"  [Reward] Collision! -2.0 (Distance: {distance:.1f}px)")
        
        # 4. 적 회피 보상 (충돌이 없을 때만)
        if not collision_detected and red_center is not None and blue_center is not None:
            distance = np.sqrt((red_center[0] - blue_center[0])**2 + 
                             (red_center[1] - blue_center[1])**2)
            safe_distance = 50  # 안전 거리 (픽셀)
            
            if distance > safe_distance:
                # 적과 충분히 떨어져 있으면 작은 보상
                reward += 0.005  # 회피 보상
            elif distance > 30:
                # 적과 적당히 떨어져 있으면 매우 작은 보상
                reward += 0.001

        # 5. 목표 지향 보상: 목표(초록 영역)로의 거리 감소에 보상 (게임 클리어 전에만)
        if not game_cleared and not collision_detected:
            green_center = colors['green']['center']
            if (red_center is not None and green_center is not None and 
                colors['green']['pixels'] > 100):  # 초록 영역이 충분히 감지될 때만
                # 플레이어와 초록 영역 중심점 사이의 거리 계산
                distance_to_goal = np.sqrt((red_center[0] - green_center[0])**2 + 
                                          (red_center[1] - green_center[1])**2)
                
                if self.prev_distance_to_goal is not None:
                    # 거리 변화량 계산
                    distance_change = self.prev_distance_to_goal - distance_to_goal
                    
                    if distance_change > 0:
                        # 목표에 가까워졌으면 보상 (거리 감소량에 비례)
                        # 거리가 가까울수록 더 큰 보상 (역비례)
                        # 예: 100px -> 50px: 큰 보상, 200px -> 150px: 작은 보상
                        base_reward = distance_change * 0.01
                        # 거리가 가까울수록 보너스 (최대 거리 300px 가정)
                        distance_bonus = max(0, (300 - distance_to_goal) / 300) * 0.05
                        goal_reward = min(base_reward + distance_bonus, 0.15)  # 최대 0.15 보상
                        reward += goal_reward
                        if distance_change > 5:  # 큰 변화일 때만 로그
                            print(f"  [Reward] Moving toward goal! +{goal_reward:.3f} (Distance: {distance_to_goal:.1f}px)")
                    elif distance_change < -5:
                        # 목표에서 멀어졌으면 작은 페널티 (너무 크지 않게)
                        reward -= 0.001
                
                # 현재 거리를 저장
                self.prev_distance_to_goal = distance_to_goal
            elif red_center is None or green_center is None:
                # 플레이어나 목표를 감지하지 못하면 거리 추적 초기화
                self.prev_distance_to_goal = None
        
        # 6. 흰색 영역(시작 지점) 보상: 첫 출발할 때 흰색 부분으로 가면 보상
        if not collision_detected and not game_cleared and red_center is not None:
            white_mask = colors['white'].get('mask')
            white_pixels = colors['white']['pixels']
            if white_mask is not None and white_pixels > 100:
                h, w = white_mask.shape[:2]
                if 0 <= red_center[0] < w and 0 <= red_center[1] < h:
                    if white_mask[red_center[1], red_center[0]] > 0:
                        # 플레이어가 흰색 영역에 있으면 보상
                        # 초기 위치에서 멀어졌을 때만 보상 (시작 지점을 벗어났을 때)
                        if self.initial_red_position is not None:
                            dist_from_start = np.sqrt((red_center[0] - self.initial_red_position[0])**2 + 
                                                    (red_center[1] - self.initial_red_position[1])**2)
                            if dist_from_start > 30:  # 시작 지점에서 30px 이상 떨어졌을 때
                                reward += 0.01  # 흰색 영역에 있으면 작은 보상
                        else:
                            reward += 0.01  # 초기 위치가 없으면 기본 보상

        if red_center is not None:
            self.prev_red_position = red_center

        # 5. 시간 페널티: 너무 오래 걸리면 페널티 (스텝 수에 비례하여 증가)
        base_time_penalty = 0.001  # 기본 시간 페널티
        # 스텝 수가 증가할수록 페널티 증가 (예: 100스텝 = -0.001, 500스텝 = -0.005)
        time_penalty = base_time_penalty * (1 + self.total_steps * 0.001)
        reward -= time_penalty

        return reward

    def _detect_reset(self, colors, red_center, red_pixels, yellow_pixels):
        """
        정확한 리셋 감지 (여러 조건 조합)
        
        리셋 감지 조건:
        1. 플레이어가 초기 위치로 갑자기 돌아감 (거리 기반)
        2. 코인 수가 초기값으로 크게 증가 (리셋으로 인한 코인 복구)
        3. 플레이어가 사라졌다가 다시 나타남 (연속 프레임 체크)
        
        Returns:
            bool: 리셋이 감지되었는지 여부
        """
        if self.total_steps < 10:  # 초기 프레임 제외
            return False
        
        reset_signals = 0  # 리셋 신호 카운트
        
        # 조건 1: 플레이어가 초기 위치로 갑자기 돌아감
        if (red_center is not None and self.initial_red_position is not None and 
            self.prev_red_position is not None):
            dist_to_initial = np.sqrt((red_center[0] - self.initial_red_position[0])**2 + 
                                    (red_center[1] - self.initial_red_position[1])**2)
            prev_dist_to_initial = np.sqrt((self.prev_red_position[0] - self.initial_red_position[0])**2 + 
                                         (self.prev_red_position[1] - self.initial_red_position[1])**2)
            
            # 이전에는 멀었는데 갑자기 초기 위치로 돌아감 (20px 이내)
            if prev_dist_to_initial > 50 and dist_to_initial < 20:
                reset_signals += 1
        
        # 조건 2: 코인 수가 초기값으로 크게 증가 (리셋으로 인한 코인 복구)
        if self.initial_yellow_pixels > 0:
            # 코인이 크게 증가한 경우 (이전보다 200픽셀 이상 증가)
            coin_increase = yellow_pixels - self.prev_yellow_pixels
            # 초기값에 가까워진 경우 (현재 코인이 초기값의 90% 이상)
            if (coin_increase > 200 and 
                yellow_pixels >= self.initial_yellow_pixels * 0.9):
                reset_signals += 1
        
        # 조건 3: 플레이어가 사라졌다가 다시 나타남 (연속 프레임 체크)
        if red_pixels < 50:
            self.consecutive_reset_frames += 1
            # 연속으로 2프레임 이상 사라졌다가 다시 나타남
            if self.consecutive_reset_frames >= 2:
                reset_signals += 1
        else:
            self.consecutive_reset_frames = 0
        
        # 여러 조건을 만족하면 리셋으로 간주 (2개 이상 신호)
        return reset_signals >= 2
    
    def _handle_reset(self, colors):
        """
        리셋 감지 후 상태 초기화
        
        리셋이 감지되었을 때 게임 상태를 초기 상태로 되돌림
        """
        # 초기 위치 재설정 (현재 위치가 초기 위치가 됨)
        if colors['red']['center'] is not None:
            self.initial_red_position = colors['red']['center']
            self.prev_red_position = colors['red']['center']
        
        # 코인 수 재설정
        yellow_pixels = colors['yellow']['pixels']
        if yellow_pixels > 0:
            self.initial_yellow_pixels = yellow_pixels
            self.prev_yellow_pixels = yellow_pixels
        
        # 진행도 초기화
        self.prev_progress = 0.0
        
        # 목표 거리 초기화
        self.prev_distance_to_goal = None
        
        print(f"  [Reset] Game state reset (coins: {yellow_pixels} pixels, position: {colors['red']['center']})")

    def _check_done(self, observation, colors):
        """
        에피소드 종료 조건 체크 (World's Hardest Game)

        종료 조건:
        1. 초록 영역 도달 (승리)
        2. 플레이어 사망 (플레이어가 사라지거나 리셋됨)
        3. 최대 스텝 수 도달 (타임아웃)
        4. 너무 많은 사망 (실패)
        """
        # 1. 승리 조건: 모든 코인을 수집하고 초록 영역에 도달
        yellow_pixels = colors['yellow']['pixels']
        green_pixels = colors['green']['pixels']
        red_center = colors['red']['center']

        if yellow_pixels < 50 and green_pixels > 1000 and red_center is not None:
            print(f"  [Done] Victory! Level completed.")
            return True

        # 2. 플레이어 사망: 플레이어가 사라지거나 크기가 크게 줄어듦
        red_pixels = colors['red']['pixels']
        if red_pixels < 50 and self.total_steps > 5:  # 초기 프레임 제외
            print(f"  [Done] Player died (pixels: {red_pixels}).")
            return True

        # 3. 타임아웃
        max_steps = 1000  # 최대 1000 스텝
        if self.total_steps >= max_steps:
            print(f"  [Done] Timeout at {self.total_steps} steps.")
            return True

        # 4. 너무 많은 사망 (옵션, 학습 초기에는 끄는 것이 좋음)
        # if self.deaths >= 10:
        #     print(f"  [Done] Too many deaths: {self.deaths}")
        #     return True

        return False

    def close(self):
        """환경 종료"""
        # Elmedia Player 종료
        script = f'''
        tell application "{self.window_name}"
            quit
        end tell
        '''
        try:
            subprocess.run(['osascript', '-e', script], timeout=2)
            print("Game closed")
        except Exception as e:
            print(f"Failed to close game: {e}")

    def get_observation_shape(self):
        """관찰 공간의 shape 반환 (프레임 스택 포함)"""
        if self.grayscale:
            # 그레이스케일: (H, W, 1) * 4 = (H, W, 4)
            return (*self.resize_shape, self.frame_stack_size)
        else:
            # RGB: (H, W, 3) * 4 = (H, W, 12)
            return (*self.resize_shape, 3 * self.frame_stack_size)

    def render(self, mode='human'):
        """렌더링 (이미 화면에 표시되므로 패스)"""
        pass
