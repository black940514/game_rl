import numpy as np
import pyautogui
import mss
import time
from PIL import Image
import subprocess
import os
import cv2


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
        grayscale=True,  # 그레이스케일 변환 여부
        resize_shape=(84, 84),  # 리사이즈 크기
    ):
        self.swf_file_path = swf_file_path
        self.window_name = window_name
        self.screen_region = screen_region
        self.frame_skip = frame_skip
        self.grayscale = grayscale
        self.resize_shape = resize_shape

        # 액션 공간 정의 (기본값: 방향키 + 스페이스)
        if action_space is None:
            self.action_space = ['left', 'right', 'up', 'down', 'space', 'noop']
        else:
            self.action_space = action_space

        self.n_actions = len(self.action_space)

        # 화면 캡처 도구
        self.sct = mss.mss()

        # 게임 실행 여부
        self.game_running = False
        self.game_process = None  # 게임 프로세스 추적

        # 이전 프레임 저장 (프레임 스택용)
        self.prev_frames = []

        # 게임 상태 추적 (World's Hardest Game)
        self.prev_yellow_pixels = 0  # 이전 프레임의 노란색 픽셀 수
        self.initial_yellow_pixels = 0  # 초기 노란색 픽셀 수
        self.deaths = 0  # 사망 횟수
        self.total_steps = 0  # 총 스텝 수
        self.prev_red_position = None  # 이전 빨간 사각형 위치
        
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

        # 픽셀 수 계산
        red_pixels = np.sum(mask_red > 0)
        blue_pixels = np.sum(mask_blue > 0)
        yellow_pixels = np.sum(mask_yellow > 0)
        green_pixels = np.sum(mask_green > 0)

        # 중심 좌표 계산
        def get_center(mask):
            moments = cv2.moments(mask)
            if moments['m00'] > 0:
                cx = int(moments['m10'] / moments['m00'])
                cy = int(moments['m01'] / moments['m00'])
                return (cx, cy)
            return None

        return {
            'red': {'pixels': red_pixels, 'center': get_center(mask_red)},
            'blue': {'pixels': blue_pixels, 'center': get_center(mask_blue)},
            'yellow': {'pixels': yellow_pixels, 'center': get_center(mask_yellow)},
            'green': {'pixels': green_pixels, 'center': get_center(mask_green)},
        }

    def send_key(self, key, hold_duration=0.04):
        """
        키 이벤트 전송 (표준: 눌렀다 떼기)
        
        ✅ 입력은 "키 눌렀다 떼기"를 표준으로
        계속 누름(keyDown 유지)은 버그가 잘 납니다(특히 포커스 흔들릴 때)
        기본은: keyDown → 짧게(20~60ms) → keyUp
        """
        try:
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
        
        # 마지막 관찰값 사용 (또는 평균)
        if observations:
            observation = observations[-1]  # 마지막 프레임 사용
            rgb_image = rgb_images[-1]
        else:
            # 캡처 실패 시 기본값
            observation, rgb_image = self.capture_screen(return_rgb=True)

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

        return observation, reward, done, info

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
        self.prev_yellow_pixels = 0
        self.initial_yellow_pixels = 0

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
                self.prev_red_position = colors['red']['center']
        except Exception as e:
            print(f"Warning: Failed to capture initial state: {e}")
            # 기본 관찰값 반환
            observation = self.capture_screen(return_rgb=False)

        print(f"Environment reset complete (initial coins: {self.initial_yellow_pixels} pixels)")
        return observation

    def _calculate_reward(self, observation, colors):
        """
        보상 계산 (World's Hardest Game)

        보상 설계:
        - 노란 코인 수집: +1.0 per coin
        - 초록 영역 도달 (모든 코인 수집 후): +10.0
        - 파란 적과 충돌 (사망): -1.0
        - 목표를 향한 이동: +0.01
        - 시간 경과: -0.001 (시간 페널티)
        """
        reward = 0.0

        # 1. 코인 수집 보상
        yellow_pixels = colors['yellow']['pixels']
        if yellow_pixels < self.prev_yellow_pixels:
            coins_collected = (self.prev_yellow_pixels - yellow_pixels)
            # 코인 하나당 약 100-300 픽셀 정도 (크기에 따라)
            # 큰 변화가 있으면 코인 수집으로 간주
            if coins_collected > 50:  # 최소 임계값
                reward += 1.0
                print(f"  [Reward] Coin collected! +1.0")

        self.prev_yellow_pixels = yellow_pixels

        # 2. 초록 영역 도달 보상 (모든 코인 수집 후)
        red_center = colors['red']['center']
        green_pixels = colors['green']['pixels']

        if yellow_pixels < 50:  # 거의 모든 코인 수집
            if green_pixels > 1000 and red_center is not None:
                # 빨간 사각형이 초록 영역에 있는지 확인
                # 초록색 픽셀이 많고 빨간색이 감지되면 목표 도달
                reward += 10.0
                print(f"  [Reward] Reached goal! +10.0")

        # 3. 파란 적과의 충돌 감지
        # 빨간 사각형이 사라지거나 크기가 크게 줄어들면 충돌로 간주
        red_pixels = colors['red']['pixels']
        if red_pixels < 50 and self.total_steps > 5:  # 초기 프레임 제외
            reward -= 1.0
            self.deaths += 1
            print(f"  [Reward] Death! -1.0 (Total deaths: {self.deaths})")

        # 4. 이동 보상 (목표를 향한 이동)
        if red_center is not None and self.prev_red_position is not None:
            # 초록 영역의 중심 (보통 오른쪽 끝)
            # 간단히 오른쪽/위쪽으로 이동하는 것에 작은 보상
            dx = red_center[0] - self.prev_red_position[0]
            dy = red_center[1] - self.prev_red_position[1]

            # 오른쪽으로 이동하면 약간의 보상
            if dx > 0:
                reward += 0.01

        if red_center is not None:
            self.prev_red_position = red_center

        # 5. 시간 페널티
        reward -= 0.001

        return reward

    def _check_done(self, observation, colors):
        """
        에피소드 종료 조건 체크 (World's Hardest Game)

        종료 조건:
        1. 초록 영역 도달 (승리)
        2. 최대 스텝 수 도달 (타임아웃)
        3. 너무 많은 사망 (실패)
        """
        # 1. 승리 조건: 모든 코인을 수집하고 초록 영역에 도달
        yellow_pixels = colors['yellow']['pixels']
        green_pixels = colors['green']['pixels']
        red_center = colors['red']['center']

        if yellow_pixels < 50 and green_pixels > 1000 and red_center is not None:
            print(f"  [Done] Victory! Level completed.")
            return True

        # 2. 타임아웃
        max_steps = 1000  # 최대 1000 스텝
        if self.total_steps >= max_steps:
            print(f"  [Done] Timeout at {self.total_steps} steps.")
            return True

        # 3. 너무 많은 사망 (옵션, 학습 초기에는 끄는 것이 좋음)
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
        """관찰 공간의 shape 반환"""
        if self.grayscale:
            return (*self.resize_shape, 1)
        else:
            return (*self.resize_shape, 3)

    def render(self, mode='human'):
        """렌더링 (이미 화면에 표시되므로 패스)"""
        pass
