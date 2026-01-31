"""
World's Hardest Game - RL Training GUI V2
모든 기능이 통합된 완전한 GUI 프로그램
"""
import sys
import os
import time
import json
import numpy as np
import cv2
import mss
from collections import deque
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QSlider, QTextEdit, QGroupBox, QGridLayout,
    QComboBox, QSpinBox, QTabWidget, QProgressBar, QCheckBox, QSplitter
)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap, QFont
import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from environment import SWFGameEnv
from region_selector import RegionSelectorWidget
import pyautogui


class RewardPlotCanvas(FigureCanvas):
    """보상 그래프 캔버스"""
    def __init__(self, parent=None, width=5, height=3):
        fig = Figure(figsize=(width, height), dpi=100)
        self.axes = fig.add_subplot(111)
        super().__init__(fig)
        self.setParent(parent)

        self.rewards = deque(maxlen=100)
        self.steps = deque(maxlen=100)

    def update_plot(self, step, reward):
        """그래프 업데이트"""
        self.steps.append(step)
        self.rewards.append(reward)

        self.axes.clear()
        self.axes.plot(list(self.steps), list(self.rewards), 'b-', linewidth=2)
        self.axes.set_xlabel('Step')
        self.axes.set_ylabel('Reward')
        self.axes.set_title('Reward per Step')
        self.axes.grid(True, alpha=0.3)
        self.draw()


class GameGUI(QMainWindow):
    """메인 GUI 윈도우"""
    def __init__(self):
        super().__init__()
        self.setFocusPolicy(Qt.StrongFocus)  # 키보드 입력을 받기 위해
        self.env = None
        self.screen_region = None  # 선택된 화면 영역
        self.sct = mss.mss()  # 화면 캡처 객체

        # 실시간 화면 표시
        self.preview_timer = None
        self.showing_preview = False

        # 게임 실행 상태
        self.game_running = False
        self.current_step = 0
        self.total_reward = 0.0
        self.episode_count = 0

        # 통계
        self.episode_rewards = deque(maxlen=100)
        self.episode_steps = deque(maxlen=100)

        # 게임 타이머
        self.game_timer = None

        # 게임 실행 프로세스
        self.game_process = None
        
        # 포커스 관리
        self.last_focus_time = 0
        self.focus_interval = 0.5  # 0.5초마다 포커스 확인
        
        # 학습 통계
        self.coins_collected = 0  # 수집한 코인 수
        self.last_yellow_pixels = 0  # 이전 프레임의 노란색 픽셀 수
        self.initial_yellow_pixels = 0  # 초기 노란색 픽셀 수 (진행도 계산용)
        self.prev_progress = 0.0  # 이전 진행도 (진행도 보상용)
        self.current_image = None  # 현재 이미지 저장
        # 액션 분포 (기본 방향 + 대각선 조합)
        self.action_counts = {
            'up': 0, 'down': 0, 'left': 0, 'right': 0,
            'up+right': 0, 'up+left': 0, 'down+right': 0, 'down+left': 0,
            'space': 0, 'noop': 0
        }
        self.recent_rewards = deque(maxlen=50)  # 최근 보상들
        self.recent_actions = deque(maxlen=50)  # 최근 액션들
        self.deaths = 0  # 사망 횟수
        self.prev_player_pos = None  # 이전 플레이어 위치 (리셋 감지용)
        self.initial_player_pos = None  # 초기 플레이어 위치
        self.reset_detected = False  # 리셋 감지 플래그 (중복 감지 방지)
        self.consecutive_reset_frames = 0  # 연속 리셋 프레임 수

        # Elmedia 재생 클릭 좌표 (두 개의 Play 버튼)
        self.play_click_positions = []  # [(x1, y1), (x2, y2)]
        self.play_pos_index = 0  # 현재 저장할 좌표 인덱스 (0: 첫 번째, 1: 두 번째)

        # 캡쳐 영역 저장 파일 경로
        self.region_config_file = 'screen_region.json'
        
        self.init_ui()
        
        # 저장된 영역 자동 로드
        self.load_screen_region(silent=True)

    def init_ui(self):
        """UI 초기화"""
        self.setWindowTitle('World\'s Hardest Game - RL Training GUI')
        self.setGeometry(100, 100, 750, 600)  # 기본 크기 증가
        self.setMinimumSize(600, 500)  # 최소 크기 설정

        # 중앙 위젯
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # 메인 레이아웃
        main_layout = QHBoxLayout()
        central_widget.setLayout(main_layout)

        # Splitter로 크기 조정 가능하게
        splitter = QSplitter(Qt.Horizontal)

        # ===== 왼쪽: 화면 표시 =====
        left_panel = self.create_screen_panel()
        splitter.addWidget(left_panel)

        # ===== 오른쪽: 제어 및 통계 =====
        right_panel = self.create_control_panel()
        splitter.addWidget(right_panel)

        # 초기 비율 설정 (3:2)
        splitter.setSizes([300, 200])

        main_layout.addWidget(splitter)

        self.statusBar().showMessage('준비됨 - 먼저 "영역 선택" 버튼을 클릭하세요')

    def create_screen_panel(self):
        """화면 표시 패널"""
        panel = QGroupBox("화면")
        layout = QVBoxLayout()

        # 버튼들
        button_layout = QHBoxLayout()

        self.select_region_btn = QPushButton("캡쳐 영역 선택")
        self.select_region_btn.clicked.connect(self.select_screen_region)
        button_layout.addWidget(self.select_region_btn)

        self.save_region_btn = QPushButton("영역 저장")
        self.save_region_btn.clicked.connect(self.save_screen_region)
        self.save_region_btn.setEnabled(False)
        button_layout.addWidget(self.save_region_btn)

        self.load_region_btn = QPushButton("영역 불러오기")
        self.load_region_btn.clicked.connect(self.load_screen_region)
        button_layout.addWidget(self.load_region_btn)

        self.toggle_preview_btn = QPushButton("화면 보이기")
        self.toggle_preview_btn.clicked.connect(self.toggle_screen_preview)
        self.toggle_preview_btn.setEnabled(False)
        button_layout.addWidget(self.toggle_preview_btn)

        self.original_res_btn = QPushButton("원본 해상도")
        self.original_res_btn.clicked.connect(self.show_original_resolution)
        self.original_res_btn.setEnabled(False)
        button_layout.addWidget(self.original_res_btn)

        layout.addLayout(button_layout)

        # 영역 정보 표시
        self.region_info_label = QLabel("영역: 선택되지 않음")
        self.region_info_label.setStyleSheet("QLabel { background-color: #2e2e2e; color: #fff; padding: 5px; }")
        layout.addWidget(self.region_info_label)

        # 화면 표시 영역
        self.screen_label = QLabel()
        self.screen_label.setAlignment(Qt.AlignCenter)
        self.screen_label.setMinimumSize(200, 150)  # 최소 크기 축소
        self.screen_label.setStyleSheet("QLabel { background-color: #1e1e1e; border: 2px solid #444; }")
        self.screen_label.setText("화면을 표시하려면\n1. 게임을 실행하세요\n2. '영역 선택' 버튼을 클릭하세요\n3. '화면 보이기' 버튼을 클릭하세요")
        layout.addWidget(self.screen_label, stretch=1)  # stretch 추가
        
        # 실시간 학습 정보 표시
        learning_info_layout = QVBoxLayout()
        learning_info_group = QGroupBox("실시간 학습 정보")
        
        self.current_reward_label = QLabel("현재 보상: 0.000")
        self.current_reward_label.setStyleSheet("QLabel { font-size: 14px; font-weight: bold; color: #4CAF50; }")
        learning_info_layout.addWidget(self.current_reward_label)
        
        self.avg_reward_label = QLabel("평균 보상 (최근 50): 0.000")
        self.avg_reward_label.setStyleSheet("QLabel { font-size: 12px; color: #2196F3; }")
        learning_info_layout.addWidget(self.avg_reward_label)
        
        self.coins_label = QLabel("수집한 코인: 0")
        self.coins_label.setStyleSheet("QLabel { font-size: 12px; color: #FFC107; }")
        learning_info_layout.addWidget(self.coins_label)
        
        learning_info_group.setLayout(learning_info_layout)
        layout.addWidget(learning_info_group)

        # 색상 감지 정보
        color_info_layout = QHBoxLayout()
        self.red_info = QLabel("빨강(플레이어): - px")
        self.blue_info = QLabel("파랑(적): - px")
        self.green_info = QLabel("초록(안전지대): - px")
        self.black_info = QLabel("검정(장애물): - px")

        for label in [self.red_info, self.blue_info, self.green_info, self.black_info]:
            label.setStyleSheet("QLabel { background-color: #2e2e2e; color: #fff; padding: 5px; }")
            color_info_layout.addWidget(label)

        layout.addLayout(color_info_layout)

        panel.setLayout(layout)
        return panel

    def create_control_panel(self):
        """제어 패널"""
        panel = QWidget()
        layout = QVBoxLayout()

        # 탭
        tabs = QTabWidget()
        tabs.addTab(self.create_control_tab(), "제어")
        tabs.addTab(self.create_stats_tab(), "통계")
        tabs.addTab(self.create_graph_tab(), "그래프")

        layout.addWidget(tabs)

        # 로그
        log_group = QGroupBox("로그")
        log_layout = QVBoxLayout()
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMinimumHeight(100)  # 최소 높이
        self.log_text.setMaximumHeight(150)  # 최대 높이 줄임
        self.log_text.setStyleSheet("QTextEdit { background-color: #1e1e1e; color: #00ff00; font-family: monospace; font-size: 10px; }")
        log_layout.addWidget(self.log_text)
        log_group.setLayout(log_layout)
        layout.addWidget(log_group)

        panel.setLayout(layout)
        return panel

    def create_control_tab(self):
        """제어 탭"""
        widget = QWidget()
        layout = QVBoxLayout()

        # 게임 실행
        game_group = QGroupBox("게임 실행")
        game_layout = QGridLayout()

        self.launch_game_btn = QPushButton("게임 실행")
        self.launch_game_btn.clicked.connect(self.launch_game)
        game_layout.addWidget(self.launch_game_btn, 0, 0)

        self.focus_game_btn = QPushButton("게임 포커스")
        self.focus_game_btn.clicked.connect(self.focus_game)
        self.focus_game_btn.setEnabled(False)
        game_layout.addWidget(self.focus_game_btn, 0, 1)

        # Play 버튼 자동 클릭 설정
        self.set_play_pos_btn = QPushButton("Play 버튼 좌표 저장")
        self.set_play_pos_btn.clicked.connect(self.set_play_pos_from_cursor)

        self.click_play_btn = QPushButton("Play 버튼 클릭 (테스트)")
        self.click_play_btn.clicked.connect(self.click_play_button)
        self.click_play_btn.setEnabled(False)

        self.auto_play_checkbox = QCheckBox("게임 실행 후 자동 Play 클릭")
        self.auto_play_checkbox.setChecked(True)

        game_layout.addWidget(self.set_play_pos_btn, 1, 0)
        game_layout.addWidget(self.click_play_btn, 1, 1)
        game_layout.addWidget(self.auto_play_checkbox, 2, 0, 1, 2)

        game_group.setLayout(game_layout)
        layout.addWidget(game_group)

        # 제어
        control_group = QGroupBox("AI 제어")
        control_layout = QGridLayout()

        self.start_btn = QPushButton("시작")
        self.start_btn.clicked.connect(self.start_ai)
        self.start_btn.setEnabled(False)
        control_layout.addWidget(self.start_btn, 0, 0)

        self.pause_btn = QPushButton("일시정지")
        self.pause_btn.clicked.connect(self.pause_ai)
        self.pause_btn.setEnabled(False)
        control_layout.addWidget(self.pause_btn, 0, 1)

        self.stop_btn = QPushButton("중지")
        self.stop_btn.clicked.connect(self.stop_ai)
        self.stop_btn.setEnabled(False)
        control_layout.addWidget(self.stop_btn, 1, 0, 1, 2)

        control_group.setLayout(control_layout)
        layout.addWidget(control_group)

        # 설정
        settings_group = QGroupBox("설정")
        settings_layout = QGridLayout()

        settings_layout.addWidget(QLabel("액션 모드:"), 0, 0)
        self.action_mode_combo = QComboBox()
        self.action_mode_combo.addItems(["Random", "Manual"])
        settings_layout.addWidget(self.action_mode_combo, 0, 1)

        settings_layout.addWidget(QLabel("속도:"), 1, 0)
        self.speed_slider = QSlider(Qt.Horizontal)
        self.speed_slider.setMinimum(1)
        self.speed_slider.setMaximum(50)
        self.speed_slider.setValue(5)
        settings_layout.addWidget(self.speed_slider, 1, 1)
        self.speed_label = QLabel("5 FPS")
        settings_layout.addWidget(self.speed_label, 1, 2)
        self.speed_slider.valueChanged.connect(lambda v: self.speed_label.setText(f"{v} FPS"))

        settings_group.setLayout(settings_layout)
        layout.addWidget(settings_group)

        layout.addStretch()
        widget.setLayout(layout)
        return widget

    def create_stats_tab(self):
        """통계 탭"""
        widget = QWidget()
        layout = QVBoxLayout()

        # 현재 상태
        current_group = QGroupBox("현재 상태")
        current_layout = QGridLayout()

        self.step_label = QLabel("Step: 0")
        self.reward_label = QLabel("Reward: 0.000")
        self.total_reward_label = QLabel("Total: 0.000")
        self.deaths_label = QLabel("Deaths: 0")

        current_layout.addWidget(self.step_label, 0, 0)
        current_layout.addWidget(self.reward_label, 0, 1)
        current_layout.addWidget(self.total_reward_label, 1, 0)
        current_layout.addWidget(self.deaths_label, 1, 1)

        current_group.setLayout(current_layout)
        layout.addWidget(current_group)

        # 액션 분포
        action_group = QGroupBox("액션 분포 (최근 50 스텝)")
        action_layout = QVBoxLayout()
        
        self.action_dist_labels = {}
        # 기본 방향 + 대각선 조합 액션
        action_names = ['up', 'down', 'left', 'right', 'up+right', 'up+left', 'down+right', 'down+left', 'space', 'noop']
        for action in action_names:
            label = QLabel(f"{action:10s}: 0 (0.0%)")
            label.setStyleSheet("QLabel { font-family: monospace; }")
            self.action_dist_labels[action] = label
            action_layout.addWidget(label)
        
        action_group.setLayout(action_layout)
        layout.addWidget(action_group)

        # 전체 통계
        overall_group = QGroupBox("전체 통계")
        overall_layout = QGridLayout()

        self.episode_label = QLabel("Episode: 0")
        self.episode_avg_reward_label = QLabel("Avg Reward: 0.000")
        self.best_reward_label = QLabel("Best: 0.000")

        overall_layout.addWidget(self.episode_label, 0, 0)
        overall_layout.addWidget(self.episode_avg_reward_label, 0, 1)
        overall_layout.addWidget(self.best_reward_label, 1, 0)

        overall_group.setLayout(overall_layout)
        layout.addWidget(overall_group)

        layout.addStretch()
        widget.setLayout(layout)
        return widget

    def create_graph_tab(self):
        """그래프 탭"""
        widget = QWidget()
        layout = QVBoxLayout()

        self.reward_canvas = RewardPlotCanvas(widget, width=4, height=3)  # 크기 줄임
        layout.addWidget(self.reward_canvas)

        widget.setLayout(layout)
        return widget

    def select_screen_region(self):
        """화면 영역 선택"""
        self.log("투명 캡쳐창을 이동/리사이즈한 뒤 Enter를 누르세요.")

        # 가비지 컬렉션으로 창이 즉시 닫히지 않도록 참조 유지
        if getattr(self, "_region_selector", None):
            try:
                self._region_selector.close()
            except Exception:
                pass
        self._region_selector = RegionSelectorWidget()
        self._region_selector.region_selected.connect(self.on_region_selected)
        self._region_selector.show()

    def on_region_selected(self, region):
        """영역 선택 완료"""
        self.screen_region = region
        self.region_info_label.setText(
            f"영역: ({region['left']}, {region['top']}, {region['width']}, {region['height']})"
        )
        self.log(f"영역이 선택되었습니다: {region['width']}x{region['height']} (Enter로 확정됨)")

        # 버튼 활성화
        self.save_region_btn.setEnabled(True)
        self.toggle_preview_btn.setEnabled(True)
        self.original_res_btn.setEnabled(True)
        self.start_btn.setEnabled(True)

        self.statusBar().showMessage('영역 선택 완료 - "화면 보이기"를 클릭하세요')

    def save_screen_region(self):
        """캡쳐 영역 저장"""
        if not self.screen_region:
            self.log("저장할 영역이 없습니다.")
            return
        
        try:
            with open(self.region_config_file, 'w', encoding='utf-8') as f:
                json.dump(self.screen_region, f, indent=2)
            self.log(f"영역이 저장되었습니다: {self.region_config_file}")
            self.log(f"  좌표: ({self.screen_region['left']}, {self.screen_region['top']}, {self.screen_region['width']}, {self.screen_region['height']})")
        except Exception as e:
            self.log(f"영역 저장 실패: {e}")

    def load_screen_region(self, silent=False):
        """캡쳐 영역 불러오기"""
        if not os.path.exists(self.region_config_file):
            if not silent:
                self.log(f"저장된 영역 파일을 찾을 수 없습니다: {self.region_config_file}")
            return
        
        try:
            with open(self.region_config_file, 'r', encoding='utf-8') as f:
                region = json.load(f)
            
            # 영역 설정
            self.screen_region = region
            self.region_info_label.setText(
                f"영역: ({region['left']}, {region['top']}, {region['width']}, {region['height']})"
            )
            
            # 버튼 활성화
            self.save_region_btn.setEnabled(True)
            self.toggle_preview_btn.setEnabled(True)
            self.original_res_btn.setEnabled(True)
            self.start_btn.setEnabled(True)
            
            if not silent:
                self.log(f"영역을 불러왔습니다: {region['width']}x{region['height']}")
                self.log(f"  좌표: ({region['left']}, {region['top']}, {region['width']}, {region['height']})")
            else:
                self.log(f"저장된 영역을 자동으로 불러왔습니다: {region['width']}x{region['height']}")
        except Exception as e:
            if not silent:
                self.log(f"영역 불러오기 실패: {e}")

    def toggle_screen_preview(self):
        """화면 미리보기 토글"""
        if self.showing_preview:
            # 중지
            if self.preview_timer:
                self.preview_timer.stop()
            self.showing_preview = False
            self.toggle_preview_btn.setText("화면 보이기")
            self.log("화면 미리보기 중지")
        else:
            # 시작
            if not self.preview_timer:
                self.preview_timer = QTimer()
                self.preview_timer.timeout.connect(self.update_screen_preview)

            self.preview_timer.start(16)  # 약 60 FPS (실시간 미리보기)
            self.showing_preview = True
            self.toggle_preview_btn.setText("화면 숨기기")
            self.log("화면 미리보기 시작 (60 FPS)")

    def update_screen_preview(self):
        """화면 미리보기 업데이트"""
        if not self.screen_region:
            return

        try:
            # 화면 캡처
            screenshot = self.sct.grab(self.screen_region)
            img = np.array(screenshot)
            # BGRA -> RGB 변환 (mss는 BGRA를 반환하므로 RGB로 변환 필요)
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
            
            # 현재 이미지 저장 (클릭 좌표 변환용)
            self.current_image = img.copy()

            # 색상 감지
            colors = self.detect_colors(img)

            # 시각화
            vis_img = self.visualize_colors(img, colors)

            # 화면 표시
            self.update_image_label(self.screen_label, vis_img)

            # 색상 정보 업데이트
            self.red_info.setText(f"빨강(플레이어): {colors['red']['pixels']} px")
            self.blue_info.setText(f"파랑(적): {colors['blue']['pixels']} px")
            self.green_info.setText(f"초록(안전지대): {colors['green']['pixels']} px")
            if 'black' in colors:
                self.black_info.setText(f"검정(장애물): {colors['black']['pixels']} px")

        except Exception as e:
            self.log(f"화면 캡처 오류: {e}")

    def show_original_resolution(self):
        """원본 해상도로 표시"""
        if not self.screen_region:
            return

        try:
            screenshot = self.sct.grab(self.screen_region)
            img = np.array(screenshot)
            # BGRA -> RGB 변환
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)

            # 색상 감지 및 시각화
            colors = self.detect_colors(img)
            vis_img = self.visualize_colors(img, colors)

            # 원본 크기로 표시 (스케일링 없음)
            height, width, channel = vis_img.shape
            bytes_per_line = 3 * width
            q_image = QImage(vis_img.data, width, height, bytes_per_line, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(q_image)

            self.screen_label.setPixmap(pixmap)
            self.log(f"원본 해상도 표시: {width}x{height}")

        except Exception as e:
            self.log(f"원본 해상도 표시 오류: {e}")

    def launch_game(self):
        """게임 실행"""
        import subprocess

        swf_file = '/Users/kimtaeyoun/Personal/game_rl/game.swf'
        if not os.path.exists(swf_file):
            self.log(f"오류: 게임 파일을 찾을 수 없습니다: {swf_file}")
            return

        self.log("게임을 실행합니다...")
        
        try:
            # Elmedia Player로 SWF 파일 실행
            self.game_process = subprocess.Popen(
                ['open', '-a', 'Elmedia Player', swf_file],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE
            )
            
            # 프로세스가 정상적으로 시작되었는지 확인 (종료되었더라도 Elmedia가 열린다면 계속 진행)
            time.sleep(1)
            if self.game_process.poll() is not None:
                stdout, stderr = self.game_process.communicate()
                error_msg = stderr.decode('utf-8') if stderr else "알 수 없는 오류"
                self.log(f"경고: 실행 확인 중 오류가 보고되었지만 계속 진행합니다. ({error_msg})")
            
            self.log("Elmedia Player를 실행했습니다. 게임이 로드될 때까지 기다립니다...")
            time.sleep(2)  # 파일이 열릴 때까지 대기
            
            # Elmedia Player 프로세스 확인
            check_script = '''
            tell application "System Events"
                exists process "Elmedia Player"
            end tell
            '''
            try:
                result = subprocess.run(
                    ['osascript', '-e', check_script],
                    capture_output=True,
                    text=True,
                    timeout=5
                )
                if result.stdout.strip() == "true":
                    self.log("Elmedia Player가 실행되었습니다. 재생을 시작합니다...")
                    
                    # Elmedia Player에 포커스를 맞추고 재생 시작
                    play_script = '''
                    tell application "Elmedia Player"
                        activate
                        delay 0.5
                        tell application "System Events"
                            tell process "Elmedia Player"
                                -- 스페이스바로 재생 (일반적인 미디어 플레이어 단축키)
                                key code 49
                            end tell
                        end tell
                    end tell
                    '''
                    
                    try:
                        subprocess.run(
                            ['osascript', '-e', play_script],
                            capture_output=True,
                            text=True,
                            timeout=5
                        )
                        self.log("재생 명령을 전송했습니다.")
                        time.sleep(1)  # 재생이 시작될 때까지 대기
                    except Exception as e:
                        self.log(f"재생 명령 전송 실패: {e}")
                        self.log("수동으로 Play 버튼을 눌러주세요.")

                    # 자동 Play 클릭 (좌표 지정 시)
                    if self.auto_play_checkbox.isChecked():
                        if len(self.play_click_positions) > 0:
                            self.log(f"자동 재생 클릭 시작 ({len(self.play_click_positions)}개 버튼)...")
                            self.focus_game()
                            time.sleep(0.3)
                            
                            # 저장된 모든 좌표를 순서대로 클릭
                            for i, (x, y) in enumerate(self.play_click_positions):
                                pyautogui.click(x, y)
                                self.log(f"Play 버튼 {i+1} 클릭: ({x}, {y})")
                                if i < len(self.play_click_positions) - 1:
                                    time.sleep(0.5)  # 버튼 사이 대기
                        else:
                            self.log("자동 재생 좌표가 설정되지 않았습니다. 수동으로 Play를 눌러주세요.")
                    
                    self.launch_game_btn.setEnabled(False)
                    self.focus_game_btn.setEnabled(True)
                    self.log("게임이 실행되었습니다!")
                else:
                    self.log("경고: Elmedia Player 프로세스를 확인할 수 없습니다.")
            except Exception as e:
                self.log(f"프로세스 확인 중 오류: {e}")
                # 프로세스 확인 실패해도 계속 진행
                self.launch_game_btn.setEnabled(False)
                self.focus_game_btn.setEnabled(True)
                self.log("게임 실행을 시도했습니다. Elmedia Player 창을 확인하세요.")
                
        except FileNotFoundError:
            self.log("오류: 'open' 명령어를 찾을 수 없습니다. (macOS가 아닌가요?)")
        except Exception as e:
            self.log(f"오류: 게임 실행 중 예외 발생 - {str(e)}")
            import traceback
            self.log(traceback.format_exc())

    def focus_game(self, silent=False):
        """게임에 포커스"""
        import subprocess
        try:
            script = '''
            tell application "Elmedia Player"
                activate
            end tell
            '''
            subprocess.run(['osascript', '-e', script], timeout=1)
            if not silent:
                self.log("게임에 포커스를 맞췄습니다")
        except Exception as e:
            if not silent:
                self.log(f"포커스 설정 실패: {e}")

    def set_play_pos_from_cursor(self):
        """Play 버튼을 직접 클릭하도록 요청한 뒤 좌표를 가져온다"""
        if self.play_pos_index == 0:
            self.log("첫 번째 Play 버튼을 클릭하세요... (1초 후 좌표를 읽습니다)")
        else:
            self.log("두 번째 Play 버튼을 클릭하세요... (1초 후 좌표를 읽습니다)")
        # 사용자가 버튼을 실제로 클릭할 시간을 준 뒤 좌표를 읽어온다
        QTimer.singleShot(1000, self._capture_play_pos)

    def _capture_play_pos(self):
        """지연 후 커서 좌표를 캡처"""
        pos = pyautogui.position()
        
        # 좌표 리스트 초기화 (첫 번째 좌표 저장 시)
        if self.play_pos_index == 0:
            self.play_click_positions = []
        
        # 좌표 저장
        self.play_click_positions.append((pos.x, pos.y))
        self.log(f"Play 좌표 {self.play_pos_index + 1} 저장: ({pos.x}, {pos.y})")
        
        # 다음 좌표로 이동
        self.play_pos_index += 1
        
        # 두 개의 좌표를 모두 저장했으면 완료
        if self.play_pos_index >= 2:
            self.play_pos_index = 0  # 리셋
            self.click_play_btn.setEnabled(True)
            self.log(f"두 개의 Play 좌표 저장 완료: {self.play_click_positions}")
        else:
            # 아직 하나 더 저장해야 함
            self.log("다음 Play 버튼 좌표를 저장하세요. 버튼을 다시 클릭하세요.")

    def click_play_button(self):
        """Play 버튼들을 순서대로 클릭 (테스트용)"""
        if len(self.play_click_positions) == 0:
            self.log("저장된 Play 좌표가 없습니다.")
            return
        
        # Elmedia 활성화
        self.focus_game()
        time.sleep(0.2)
        
        # 저장된 모든 좌표를 순서대로 클릭
        for i, (x, y) in enumerate(self.play_click_positions):
            pyautogui.click(x, y)
            self.log(f"Play 버튼 {i+1} 클릭: ({x}, {y})")
            if i < len(self.play_click_positions) - 1:
                time.sleep(0.3)  # 버튼 사이 대기

    def start_ai(self):
        """AI 시작"""
        if not self.screen_region:
            self.log("오류: 먼저 영역을 선택하세요!")
            return

        # 화면 미리보기가 실행 중이면 중지 (충돌 방지)
        if self.showing_preview:
            self.toggle_screen_preview()

        self.game_running = True
        self.current_step = 0
        self.total_reward = 0.0
        self.coins_collected = 0  # 코인 수집 초기화
        self.initial_yellow_pixels = 0  # 초기 코인 수 초기화
        self.prev_progress = 0.0  # 진행도 초기화
        self.prev_distance_to_goal = None  # 목표 거리 초기화
        # 액션 카운트 초기화 (기본 방향 + 대각선 조합)
        self.action_counts = {
            'up': 0, 'down': 0, 'left': 0, 'right': 0,
            'up+right': 0, 'up+left': 0, 'down+right': 0, 'down+left': 0,
            'space': 0, 'noop': 0
        }
        self.recent_rewards.clear()
        self.recent_actions.clear()

        # 타이머 시작
        if not self.game_timer:
            self.game_timer = QTimer()
            self.game_timer.timeout.connect(self.game_step)

        fps = self.speed_slider.value()
        self.game_timer.start(1000 // fps)

        self.start_btn.setEnabled(False)
        self.pause_btn.setEnabled(True)
        self.stop_btn.setEnabled(True)

        self.log("AI 실행 시작!")
        self.statusBar().showMessage('실행 중...')

    def pause_ai(self):
        """AI 일시정지"""
        if self.game_timer:
            self.game_timer.stop()
        self.log("일시정지됨")
        self.statusBar().showMessage('일시정지됨')

    def stop_ai(self):
        """AI 중지"""
        if self.game_timer:
            self.game_timer.stop()

        self.game_running = False
        self.start_btn.setEnabled(True)
        self.pause_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)

        # 에피소드 통계 업데이트
        if self.current_step > 0:
            self.episode_rewards.append(self.total_reward)
            self.episode_steps.append(self.current_step)
            self.episode_count += 1
            
            # 통계 업데이트
            if len(self.episode_rewards) > 0:
                avg_reward = np.mean(list(self.episode_rewards))
                best_reward = max(self.episode_rewards)
                self.episode_label.setText(f"Episode: {self.episode_count}")
                self.episode_avg_reward_label.setText(f"Avg Reward: {avg_reward:.3f}")
                self.best_reward_label.setText(f"Best: {best_reward:.3f}")
        
        self.log(f"중지됨 (총 {self.current_step} 스텝, 보상: {self.total_reward:.3f})")
        self.statusBar().showMessage('중지됨')

    def game_step(self):
        """게임 한 스텝 실행"""
        if not self.game_running or not self.screen_region:
            return

        try:
            # 화면 캡처
            screenshot = self.sct.grab(self.screen_region)
            img = np.array(screenshot)
            # BGRA -> RGB 변환 (mss는 BGRA를 반환하므로 RGB로 변환 필요)
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
            
            # 현재 이미지 저장 (클릭 좌표 변환용)
            self.current_image = img.copy()

            # 색상 감지
            colors = self.detect_colors(img)

            # 액션 모드에 따라 액션 선택
            action_mode = self.action_mode_combo.currentText().lower()
            if action_mode == 'random':
                # 기본 방향 + 대각선 조합 액션 포함
                action = np.random.choice([
                    'up', 'down', 'left', 'right',
                    'up+right', 'up+left', 'down+right', 'down+left',
                    'noop'
                ])
            else:
                # Manual 모드에서는 noop (수동 조작)
                action = 'noop'
            
            # 액션 통계 업데이트
            if action in self.action_counts:
                self.action_counts[action] += 1
            self.recent_actions.append(action)

            # 액션 실행
            if action != 'noop':
                # 주기적으로 포커스 확인 (너무 자주 호출하지 않도록)
                current_time = time.time()
                if current_time - self.last_focus_time > self.focus_interval:
                    self.focus_game(silent=True)  # 로그 없이 조용히 포커스
                    self.last_focus_time = current_time
                    time.sleep(0.1)  # 포커스 대기 시간 증가
                else:
                    time.sleep(0.02)  # 짧은 대기
                
                # 키 입력 전송 (표준: 눌렀다 떼기)
                try:
                    # ✅ 표준 방식: keyDown → 짧게(20~60ms) → keyUp
                    # 조합 액션 처리 (예: 'up+right')
                    if '+' in action:
                        keys = action.split('+')
                        # 두 키를 동시에 누름
                        for k in keys:
                            pyautogui.keyDown(k.strip())
                        time.sleep(0.04)  # 40ms (20~60ms 범위)
                        # 역순으로 키를 떼기 (중요: 입력 순서와 반대로)
                        for k in reversed(keys):
                            pyautogui.keyUp(k.strip())
                    else:
                        # 단일 키 입력
                        pyautogui.keyDown(action)
                        time.sleep(0.04)  # 40ms (20~60ms 범위)
                        pyautogui.keyUp(action)
                except Exception as e:
                    # 키 입력 실패 시 포커스를 다시 맞추고 재시도
                    self.focus_game(silent=True)
                    time.sleep(0.1)
                    try:
                        if '+' in action:
                            keys = action.split('+')
                            for k in keys:
                                pyautogui.keyDown(k.strip())
                            time.sleep(0.04)
                            for k in reversed(keys):
                                pyautogui.keyUp(k.strip())
                        else:
                            pyautogui.keyDown(action)
                            time.sleep(0.04)
                            pyautogui.keyUp(action)
                    except Exception as e2:
                        self.log(f"키 입력 오류 ({action}): {e2}")

            # 보상 계산
            reward = self.calculate_reward(colors)
            
            # 스텝 업데이트
            self.current_step += 1
            self.total_reward += reward
            
            # 학습 통계 업데이트
            self.recent_rewards.append(reward)
            self.update_learning_stats(reward)

            # UI 업데이트
            self.step_label.setText(f"Step: {self.current_step}")
            self.reward_label.setText(f"Reward: {reward:.3f}")
            self.total_reward_label.setText(f"Total: {self.total_reward:.3f}")
            
            # 실시간 학습 정보 업데이트
            if hasattr(self, 'current_reward_label'):
                self.current_reward_label.setText(f"현재 보상: {reward:.3f}")
            if hasattr(self, 'avg_reward_label') and len(self.recent_rewards) > 0:
                avg_reward = np.mean(list(self.recent_rewards))
                self.avg_reward_label.setText(f"평균 보상 (최근 {len(self.recent_rewards)}): {avg_reward:.3f}")
            if hasattr(self, 'coins_label'):
                self.coins_label.setText(f"수집한 코인: {self.coins_collected}")
            if hasattr(self, 'deaths_label'):
                self.deaths_label.setText(f"Deaths: {self.deaths}")
            
            # 액션 분포 업데이트
            self.update_action_distribution()

            # 그래프 업데이트
            self.reward_canvas.update_plot(self.current_step, reward)

            # 화면 업데이트 (비동기로 처리하여 UI 블로킹 방지)
            vis_img = self.visualize_colors(img, colors)
            # QTimer를 사용하여 UI 업데이트를 메인 스레드에서 처리
            QTimer.singleShot(0, lambda: self.update_image_label(self.screen_label, vis_img))

        except Exception as e:
            self.log(f"게임 스텝 오류: {e}")

    def detect_colors(self, rgb_image):
        """색상 감지"""
        hsv = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)

        # 색상 마스크
        lower_red1 = np.array([0, 100, 100])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([160, 100, 100])
        upper_red2 = np.array([180, 255, 255])
        mask_red = cv2.inRange(hsv, lower_red1, upper_red1) | cv2.inRange(hsv, lower_red2, upper_red2)

        lower_blue = np.array([100, 100, 50])
        upper_blue = np.array([130, 255, 255])
        mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)

        lower_yellow = np.array([20, 100, 100])
        upper_yellow = np.array([30, 255, 255])
        mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)

        # 연두색 (안전지대) - 더 밝고 채도 높은 초록색
        lower_green = np.array([50, 100, 100])  # 연두색 범위 조정
        upper_green = np.array([80, 255, 255])
        mask_green = cv2.inRange(hsv, lower_green, upper_green)
        
        # 흰색 (시작 지점/안전 영역)
        # HSV에서 흰색: S(채도)가 낮고 V(명도)가 높음
        lower_white = np.array([0, 0, 200])  # 채도 낮음, 명도 높음
        upper_white = np.array([180, 30, 255])
        mask_white = cv2.inRange(hsv, lower_white, upper_white)
        
        # 검정색 선 (장애물) - RGB 공간에서 감지
        gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
        # 검정색 선: 매우 어두운 픽셀 (값이 낮고, 주변과 대비가 큰 영역)
        _, mask_black = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY_INV)  # 30 이하는 검정으로 간주
        # 선 형태를 강조하기 위해 모폴로지 연산
        kernel = np.ones((3, 3), np.uint8)
        mask_black = cv2.morphologyEx(mask_black, cv2.MORPH_CLOSE, kernel)

        def get_center(mask):
            moments = cv2.moments(mask)
            if moments['m00'] > 0:
                cx = int(moments['m10'] / moments['m00'])
                cy = int(moments['m01'] / moments['m00'])
                return (cx, cy)
            return None

        return {
            'red': {'pixels': np.sum(mask_red > 0), 'center': get_center(mask_red), 'mask': mask_red},
            'blue': {'pixels': np.sum(mask_blue > 0), 'center': get_center(mask_blue), 'mask': mask_blue},
            'yellow': {'pixels': np.sum(mask_yellow > 0), 'center': get_center(mask_yellow), 'mask': mask_yellow},
            'green': {'pixels': np.sum(mask_green > 0), 'center': get_center(mask_green), 'mask': mask_green},
            'white': {'pixels': np.sum(mask_white > 0), 'center': get_center(mask_white), 'mask': mask_white},
            'black': {'pixels': np.sum(mask_black > 0), 'center': None, 'mask': mask_black},  # 검정색 선은 중심이 없음
        }

    def visualize_colors(self, rgb_image, colors):
        """색상 시각화"""
        vis = rgb_image.copy()

        color_map = {
            'red': (255, 0, 0),
            'blue': (0, 0, 255),
            'yellow': (255, 255, 0),
            'green': (0, 255, 0),
            'black': (0, 0, 0),
        }

        # 검정색 선 (장애물) 먼저 그리기
        if 'black' in colors and colors['black']['pixels'] > 0:
            mask_black = colors['black'].get('mask')
            if mask_black is not None:
                # 검정색 선을 반투명하게 오버레이
                overlay = vis.copy()
                overlay[mask_black > 0] = [0, 0, 0]  # 검정색
                alpha = 0.3
                cv2.addWeighted(overlay, alpha, vis, 1 - alpha, 0, vis)

        # 초록색 영역 (안전지대) 그리기
        if 'green' in colors and colors['green']['pixels'] > 0:
            mask_green = colors['green'].get('mask')
            if mask_green is not None:
                # 안전지대를 반투명하게 표시
                overlay = vis.copy()
                overlay[mask_green > 0] = [0, 255, 0]  # 초록색
                alpha = 0.15
                cv2.addWeighted(overlay, alpha, vis, 1 - alpha, 0, vis)

        # 파란색 영역 (적) 전체 표시 - 먼저 그리기
        if 'blue' in colors and colors['blue']['pixels'] > 0:
            mask_blue = colors['blue'].get('mask')
            if mask_blue is not None:
                # 마스크 크기가 이미지와 다를 수 있으므로 리사이즈
                h, w = vis.shape[:2]
                if mask_blue.shape[:2] != (h, w):
                    mask_blue = cv2.resize(mask_blue, (w, h), interpolation=cv2.INTER_NEAREST)
                
                # 파란색 영역을 반투명하게 오버레이
                overlay = vis.copy()
                overlay[mask_blue > 0] = [0, 0, 255]  # 파란색
                alpha = 0.3
                cv2.addWeighted(overlay, alpha, vis, 1 - alpha, 0, vis)
                
                # 파란색 영역의 윤곽선 그리기 (명확하게 표시)
                contours, _ = cv2.findContours(mask_blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for contour in contours:
                    if cv2.contourArea(contour) > 10:  # 작은 노이즈 제거
                        cv2.drawContours(vis, [contour], -1, (0, 0, 255), 2)  # 파란 윤곽선

        # 객체 그리기 (플레이어)
        for color_name, color_info in colors.items():
            if color_name in ['black', 'green', 'blue']:  # 이미 처리함
                continue
                
            if color_info['center'] is not None:
                center = color_info['center']
                pixels = color_info['pixels']
                rgb_color = color_map.get(color_name, (255, 255, 255))
                
                # 빨강은 네모(플레이어)
                if color_name == 'red':
                    # 빨강: 네모 (플레이어) - 빨간 네모로 표시
                    size = 10
                    pt1 = (max(0, center[0] - size), max(0, center[1] - size))
                    pt2 = (min(vis.shape[1] - 1, center[0] + size), min(vis.shape[0] - 1, center[1] + size))
                    cv2.rectangle(vis, pt1, pt2, (255, 0, 0), 2)  # 빨간 네모
                    text = f"Player: {pixels}px"
                    cv2.putText(vis, text, (center[0] + 15, center[1]),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
                else:
                    # 기타 색상은 원으로 표시
                    cv2.circle(vis, center, 10, rgb_color, 2)
                    text = f"{color_name}: {pixels}px"
                    cv2.putText(vis, text, (center[0] + 15, center[1]),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, rgb_color, 1)

        # 학습 정보 오버레이 (우측 상단)
        info_y = 20
        cv2.putText(vis, f"Step: {self.current_step}", (vis.shape[1] - 150, info_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        info_y += 25
        if len(self.recent_rewards) > 0:
            avg_reward = np.mean(list(self.recent_rewards))
            cv2.putText(vis, f"Avg Reward: {avg_reward:.3f}", (vis.shape[1] - 150, info_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            info_y += 25
        cv2.putText(vis, f"Coins: {self.coins_collected}", (vis.shape[1] - 150, info_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

        return vis


    def calculate_reward(self, colors):
        """보상 계산"""
        # 기본 시간 페널티: 스텝 수에 비례하여 증가
        base_time_penalty = 0.001
        time_penalty = base_time_penalty * (1 + self.current_step * 0.001)
        reward = -time_penalty
        
        player_center = colors['red']['center']
        player_pixels = colors['red']['pixels']
        blue_center = colors['blue']['center']
        blue_pixels = colors['blue']['pixels']
        
        # 초기 플레이어 위치 저장 (첫 프레임)
        if self.initial_player_pos is None and player_center is not None:
            self.initial_player_pos = player_center
            self.prev_player_pos = player_center
        
        # 초기 코인 수 저장 (첫 프레임)
        yellow_pixels = colors['yellow']['pixels']
        if self.initial_yellow_pixels == 0 and yellow_pixels > 0:
            self.initial_yellow_pixels = yellow_pixels
            self.last_yellow_pixels = yellow_pixels
        
        # 게임 클리어 여부 확인 (초록 영역에 플레이어가 있는지)
        green_pixels = colors['green']['pixels']
        green_mask = colors['green'].get('mask')
        game_cleared = False
        if yellow_pixels < 50:  # 거의 모든 코인 수집
            if green_pixels > 1000 and player_center is not None and green_mask is not None:
                h, w = green_mask.shape[:2]
                if 0 <= player_center[0] < w and 0 <= player_center[1] < h:
                    if green_mask[player_center[1], player_center[0]] > 0:
                        # 목표 도달 (게임 클리어)
                        game_cleared = True
                        reward += 10.0
                        self.log(f"🎉 게임 클리어! +10.0 점")
        
        # 1. 충돌 및 리셋 감지 (게임 클리어 시 스킵)
        collision_detected = False
        reset_detected_this_step = False
        
        if not game_cleared:
            # 정확한 리셋 감지 (여러 조건 조합)
            reset_detected_this_step = self._detect_reset_gui(colors, player_center, player_pixels, yellow_pixels)
            
            if reset_detected_this_step and not self.reset_detected:
                # 리셋 감지 (중복 방지)
                self.reset_detected = True
                self.consecutive_reset_frames += 1
                collision_detected = True
                reward -= 5.0
                self.deaths += 1
                self.log(f"💀 게임 리셋 감지! 사망 -5.0 점 (총 {self.deaths}회)")
                # 리셋 감지 후 상태 초기화
                self._handle_reset_gui(colors, player_center)
            elif not reset_detected_this_step:
                # 리셋이 아닌 경우 플래그 초기화
                self.reset_detected = False
                self.consecutive_reset_frames = 0
            
            # 충돌 감지 (리셋 감지와 중복되지 않도록)
            if not reset_detected_this_step:
                # 방법 1: 플레이어가 사라지거나 크기가 크게 줄어듦 (게임 리셋)
                if player_pixels < 50 and self.current_step > 5:
                    collision_detected = True
                    reward -= 5.0  # 큰 손실
                    self.deaths += 1
                    self.log(f"💀 충돌 감지! 사망 -5.0 점 (총 {self.deaths}회)")
                
                # 방법 2: 플레이어와 적의 중심 거리가 매우 가까움 (직접 충돌)
                elif (player_center is not None and blue_center is not None and blue_pixels > 100):
                    distance = np.sqrt((player_center[0] - blue_center[0])**2 + 
                                     (player_center[1] - blue_center[1])**2)
                    # 플레이어와 적이 매우 가까우면 충돌로 간주 (거리 임계값)
                    collision_threshold = 30  # 픽셀 단위
                    if distance < collision_threshold:
                        collision_detected = True
                        reward -= 2.0  # 충돌 손실
                        self.log(f"⚠️ 적과 충돌! -2.0 점 (거리: {distance:.1f}px)")
        
        # 2. 적 회피 보상: 적과 거리를 유지하고 있으면 작은 보상
        if not collision_detected and player_center is not None and blue_center is not None:
            distance = np.sqrt((player_center[0] - blue_center[0])**2 + 
                             (player_center[1] - blue_center[1])**2)
            safe_distance = 50  # 안전 거리 (픽셀)
            
            if distance > safe_distance:
                # 적과 충분히 떨어져 있으면 작은 보상
                reward += 0.005  # 회피 보상
            elif distance > 30:
                # 적과 적당히 떨어져 있으면 매우 작은 보상
                reward += 0.001
        
        # 3. 노란색 코인 수집 확인 (즉시 보상)
        yellow_pixels = colors['yellow']['pixels']
        if yellow_pixels < self.last_yellow_pixels:
            # 코인을 먹었음 (픽셀 수가 줄어듦)
            coins_collected = max(1, (self.last_yellow_pixels - yellow_pixels) // 100)  # 최소 1개
            reward += coins_collected * 1.0  # 코인당 +1.0 점
            self.coins_collected += coins_collected
            self.log(f"💰 코인 수집! +{coins_collected * 1.0:.2f} 점 (총 {self.coins_collected}개)")
        self.last_yellow_pixels = yellow_pixels
        
        # 3-1. 진행도 보상: 코인 수집 진행도에 따른 보상
        if self.initial_yellow_pixels > 0:
            # 진행도 계산: (초기 코인 - 현재 코인) / 초기 코인
            progress = (self.initial_yellow_pixels - yellow_pixels) / self.initial_yellow_pixels
            progress = max(0.0, min(1.0, progress))  # 0~1 사이로 클리핑
            
            # 이전 진행도와 비교하여 증가분만 보상 (중복 보상 방지)
            progress_increase = progress - self.prev_progress
            if progress_increase > 0.01:  # 1% 이상 진행도 증가 시
                # 진행도 증가분에 비례한 보상 (최대 0.1 per step)
                incremental_reward = min(progress_increase * 10.0, 0.1)
                reward += incremental_reward
                if progress_increase > 0.05:  # 5% 이상 증가 시 로그
                    self.log(f"📈 진행도 보상! +{incremental_reward:.3f} 점 (진행도: {progress*100:.1f}%)")
                self.prev_progress = progress
        
        # 4. 목적지 접근 보상: 목표(초록 영역)와 가까워질수록 보상 (게임 클리어 전에만)
        if not game_cleared and not collision_detected:
            green_center = colors['green'].get('center')
            if (player_center is not None and green_center is not None and 
                colors['green']['pixels'] > 100):
                # 플레이어와 초록 영역 중심점 사이의 거리 계산
                distance_to_goal = np.sqrt((player_center[0] - green_center[0])**2 + 
                                          (player_center[1] - green_center[1])**2)
                
                # 거리가 가까울수록 더 큰 보상 (역비례)
                # 예: 100px -> 50px: 큰 보상, 200px -> 150px: 작은 보상
                if not hasattr(self, 'prev_distance_to_goal') or self.prev_distance_to_goal is None:
                    self.prev_distance_to_goal = distance_to_goal
                else:
                    distance_change = self.prev_distance_to_goal - distance_to_goal
                    
                    if distance_change > 0:
                        # 목표에 가까워졌으면 보상
                        base_reward = distance_change * 0.01
                        # 거리가 가까울수록 보너스 (최대 거리 300px 가정)
                        distance_bonus = max(0, (300 - distance_to_goal) / 300) * 0.05
                        goal_reward = min(base_reward + distance_bonus, 0.15)  # 최대 0.15 보상
                        reward += goal_reward
                        if distance_change > 5:
                            self.log(f"🎯 목표 접근! +{goal_reward:.3f} 점 (거리: {distance_to_goal:.1f}px)")
                    
                    self.prev_distance_to_goal = distance_to_goal
        
        # 5. 흰색 영역(시작 지점) 보상: 첫 출발할 때 흰색 부분으로 가면 보상
        if not collision_detected and not game_cleared and player_center is not None:
            white_mask = colors.get('white', {}).get('mask')
            white_pixels = colors.get('white', {}).get('pixels', 0)
            if white_mask is not None and white_pixels > 100:
                h, w = white_mask.shape[:2]
                if 0 <= player_center[0] < w and 0 <= player_center[1] < h:
                    if white_mask[player_center[1], player_center[0]] > 0:
                        # 플레이어가 흰색 영역에 있으면 보상
                        # 초기 위치에서 멀어졌을 때만 보상 (시작 지점을 벗어났을 때)
                        if self.initial_player_pos is not None:
                            dist_from_start = np.sqrt((player_center[0] - self.initial_player_pos[0])**2 + 
                                                    (player_center[1] - self.initial_player_pos[1])**2)
                            if dist_from_start > 30:  # 시작 지점에서 30px 이상 떨어졌을 때
                                reward += 0.01  # 흰색 영역에 있으면 작은 보상
                        else:
                            reward += 0.01  # 초기 위치가 없으면 기본 보상
        
        # 6. 초록색 안전지대에 있으면 보너스 (게임 클리어 전에만)
        if not game_cleared and colors['green']['pixels'] > 0:
            # 플레이어가 안전지대에 있는지 확인
            if player_center is not None:
                mask_green = colors['green'].get('mask')
                if mask_green is not None:
                    h, w = mask_green.shape[:2]
                    if 0 <= player_center[0] < w and 0 <= player_center[1] < h:
                        if mask_green[player_center[1], player_center[0]] > 0:
                            reward += 0.01  # 안전지대에 있으면 작은 보너스
        
        # 플레이어 위치 업데이트
        if player_center is not None:
            self.prev_player_pos = player_center
        
        return reward
    
    def _detect_reset_gui(self, colors, player_center, player_pixels, yellow_pixels):
        """
        정확한 리셋 감지 (여러 조건 조합) - GUI용
        """
        if self.current_step < 10:  # 초기 프레임 제외
            return False
        
        reset_signals = 0  # 리셋 신호 카운트
        
        # 조건 1: 플레이어가 초기 위치로 갑자기 돌아감
        if (player_center is not None and self.initial_player_pos is not None and 
            self.prev_player_pos is not None):
            dist_to_initial = np.sqrt((player_center[0] - self.initial_player_pos[0])**2 + 
                                    (player_center[1] - self.initial_player_pos[1])**2)
            prev_dist_to_initial = np.sqrt((self.prev_player_pos[0] - self.initial_player_pos[0])**2 + 
                                         (self.prev_player_pos[1] - self.initial_player_pos[1])**2)
            
            # 이전에는 멀었는데 갑자기 초기 위치로 돌아감 (20px 이내)
            if prev_dist_to_initial > 50 and dist_to_initial < 20:
                reset_signals += 1
        
        # 조건 2: 코인 수가 초기값으로 크게 증가 (리셋으로 인한 코인 복구)
        if self.initial_yellow_pixels > 0:
            # 코인이 크게 증가한 경우 (이전보다 200픽셀 이상 증가)
            coin_increase = yellow_pixels - self.last_yellow_pixels
            # 초기값에 가까워진 경우 (현재 코인이 초기값의 90% 이상)
            if (coin_increase > 200 and 
                yellow_pixels >= self.initial_yellow_pixels * 0.9):
                reset_signals += 1
        
        # 조건 3: 플레이어가 사라졌다가 다시 나타남 (연속 프레임 체크)
        if player_pixels < 50:
            self.consecutive_reset_frames += 1
            # 연속으로 2프레임 이상 사라졌다가 다시 나타남
            if self.consecutive_reset_frames >= 2:
                reset_signals += 1
        else:
            self.consecutive_reset_frames = 0
        
        # 여러 조건을 만족하면 리셋으로 간주 (2개 이상 신호)
        return reset_signals >= 2
    
    def _handle_reset_gui(self, colors, player_center):
        """
        리셋 감지 후 상태 초기화 - GUI용
        """
        # 초기 위치 재설정 (현재 위치가 초기 위치가 됨)
        if player_center is not None:
            self.initial_player_pos = player_center
            self.prev_player_pos = player_center
        
        # 코인 수 재설정
        yellow_pixels = colors['yellow']['pixels']
        if yellow_pixels > 0:
            self.initial_yellow_pixels = yellow_pixels
            self.last_yellow_pixels = yellow_pixels
        
        # 진행도 초기화
        self.prev_progress = 0.0
        
        self.log(f"🔄 게임 상태 리셋 (코인: {yellow_pixels} 픽셀, 위치: {player_center})")
    
    def update_learning_stats(self, reward):
        """학습 통계 업데이트"""
        # 에피소드 통계는 별도로 관리됨
        pass
    
    def update_action_distribution(self):
        """액션 분포 업데이트"""
        if not hasattr(self, 'action_dist_labels'):
            return
        
        # 최근 50개 액션만 사용
        if len(self.recent_actions) == 0:
            return
        
        recent_actions_list = list(self.recent_actions)
        total = len(recent_actions_list)
        
        # 각 액션의 빈도 계산
        action_freq = {}
        for action in ['up', 'down', 'left', 'right', 'noop']:
            count = recent_actions_list.count(action)
            percentage = (count / total * 100) if total > 0 else 0.0
            action_freq[action] = (count, percentage)
        
        # 라벨 업데이트
        for action, label in self.action_dist_labels.items():
            count, percentage = action_freq.get(action, (0, 0.0))
            label.setText(f"{action:6s}: {count:3d} ({percentage:5.1f}%)")

    def update_image_label(self, label, image):
        """이미지 라벨 업데이트"""
        height, width, channel = image.shape
        bytes_per_line = 3 * width
        q_image = QImage(image.data, width, height, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(q_image)
        scaled_pixmap = pixmap.scaled(label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        label.setPixmap(scaled_pixmap)

    def log(self, message):
        """로그 추가"""
        timestamp = time.strftime("%H:%M:%S")
        self.log_text.append(f"[{timestamp}] {message}")

    def closeEvent(self, event):
        """윈도우 종료"""
        if self.preview_timer:
            self.preview_timer.stop()
        if self.game_timer:
            self.game_timer.stop()
        event.accept()


def main():
    """메인 함수"""
    app = QApplication(sys.argv)

    # 다크 스타일
    app.setStyle('Fusion')

    gui = GameGUI()
    gui.show()

    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
