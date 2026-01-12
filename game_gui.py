"""
World's Hardest Game - RL Training GUI
독립적인 GUI 프로그램으로 게임 실행, 제어, 시각화를 통합
"""
import sys
import os
import time
import numpy as np
import cv2
from collections import deque
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QSlider, QTextEdit, QGroupBox, QGridLayout,
    QComboBox, QSpinBox, QTabWidget, QProgressBar
)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QThread
from PyQt5.QtGui import QImage, QPixmap, QFont
import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from environment import SWFGameEnv


class GameThread(QThread):
    """게임 실행 스레드"""
    update_signal = pyqtSignal(dict)
    finished_signal = pyqtSignal()

    def __init__(self, env, action_mode='random', max_steps=1000):
        super().__init__()
        self.env = env
        self.action_mode = action_mode
        self.max_steps = max_steps
        self.running = False
        self.paused = False
        self.step_delay = 0.1  # 초 단위

    def run(self):
        """게임 루프 실행"""
        self.running = True
        observation = self.env.reset()

        step = 0
        total_reward = 0
        done = False

        while self.running and step < self.max_steps and not done:
            # 일시정지 체크
            while self.paused and self.running:
                time.sleep(0.1)

            if not self.running:
                break

            # 액션 선택
            if self.action_mode == 'random':
                action = np.random.randint(0, self.env.n_actions)
            else:
                action = 4  # noop

            # 화면 캡처 (시각화용)
            _, rgb_image = self.env.capture_screen(return_rgb=True)
            colors = self.env.detect_colors(rgb_image)

            # 액션 실행
            observation, reward, done, info = self.env.step(action)
            total_reward += reward
            step += 1

            # UI 업데이트 시그널
            data = {
                'step': step,
                'action': self.env.action_space[action],
                'reward': reward,
                'total_reward': total_reward,
                'done': done,
                'rgb_image': rgb_image,
                'observation': observation,
                'colors': colors,
                'info': info
            }
            self.update_signal.emit(data)

            # 딜레이
            time.sleep(self.step_delay)

        self.running = False
        self.finished_signal.emit()

    def stop(self):
        """스레드 중지"""
        self.running = False

    def pause(self):
        """일시정지"""
        self.paused = True

    def resume(self):
        """재개"""
        self.paused = False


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
        self.env = None
        self.game_thread = None
        self.total_episodes = 0
        self.cumulative_rewards = []

        # 통계
        self.episode_rewards = deque(maxlen=100)
        self.episode_steps = deque(maxlen=100)

        self.init_ui()

    def init_ui(self):
        """UI 초기화"""
        self.setWindowTitle('World\'s Hardest Game - RL Training GUI')
        self.setGeometry(100, 100, 1600, 900)

        # 중앙 위젯
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # 메인 레이아웃
        main_layout = QHBoxLayout()
        central_widget.setLayout(main_layout)

        # ===== 왼쪽: 게임 화면 =====
        left_panel = self.create_game_panel()
        main_layout.addWidget(left_panel, stretch=2)

        # ===== 오른쪽: 제어 및 시각화 =====
        right_panel = self.create_control_panel()
        main_layout.addWidget(right_panel, stretch=1)

        self.statusBar().showMessage('Ready')

    def create_game_panel(self):
        """게임 화면 패널"""
        panel = QGroupBox("Game Screen")
        layout = QVBoxLayout()

        # 게임 화면
        self.game_label = QLabel()
        self.game_label.setAlignment(Qt.AlignCenter)
        self.game_label.setMinimumSize(600, 400)
        self.game_label.setStyleSheet("QLabel { background-color: #1e1e1e; border: 2px solid #444; }")
        layout.addWidget(self.game_label)

        # 색상 감지 시각화
        self.detection_label = QLabel()
        self.detection_label.setAlignment(Qt.AlignCenter)
        self.detection_label.setMinimumSize(600, 400)
        self.detection_label.setStyleSheet("QLabel { background-color: #1e1e1e; border: 2px solid #444; }")
        layout.addWidget(self.detection_label)

        panel.setLayout(layout)
        return panel

    def create_control_panel(self):
        """제어 및 통계 패널"""
        panel = QWidget()
        layout = QVBoxLayout()

        # 탭 위젯
        tabs = QTabWidget()

        # Tab 1: 제어
        control_tab = self.create_control_tab()
        tabs.addTab(control_tab, "Control")

        # Tab 2: 통계
        stats_tab = self.create_stats_tab()
        tabs.addTab(stats_tab, "Statistics")

        # Tab 3: 그래프
        graph_tab = self.create_graph_tab()
        tabs.addTab(graph_tab, "Graphs")

        layout.addWidget(tabs)

        # 로그
        log_group = QGroupBox("Log")
        log_layout = QVBoxLayout()
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(200)
        self.log_text.setStyleSheet("QTextEdit { background-color: #1e1e1e; color: #00ff00; font-family: monospace; }")
        log_layout.addWidget(self.log_text)
        log_group.setLayout(log_layout)
        layout.addWidget(log_group)

        panel.setLayout(layout)
        return panel

    def create_control_tab(self):
        """제어 탭"""
        widget = QWidget()
        layout = QVBoxLayout()

        # 게임 시작/중지
        game_group = QGroupBox("Game Control")
        game_layout = QGridLayout()

        self.start_btn = QPushButton("Start Game")
        self.start_btn.clicked.connect(self.start_game)
        game_layout.addWidget(self.start_btn, 0, 0)

        self.pause_btn = QPushButton("Pause")
        self.pause_btn.clicked.connect(self.pause_game)
        self.pause_btn.setEnabled(False)
        game_layout.addWidget(self.pause_btn, 0, 1)

        self.stop_btn = QPushButton("Stop")
        self.stop_btn.clicked.connect(self.stop_game)
        self.stop_btn.setEnabled(False)
        game_layout.addWidget(self.stop_btn, 1, 0)

        self.reset_btn = QPushButton("Reset")
        self.reset_btn.clicked.connect(self.reset_game)
        game_layout.addWidget(self.reset_btn, 1, 1)

        game_group.setLayout(game_layout)
        layout.addWidget(game_group)

        # 설정
        settings_group = QGroupBox("Settings")
        settings_layout = QGridLayout()

        # 액션 모드
        settings_layout.addWidget(QLabel("Action Mode:"), 0, 0)
        self.action_mode_combo = QComboBox()
        self.action_mode_combo.addItems(["Random", "Manual"])
        settings_layout.addWidget(self.action_mode_combo, 0, 1)

        # 속도
        settings_layout.addWidget(QLabel("Speed:"), 1, 0)
        self.speed_slider = QSlider(Qt.Horizontal)
        self.speed_slider.setMinimum(1)
        self.speed_slider.setMaximum(100)
        self.speed_slider.setValue(10)
        self.speed_slider.valueChanged.connect(self.on_speed_changed)
        settings_layout.addWidget(self.speed_slider, 1, 1)
        self.speed_label = QLabel("10x")
        settings_layout.addWidget(self.speed_label, 1, 2)

        # 최대 스텝
        settings_layout.addWidget(QLabel("Max Steps:"), 2, 0)
        self.max_steps_spin = QSpinBox()
        self.max_steps_spin.setMinimum(100)
        self.max_steps_spin.setMaximum(10000)
        self.max_steps_spin.setValue(1000)
        self.max_steps_spin.setSingleStep(100)
        settings_layout.addWidget(self.max_steps_spin, 2, 1)

        settings_group.setLayout(settings_layout)
        layout.addWidget(settings_group)

        layout.addStretch()
        widget.setLayout(layout)
        return widget

    def create_stats_tab(self):
        """통계 탭"""
        widget = QWidget()
        layout = QVBoxLayout()

        # 현재 에피소드 통계
        current_group = QGroupBox("Current Episode")
        current_layout = QGridLayout()

        self.step_label = QLabel("Step: 0")
        current_layout.addWidget(self.step_label, 0, 0)

        self.action_label = QLabel("Action: -")
        current_layout.addWidget(self.action_label, 0, 1)

        self.reward_label = QLabel("Reward: 0.000")
        current_layout.addWidget(self.reward_label, 1, 0)

        self.total_reward_label = QLabel("Total Reward: 0.000")
        current_layout.addWidget(self.total_reward_label, 1, 1)

        self.deaths_label = QLabel("Deaths: 0")
        current_layout.addWidget(self.deaths_label, 2, 0)

        self.yellow_label = QLabel("Yellow: 0px")
        current_layout.addWidget(self.yellow_label, 2, 1)

        self.red_label = QLabel("Red: 0px")
        current_layout.addWidget(self.red_label, 3, 0)

        self.blue_label = QLabel("Blue: 0px")
        current_layout.addWidget(self.blue_label, 3, 1)

        current_group.setLayout(current_layout)
        layout.addWidget(current_group)

        # 전체 통계
        overall_group = QGroupBox("Overall Statistics")
        overall_layout = QGridLayout()

        self.episode_count_label = QLabel("Episodes: 0")
        overall_layout.addWidget(self.episode_count_label, 0, 0)

        self.avg_reward_label = QLabel("Avg Reward: 0.000")
        overall_layout.addWidget(self.avg_reward_label, 0, 1)

        self.avg_steps_label = QLabel("Avg Steps: 0")
        overall_layout.addWidget(self.avg_steps_label, 1, 0)

        self.best_reward_label = QLabel("Best Reward: 0.000")
        overall_layout.addWidget(self.best_reward_label, 1, 1)

        overall_group.setLayout(overall_layout)
        layout.addWidget(overall_group)

        # 프로그레스 바
        progress_group = QGroupBox("Progress")
        progress_layout = QVBoxLayout()

        self.episode_progress = QProgressBar()
        self.episode_progress.setMaximum(100)
        self.episode_progress.setValue(0)
        progress_layout.addWidget(QLabel("Episode Progress:"))
        progress_layout.addWidget(self.episode_progress)

        progress_group.setLayout(progress_layout)
        layout.addWidget(progress_group)

        layout.addStretch()
        widget.setLayout(layout)
        return widget

    def create_graph_tab(self):
        """그래프 탭"""
        widget = QWidget()
        layout = QVBoxLayout()

        # 보상 그래프
        self.reward_canvas = RewardPlotCanvas(widget, width=5, height=3)
        layout.addWidget(self.reward_canvas)

        widget.setLayout(layout)
        return widget

    def start_game(self):
        """게임 시작"""
        if self.env is None:
            # 환경 초기화
            self.log("Initializing environment...")
            swf_file = '/Users/kimtaeyoun/Personal/game_rl/game.swf'

            if not os.path.exists(swf_file):
                self.log(f"ERROR: Game file not found: {swf_file}")
                return

            self.env = SWFGameEnv(
                swf_file_path=swf_file,
                action_space=['left', 'right', 'up', 'down', 'noop'],
                frame_skip=2,
                grayscale=True,
                resize_shape=(84, 84)
            )

            self.log("Launching game...")
            self.env.launch_game()
            time.sleep(3)
            self.log("Game launched!")

        # 게임 스레드 시작
        action_mode = self.action_mode_combo.currentText().lower()
        max_steps = self.max_steps_spin.value()

        self.game_thread = GameThread(self.env, action_mode=action_mode, max_steps=max_steps)
        self.game_thread.update_signal.connect(self.on_game_update)
        self.game_thread.finished_signal.connect(self.on_game_finished)

        # 속도 설정
        speed = self.speed_slider.value()
        self.game_thread.step_delay = 1.0 / speed

        self.game_thread.start()

        # UI 업데이트
        self.start_btn.setEnabled(False)
        self.pause_btn.setEnabled(True)
        self.stop_btn.setEnabled(True)
        self.log("Game started!")
        self.statusBar().showMessage('Running...')

    def pause_game(self):
        """게임 일시정지"""
        if self.game_thread and self.game_thread.running:
            if self.game_thread.paused:
                self.game_thread.resume()
                self.pause_btn.setText("Pause")
                self.log("Resumed")
                self.statusBar().showMessage('Running...')
            else:
                self.game_thread.pause()
                self.pause_btn.setText("Resume")
                self.log("Paused")
                self.statusBar().showMessage('Paused')

    def stop_game(self):
        """게임 중지"""
        if self.game_thread:
            self.game_thread.stop()
            self.game_thread.wait()
            self.log("Game stopped")

        self.start_btn.setEnabled(True)
        self.pause_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)
        self.statusBar().showMessage('Stopped')

    def reset_game(self):
        """게임 리셋"""
        if self.env:
            self.env.reset()
            self.log("Game reset")

    def on_speed_changed(self, value):
        """속도 변경"""
        self.speed_label.setText(f"{value}x")
        if self.game_thread:
            self.game_thread.step_delay = 1.0 / value

    def on_game_update(self, data):
        """게임 상태 업데이트"""
        # 이미지 업데이트
        rgb_image = data['rgb_image']
        colors = data['colors']

        # 원본 게임 화면
        self.update_image(self.game_label, rgb_image)

        # 색상 감지 시각화
        vis_image = self.visualize_colors(rgb_image, colors)
        self.update_image(self.detection_label, vis_image)

        # 통계 업데이트
        self.step_label.setText(f"Step: {data['step']}")
        self.action_label.setText(f"Action: {data['action']}")
        self.reward_label.setText(f"Reward: {data['reward']:.3f}")
        self.total_reward_label.setText(f"Total Reward: {data['total_reward']:.3f}")
        self.deaths_label.setText(f"Deaths: {data['info']['deaths']}")
        self.yellow_label.setText(f"Yellow: {colors['yellow']['pixels']}px")
        self.red_label.setText(f"Red: {colors['red']['pixels']}px")
        self.blue_label.setText(f"Blue: {colors['blue']['pixels']}px")

        # 그래프 업데이트
        self.reward_canvas.update_plot(data['step'], data['reward'])

        # 프로그레스 바
        progress = int((data['step'] / self.max_steps_spin.value()) * 100)
        self.episode_progress.setValue(progress)

        # 로그
        if data['reward'] != -0.001:  # 시간 페널티가 아닌 경우만
            self.log(f"Step {data['step']}: {data['action']} -> Reward: {data['reward']:.3f}")

    def on_game_finished(self):
        """게임 종료"""
        self.total_episodes += 1
        self.log(f"Episode {self.total_episodes} finished!")

        # 통계 업데이트
        if self.game_thread:
            # TODO: 에피소드 통계 수집

            pass

        self.start_btn.setEnabled(True)
        self.pause_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)
        self.statusBar().showMessage('Finished')

    def update_image(self, label, image):
        """이미지 라벨 업데이트"""
        if image.ndim == 2:
            # Grayscale
            height, width = image.shape
            bytes_per_line = width
            q_image = QImage(image.data, width, height, bytes_per_line, QImage.Format_Grayscale8)
        else:
            # RGB
            height, width, channel = image.shape
            bytes_per_line = 3 * width
            q_image = QImage(image.data, width, height, bytes_per_line, QImage.Format_RGB888)

        pixmap = QPixmap.fromImage(q_image)
        scaled_pixmap = pixmap.scaled(label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        label.setPixmap(scaled_pixmap)

    def visualize_colors(self, rgb_image, colors):
        """색상 감지 시각화"""
        vis = rgb_image.copy()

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

    def log(self, message):
        """로그 메시지 추가"""
        timestamp = time.strftime("%H:%M:%S")
        self.log_text.append(f"[{timestamp}] {message}")

    def closeEvent(self, event):
        """윈도우 종료"""
        if self.game_thread:
            self.game_thread.stop()
            self.game_thread.wait()

        if self.env:
            self.env.close()

        event.accept()


def main():
    """메인 함수"""
    app = QApplication(sys.argv)

    # 다크 테마 적용
    app.setStyle('Fusion')
    palette = app.palette()
    # TODO: 다크 테마 색상 설정

    gui = GameGUI()
    gui.show()

    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
