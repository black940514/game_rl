"""
AI 뷰 위젯
게임 상태를 시각화하고 경로 계획을 보여줍니다
"""
import numpy as np
import cv2
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel
from PyQt5.QtCore import Qt, QPoint
from PyQt5.QtGui import QPainter, QPen, QBrush, QColor, QPixmap, QImage
from path_planner import PathPlanner


class AIViewWidget(QWidget):
    """AI 관점 뷰 위젯"""

    def __init__(self):
        super().__init__()
        self.image = None  # 원본 게임 이미지
        self.colors = None  # 색상 감지 결과
        self.path_planner = PathPlanner(grid_size=(50, 50))

        # 시작/도착 위치
        self.start_pos = None
        self.goal_pos = None
        self.path = None  # 계획된 경로

        # 모드
        self.setting_mode = None  # 'start' or 'goal' or None

        self.init_ui()

    def init_ui(self):
        """UI 초기화"""
        layout = QVBoxLayout()

        # 버튼 레이아웃
        button_layout = QHBoxLayout()

        self.set_start_btn = QPushButton("시작 위치 설정")
        self.set_start_btn.clicked.connect(lambda: self.set_mode('start'))
        button_layout.addWidget(self.set_start_btn)

        self.set_goal_btn = QPushButton("도착 위치 설정")
        self.set_goal_btn.clicked.connect(lambda: self.set_mode('goal'))
        button_layout.addWidget(self.set_goal_btn)

        self.plan_btn = QPushButton("경로 계획")
        self.plan_btn.clicked.connect(self.plan_path)
        button_layout.addWidget(self.plan_btn)

        self.clear_btn = QPushButton("초기화")
        self.clear_btn.clicked.connect(self.clear_all)
        button_layout.addWidget(self.clear_btn)

        layout.addLayout(button_layout)

        # 정보 레이블
        self.info_label = QLabel("시작 위치와 도착 위치를 클릭하세요")
        self.info_label.setStyleSheet("QLabel { background-color: #2e2e2e; color: #fff; padding: 5px; }")
        layout.addWidget(self.info_label)

        # 캔버스 레이블 (그리기용)
        self.canvas_label = QLabel()
        self.canvas_label.setMinimumSize(300, 300)  # 최소 크기 줄임
        self.canvas_label.setStyleSheet("QLabel { background-color: #1e1e1e; border: 2px solid #444; }")
        self.canvas_label.setAlignment(Qt.AlignCenter)
        self.canvas_label.mousePressEvent = self.on_canvas_click
        layout.addWidget(self.canvas_label, stretch=1)  # stretch 추가

        # 범례
        legend_layout = QHBoxLayout()
        legend_layout.addWidget(self.create_legend_item("파랑: 플레이어", QColor(0, 0, 255)))
        legend_layout.addWidget(self.create_legend_item("빨강: 적", QColor(255, 0, 0)))
        legend_layout.addWidget(self.create_legend_item("초록: 안전지대", QColor(0, 255, 0)))
        legend_layout.addWidget(self.create_legend_item("검정: 장애물", QColor(0, 0, 0)))
        legend_layout.addWidget(self.create_legend_item("보라: 경로", QColor(255, 0, 255)))
        layout.addLayout(legend_layout)

        self.setLayout(layout)

    def create_legend_item(self, text, color):
        """범례 아이템 생성"""
        label = QLabel(f"■ {text}")
        label.setStyleSheet(f"QLabel {{ color: rgb({color.red()}, {color.green()}, {color.blue()}); }}")
        return label

    def set_mode(self, mode):
        """모드 설정"""
        self.setting_mode = mode
        if mode == 'start':
            self.info_label.setText("시작 위치를 클릭하세요 (빨간 네모)")
            self.set_start_btn.setStyleSheet("QPushButton { background-color: #4a4; }")
            self.set_goal_btn.setStyleSheet("")
        elif mode == 'goal':
            self.info_label.setText("도착 위치를 클릭하세요 (초록 영역)")
            self.set_goal_btn.setStyleSheet("QPushButton { background-color: #4a4; }")
            self.set_start_btn.setStyleSheet("")

    def on_canvas_click(self, event):
        """캔버스 클릭 이벤트"""
        if self.image is None or self.setting_mode is None:
            return

        # 클릭 좌표를 이미지 좌표로 변환
        label_size = self.canvas_label.size()
        if self.canvas_label.pixmap():
            pixmap_size = self.canvas_label.pixmap().size()

            # 스케일 계산
            scale_x = pixmap_size.width() / label_size.width()
            scale_y = pixmap_size.height() / label_size.height()
            scale = max(scale_x, scale_y)

            # 중앙 정렬 오프셋
            offset_x = (label_size.width() - pixmap_size.width() / scale) / 2
            offset_y = (label_size.height() - pixmap_size.height() / scale) / 2

            # 이미지 좌표로 변환
            img_x = int((event.pos().x() - offset_x) * scale)
            img_y = int((event.pos().y() - offset_y) * scale)

            # 범위 체크
            h, w = self.image.shape[:2]
            if 0 <= img_x < w and 0 <= img_y < h:
                # 그리드 좌표로 변환
                grid_pos = self.path_planner.image_to_grid(img_x, img_y, (w, h))

                if self.setting_mode == 'start':
                    self.start_pos = (img_x, img_y)
                    self.info_label.setText(f"시작 위치: ({img_x}, {img_y})")
                    self.setting_mode = None
                    self.set_start_btn.setStyleSheet("")
                elif self.setting_mode == 'goal':
                    self.goal_pos = (img_x, img_y)
                    self.info_label.setText(f"도착 위치: ({img_x}, {img_y})")
                    self.setting_mode = None
                    self.set_goal_btn.setStyleSheet("")

                self.update_canvas()

    def update_view(self, image, colors):
        """뷰 업데이트"""
        self.image = image.copy()
        self.colors = colors

        # 장애물 설정 (검정색 선을 장애물로 사용)
        if colors and 'black' in colors and colors['black'].get('mask') is not None:
            # 검정색 마스크를 사용하여 장애물 설정
            self.path_planner.set_obstacles_from_mask(colors['black']['mask'])
        else:
            self.path_planner.set_obstacles_from_image(image)

        # 파란 원(플레이어) 위치를 자동으로 시작 위치로 설정
        if colors['blue']['center'] is not None and self.start_pos is None:
            self.start_pos = colors['blue']['center']

        # 초록 영역 중심을 자동으로 도착 위치로 설정 (옵션)
        # if colors['green']['center'] is not None and self.goal_pos is None:
        #     self.goal_pos = colors['green']['center']

        self.update_canvas()

    def update_canvas(self):
        """캔버스 업데이트"""
        if self.image is None:
            return

        # 이미지 복사
        vis = self.image.copy()

        # 색상 감지 결과 표시
        if self.colors:
            vis = self.draw_colors(vis, self.colors)

        # 시작 위치 표시
        if self.start_pos:
            cv2.circle(vis, self.start_pos, 15, (255, 0, 255), 3)
            cv2.putText(vis, "START", (self.start_pos[0] - 20, self.start_pos[1] - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)

        # 도착 위치 표시
        if self.goal_pos:
            cv2.circle(vis, self.goal_pos, 15, (255, 0, 255), 3)
            cv2.putText(vis, "GOAL", (self.goal_pos[0] - 20, self.goal_pos[1] - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)

        # 경로 표시
        if self.path:
            self.draw_path(vis)

        # 이미지를 QPixmap으로 변환하여 표시
        height, width, channel = vis.shape
        bytes_per_line = 3 * width
        q_image = QImage(vis.data, width, height, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(q_image)
        scaled_pixmap = pixmap.scaled(self.canvas_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.canvas_label.setPixmap(scaled_pixmap)

    def draw_colors(self, image, colors):
        """색상 감지 결과 그리기"""
        vis = image.copy()
        
        # 이미지 크기 확인
        h, w = vis.shape[:2]

        color_map = {
            'red': (255, 0, 0),
            'blue': (0, 0, 255),
            'yellow': (255, 255, 0),
            'green': (0, 255, 0),
        }

        # 모양 매핑: 파랑=네모(플레이어), 빨강=원(적), 초록=영역(안전지대)
        shape_map = {
            'blue': 'rect',     # 파랑은 네모 (플레이어) - 빨간 네모로 표시
            'red': 'circle',    # 빨강은 원 (적) - 빨간 원으로 표시
            'green': 'area',    # 초록은 영역 (안전지대)
        }

        # 검정색 선 (장애물) 먼저 그리기
        if 'black' in colors and colors['black']['pixels'] > 0:
            mask_black = colors['black'].get('mask')
            if mask_black is not None:
                # 마스크 크기가 이미지와 다를 수 있으므로 리사이즈
                if mask_black.shape[:2] != (h, w):
                    mask_black = cv2.resize(mask_black, (w, h), interpolation=cv2.INTER_NEAREST)
                # 검정색 선을 반투명하게 오버레이
                overlay = vis.copy()
                overlay[mask_black > 0] = [0, 0, 0]  # 검정색
                alpha = 0.5
                cv2.addWeighted(overlay, alpha, vis, 1 - alpha, 0, vis)
        
        # 초록색 영역 (안전지대) 그리기
        if 'green' in colors and colors['green']['pixels'] > 0:
            mask_green = colors['green'].get('mask')
            if mask_green is not None:
                # 마스크 크기가 이미지와 다를 수 있으므로 리사이즈
                if mask_green.shape[:2] != (h, w):
                    mask_green = cv2.resize(mask_green, (w, h), interpolation=cv2.INTER_NEAREST)
                # 안전지대를 반투명하게 표시
                overlay = vis.copy()
                overlay[mask_green > 0] = [0, 255, 0]  # 초록색
                alpha = 0.2
                cv2.addWeighted(overlay, alpha, vis, 1 - alpha, 0, vis)
        
        # 객체 그리기 (플레이어, 적)
        for color_name, color_info in colors.items():
            if color_name in ['black', 'green']:  # 이미 처리함
                continue
                
            if color_info['center'] is not None:
                center = color_info['center']
                # 좌표가 이미지 범위 내에 있는지 확인
                if not (0 <= center[0] < w and 0 <= center[1] < h):
                    continue  # 범위를 벗어나면 건너뛰기
                    
                pixels = color_info['pixels']
                rgb_color = color_map.get(color_name, (255, 255, 255))
                shape = shape_map.get(color_name, 'circle')

                # 색상에 따라 다른 모양으로 그리기
                if shape == 'rect':
                    # 파랑: 네모 (플레이어) - 빨간 네모로 표시
                    size = 10
                    pt1 = (max(0, center[0] - size), max(0, center[1] - size))
                    pt2 = (min(w - 1, center[0] + size), min(h - 1, center[1] + size))
                    cv2.rectangle(vis, pt1, pt2, (255, 0, 0), 2)  # 빨간 네모로 표시
                elif shape == 'circle':
                    # 빨강: 원 (적) - 빨간 원으로 표시
                    cv2.circle(vis, center, 8, (255, 0, 0), 2)  # 빨간 원으로 표시

                # 텍스트 표시
                label_map = {
                    'blue': 'Player',
                    'red': 'Enemy',
                }
                text = label_map.get(color_name, color_name)
                # 텍스트 위치가 이미지 범위 내에 있는지 확인
                text_x = min(w - 50, center[0] + 12)
                text_y = center[1]
                cv2.putText(vis, text, (text_x, text_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)  # 빨간 텍스트

        # 장애물 오버레이 (파란 원 영역을 반투명하게)
        if self.path_planner.grid is not None:
            self.draw_obstacle_overlay(vis)

        return vis

    def draw_obstacle_overlay(self, image):
        """장애물 그리드 오버레이"""
        h, w = image.shape[:2]

        # 그리드를 이미지 크기로 리사이즈
        grid_resized = cv2.resize(
            self.path_planner.grid.T.astype(np.uint8) * 255,
            (w, h),
            interpolation=cv2.INTER_NEAREST
        )

        # 빨간색 반투명 오버레이
        overlay = image.copy()
        overlay[grid_resized > 0] = [150, 0, 0]  # 빨간색

        # 블렌딩
        alpha = 0.3
        cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)

    def draw_path(self, image):
        """경로 그리기"""
        if not self.path or len(self.path) < 2:
            return

        h, w = image.shape[:2]

        # 경로를 선으로 그리기
        for i in range(len(self.path) - 1):
            p1 = self.path_planner.grid_to_image(self.path[i][0], self.path[i][1], (w, h))
            p2 = self.path_planner.grid_to_image(self.path[i+1][0], self.path[i+1][1], (w, h))

            cv2.line(image, p1, p2, (255, 0, 255), 3)

        # 각 경로 포인트에 작은 원 그리기
        for point in self.path:
            img_point = self.path_planner.grid_to_image(point[0], point[1], (w, h))
            cv2.circle(image, img_point, 3, (255, 0, 255), -1)

    def plan_path(self):
        """경로 계획"""
        if self.start_pos is None or self.goal_pos is None:
            self.info_label.setText("시작 위치와 도착 위치를 먼저 설정하세요!")
            return

        if self.image is None:
            return

        h, w = self.image.shape[:2]

        # 이미지 좌표를 그리드 좌표로 변환
        start_grid = self.path_planner.image_to_grid(self.start_pos[0], self.start_pos[1], (w, h))
        goal_grid = self.path_planner.image_to_grid(self.goal_pos[0], self.goal_pos[1], (w, h))

        # A* 경로 계획
        self.path = self.path_planner.find_path(start_grid, goal_grid)

        if self.path:
            self.info_label.setText(f"경로 찾음! 길이: {len(self.path)} 스텝")
        else:
            self.info_label.setText("경로를 찾을 수 없습니다 (장애물 때문)")

        self.update_canvas()

    def clear_all(self):
        """모두 초기화"""
        self.start_pos = None
        self.goal_pos = None
        self.path = None
        self.setting_mode = None
        self.set_start_btn.setStyleSheet("")
        self.set_goal_btn.setStyleSheet("")
        self.info_label.setText("시작 위치와 도착 위치를 클릭하세요")
        self.update_canvas()
