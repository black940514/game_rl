"""
간단한 A* 경로 계획 알고리즘
장애물(파란 원)을 피해서 목표 지점까지 가는 경로를 찾습니다
"""
import numpy as np
import heapq
from typing import List, Tuple, Optional


class PathPlanner:
    """A* 경로 계획기"""

    def __init__(self, grid_size=(50, 50)):
        """
        Args:
            grid_size: 그리드 크기 (width, height)
        """
        self.grid_size = grid_size
        self.grid = np.zeros(grid_size, dtype=np.uint8)  # 0: 빈 공간, 1: 장애물

    def set_obstacles_from_colors(self, colors, image_size):
        """
        색상 감지 결과로부터 장애물 설정

        Args:
            colors: detect_colors() 결과
            image_size: 원본 이미지 크기 (width, height)
        """
        # 그리드 초기화
        self.grid.fill(0)

        # 파란 원(적)을 장애물로 표시
        blue_pixels = colors['blue']['pixels']
        if blue_pixels > 0:
            # 간단히 파란색 영역을 장애물로 처리
            # 실제로는 cv2.findContours 등을 사용할 수 있음
            pass

    def image_to_grid(self, x, y, image_size):
        """이미지 좌표를 그리드 좌표로 변환"""
        gx = int(x / image_size[0] * self.grid_size[0])
        gy = int(y / image_size[1] * self.grid_size[1])
        return (gx, gy)

    def grid_to_image(self, gx, gy, image_size):
        """그리드 좌표를 이미지 좌표로 변환"""
        x = int(gx / self.grid_size[0] * image_size[0])
        y = int(gy / self.grid_size[1] * image_size[1])
        return (x, y)

    def is_valid(self, pos):
        """좌표가 유효한지 확인"""
        x, y = pos
        if x < 0 or x >= self.grid_size[0] or y < 0 or y >= self.grid_size[1]:
            return False
        return self.grid[x, y] == 0

    def get_neighbors(self, pos):
        """이웃 노드 가져오기 (8방향)"""
        x, y = pos
        neighbors = []

        # 8방향
        directions = [
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),           (0, 1),
            (1, -1),  (1, 0),  (1, 1)
        ]

        for dx, dy in directions:
            nx, ny = x + dx, y + dy
            if self.is_valid((nx, ny)):
                # 대각선 이동 비용은 sqrt(2), 직선은 1
                cost = 1.414 if dx != 0 and dy != 0 else 1.0
                neighbors.append(((nx, ny), cost))

        return neighbors

    def heuristic(self, pos1, pos2):
        """휴리스틱 함수 (유클리드 거리)"""
        return np.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)

    def find_path(self, start, goal):
        """
        A* 알고리즘으로 경로 찾기

        Args:
            start: 시작 좌표 (x, y)
            goal: 목표 좌표 (x, y)

        Returns:
            경로 리스트 [(x1, y1), (x2, y2), ...] 또는 None
        """
        if not self.is_valid(start) or not self.is_valid(goal):
            return None

        # 우선순위 큐: (f_score, counter, node)
        counter = 0
        open_set = [(0, counter, start)]
        came_from = {}

        g_score = {start: 0}
        f_score = {start: self.heuristic(start, goal)}

        while open_set:
            _, _, current = heapq.heappop(open_set)

            # 목표 도달
            if current == goal:
                return self.reconstruct_path(came_from, current)

            # 이웃 탐색
            for neighbor, cost in self.get_neighbors(current):
                tentative_g_score = g_score[current] + cost

                if neighbor not in g_score or tentative_g_score < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g_score
                    f = tentative_g_score + self.heuristic(neighbor, goal)
                    f_score[neighbor] = f

                    counter += 1
                    heapq.heappush(open_set, (f, counter, neighbor))

        # 경로를 찾지 못함
        return None

    def reconstruct_path(self, came_from, current):
        """경로 재구성"""
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        path.reverse()
        return path

    def set_obstacles_from_image(self, image, threshold=100):
        """
        이미지로부터 장애물 설정 (파란색 영역)

        Args:
            image: RGB 이미지 (numpy array)
            threshold: 파란색 판단 임계값
        """
        import cv2

        # 이미지를 그리드 크기로 리사이즈
        resized = cv2.resize(image, self.grid_size)

        # HSV로 변환
        hsv = cv2.cvtColor(resized, cv2.COLOR_RGB2HSV)

        # 파란색 마스크
        lower_blue = np.array([100, 100, 50])
        upper_blue = np.array([130, 255, 255])
        mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)

        # 그리드에 장애물 설정
        self.grid = (mask_blue > 0).astype(np.uint8).T

        # 모폴로지 연산으로 장애물 확장 (안전 마진)
        kernel = np.ones((3, 3), np.uint8)
        self.grid = cv2.dilate(self.grid.T, kernel, iterations=1).T

        return self.grid
    
    def set_obstacles_from_mask(self, mask):
        """
        마스크로부터 장애물 설정 (검정색 선)
        
        Args:
            mask: 이진 마스크 이미지 (numpy array)
        """
        import cv2
        
        # 마스크를 그리드 크기로 리사이즈
        resized_mask = cv2.resize(mask, self.grid_size, interpolation=cv2.INTER_NEAREST)
        
        # 그리드에 장애물 설정
        self.grid = (resized_mask > 0).astype(np.uint8).T
        
        # 모폴로지 연산으로 장애물 확장 (안전 마진)
        kernel = np.ones((2, 2), np.uint8)
        self.grid = cv2.dilate(self.grid.T, kernel, iterations=1).T
        
        return self.grid