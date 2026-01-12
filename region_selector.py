"""
화면 영역 선택 도구 (투명 창 방식)
투명한 캡쳐창을 띄워 이동/리사이즈하여 캡처할 영역을 지정
"""
import mss
import numpy as np
from PyQt5.QtWidgets import QWidget, QApplication
from PyQt5.QtCore import Qt, QRect, pyqtSignal, QPoint
from PyQt5.QtGui import QPainter, QPen, QColor, QBrush, QFont
from PIL import Image


class RegionSelectorWidget(QWidget):
    """투명한 캡쳐창 위젯"""
    region_selected = pyqtSignal(dict)  # 영역 선택 완료 시그널

    def __init__(self):
        super().__init__()
        self.drag_position = None
        self.resize_edge = None
        self.min_size = 50  # 최소 크기
        
        # 초기 크기와 위치
        screen = QApplication.primaryScreen().geometry()
        initial_width = 400
        initial_height = 300
        initial_x = (screen.width() - initial_width) // 2
        initial_y = (screen.height() - initial_height) // 2
        
        self.init_ui(initial_x, initial_y, initial_width, initial_height)

    def init_ui(self, x, y, width, height):
        """UI 초기화"""
        self.setWindowTitle('캡쳐 영역 선택 - 창을 이동/리사이즈하세요 (Enter: 확인, ESC: 취소)')

        # 윈도우 플래그 설정
        self.setWindowFlags(
            Qt.Window |
            Qt.FramelessWindowHint |
            Qt.WindowStaysOnTopHint
        )

        # 투명도 설정
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setWindowOpacity(0.3)

        # 마우스 추적 활성화
        self.setMouseTracking(True)

        # 초기 위치와 크기 설정
        self.setGeometry(x, y, width, height)

    def showEvent(self, event):
        """윈도우가 표시될 때"""
        super().showEvent(event)
        self.setFocus()
        self.activateWindow()
        self.raise_()

    def get_resize_edge(self, pos):
        """마우스 위치가 리사이즈 가능한 영역인지 확인"""
        margin = 10
        rect = self.rect()
        
        # 모서리 영역 확인 (우선순위: 모서리 > 가장자리)
        if pos.x() <= margin and pos.y() <= margin:
            return 'top-left'
        elif pos.x() >= rect.width() - margin and pos.y() <= margin:
            return 'top-right'
        elif pos.x() <= margin and pos.y() >= rect.height() - margin:
            return 'bottom-left'
        elif pos.x() >= rect.width() - margin and pos.y() >= rect.height() - margin:
            return 'bottom-right'
        # 가장자리 영역 확인
        elif pos.x() <= margin:
            return 'left'
        elif pos.x() >= rect.width() - margin:
            return 'right'
        elif pos.y() <= margin:
            return 'top'
        elif pos.y() >= rect.height() - margin:
            return 'bottom'
        return None

    def get_cursor_for_edge(self, edge):
        """리사이즈 엣지에 맞는 커서 반환"""
        cursors = {
            'top-left': Qt.SizeFDiagCursor,
            'top-right': Qt.SizeBDiagCursor,
            'bottom-left': Qt.SizeBDiagCursor,
            'bottom-right': Qt.SizeFDiagCursor,
            'left': Qt.SizeHorCursor,
            'right': Qt.SizeHorCursor,
            'top': Qt.SizeVerCursor,
            'bottom': Qt.SizeVerCursor,
        }
        return cursors.get(edge, Qt.ArrowCursor)

    def mousePressEvent(self, event):
        """마우스 클릭"""
        if event.button() == Qt.LeftButton:
            pos = event.pos()
            self.resize_edge = self.get_resize_edge(pos)
            
            if self.resize_edge:
                # 리사이즈 시작
                self.drag_position = pos
            else:
                # 창 이동 시작
                self.drag_position = event.globalPos() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, event):
        """마우스 이동"""
        if self.drag_position is None:
            # 커서 변경
            edge = self.get_resize_edge(event.pos())
            if edge:
                self.setCursor(self.get_cursor_for_edge(edge))
            else:
                self.setCursor(Qt.ArrowCursor)
        else:
            if self.resize_edge:
                # 리사이즈 중
                self.handle_resize(event)
            else:
                # 창 이동 중
                self.move(event.globalPos() - self.drag_position)

    def handle_resize(self, event):
        """리사이즈 처리"""
        if not self.resize_edge:
            return
            
        rect = self.geometry()
        global_pos = event.globalPos()
        local_pos = event.pos()
        
        # 드래그 거리 계산
        delta = local_pos - self.drag_position
        
        new_rect = QRect(rect)
        
        if 'left' in self.resize_edge:
            new_left = rect.left() + delta.x()
            new_width = rect.width() - delta.x()
            if new_width >= self.min_size:
                new_rect.setLeft(new_left)
                new_rect.setWidth(new_width)
        
        if 'right' in self.resize_edge:
            new_width = rect.width() + delta.x()
            if new_width >= self.min_size:
                new_rect.setWidth(new_width)
        
        if 'top' in self.resize_edge:
            new_top = rect.top() + delta.y()
            new_height = rect.height() - delta.y()
            if new_height >= self.min_size:
                new_rect.setTop(new_top)
                new_rect.setHeight(new_height)
        
        if 'bottom' in self.resize_edge:
            new_height = rect.height() + delta.y()
            if new_height >= self.min_size:
                new_rect.setHeight(new_height)
        
        self.setGeometry(new_rect)
        self.drag_position = local_pos

    def mouseReleaseEvent(self, event):
        """마우스 릴리즈"""
        if event.button() == Qt.LeftButton:
            self.drag_position = None
            self.resize_edge = None
            self.setCursor(Qt.ArrowCursor)

    def paintEvent(self, event):
        """화면 그리기"""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        rect = self.rect()
        
        # 반투명 배경 (약간 어둡게)
        painter.fillRect(rect, QColor(0, 0, 0, 50))

        # 빨간 테두리
        pen = QPen(QColor(255, 0, 0), 3, Qt.SolidLine)
        painter.setPen(pen)
        painter.drawRect(rect.adjusted(1, 1, -1, -1))

        # 모서리와 가장자리에 리사이즈 핸들 표시
        margin = 10
        handle_size = 8
        
        # 모서리 핸들
        handles = [
            QRect(0, 0, handle_size, handle_size),  # top-left
            QRect(rect.width() - handle_size, 0, handle_size, handle_size),  # top-right
            QRect(0, rect.height() - handle_size, handle_size, handle_size),  # bottom-left
            QRect(rect.width() - handle_size, rect.height() - handle_size, handle_size, handle_size),  # bottom-right
        ]
        
        painter.setPen(QPen(QColor(255, 255, 255), 2))
        painter.setBrush(QBrush(QColor(255, 0, 0, 200)))
        for handle in handles:
            painter.drawRect(handle)

        # 크기 표시
        width = rect.width()
        height = rect.height()
        text = f"{width} x {height}"

        # 텍스트 위치 (중앙 상단)
        text_x = (rect.width() - 100) // 2
        text_y = 25

        # 텍스트 배경
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(QColor(0, 0, 0, 200)))
        painter.drawRect(text_x - 5, text_y - 18, 110, 25)

        # 텍스트
        painter.setPen(QColor(255, 255, 255))
        font = QFont()
        font.setPointSize(12)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(text_x, text_y, text)

        # 안내 메시지 (하단)
        painter.setPen(QColor(255, 255, 255))
        font = QFont()
        font.setPointSize(10)
        painter.setFont(font)
        message = "창을 드래그하여 이동, 모서리/가장자리를 드래그하여 리사이즈 | Enter: 확인, ESC: 취소"
        text_rect = QRect(10, rect.height() - 30, rect.width() - 20, 25)
        painter.drawText(text_rect, Qt.AlignCenter, message)

    def keyPressEvent(self, event):
        """키보드 이벤트"""
        if event.key() == Qt.Key_Escape:
            print("영역 선택 취소됨")
            self.close()
        elif event.key() == Qt.Key_Return or event.key() == Qt.Key_Enter:
            # Enter 키로 선택 완료
            rect = self.geometry()
            if rect.width() >= self.min_size and rect.height() >= self.min_size:
                region = {
                    'left': rect.x(),
                    'top': rect.y(),
                    'width': rect.width(),
                    'height': rect.height()
                }
                print(f"영역 선택 완료: ({region['left']}, {region['top']}, {region['width']}, {region['height']})")
                self.region_selected.emit(region)
                self.close()
            else:
                print(f"영역이 너무 작습니다. 최소 크기: {self.min_size}x{self.min_size}")


def update_config_file(region):
    """config.py 파일에 SCREEN_REGION 업데이트"""
    import re
    config_path = "config.py"

    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # SCREEN_REGION 값 찾기
        region_tuple = (region['left'], region['top'], region['width'], region['height'])
        pattern = r'SCREEN_REGION\s*=\s*.*'
        new_line = f'SCREEN_REGION = {region_tuple}  # Auto-generated by region_selector.py'

        if re.search(pattern, content):
            # 기존 값 업데이트
            new_content = re.sub(pattern, new_line, content)
        else:
            # 값이 없으면 추가
            new_content = content + f'\n\n{new_line}\n'

        with open(config_path, 'w', encoding='utf-8') as f:
            f.write(new_content)

        print(f"✅ config.py 업데이트 완료!")
        return True

    except Exception as e:
        print(f"❌ config.py 업데이트 실패: {e}")
        return False


def save_preview(region):
    """선택한 영역의 미리보기 저장"""
    try:
        with mss.mss() as sct:
            screenshot = sct.grab(region)
            img = Image.frombytes('RGB', screenshot.size, screenshot.rgb)
            preview_path = "region_preview.png"
            img.save(preview_path)
            print(f"📷 미리보기가 {preview_path}에 저장되었습니다.")
            return True
    except Exception as e:
        print(f"⚠️  미리보기 생성 실패: {e}")
        return False


def main():
    """메인 함수"""
    import sys

    print("=" * 60)
    print("화면 캡쳐 영역 선택 도구")
    print("=" * 60)
    print("\n안내:")
    print("1. 투명한 캡쳐창이 화면 중앙에 나타납니다")
    print("2. 창을 드래그하여 원하는 위치로 이동하세요")
    print("3. 창의 모서리나 가장자리를 드래그하여 크기를 조절하세요")
    print("4. Enter 키를 누르면 선택한 영역이 저장됩니다")
    print("5. ESC 키를 누르면 취소됩니다")
    print("6. 선택한 영역의 좌표가 자동으로 config.py에 저장됩니다")
    print("\n준비되면 Enter를 누르세요...")
    print("(게임 창을 미리 원하는 위치에 배치해주세요)")
    input()

    # Qt 애플리케이션 생성
    app = QApplication(sys.argv)

    # 영역 선택 위젯 생성
    selector = RegionSelectorWidget()
    selected_region = None

    def on_region_selected(region):
        """영역 선택 완료 콜백"""
        nonlocal selected_region
        selected_region = region

    selector.region_selected.connect(on_region_selected)
    selector.show()

    # 이벤트 루프 실행
    app.exec_()

    # 결과 처리
    if selected_region is None:
        print("\n❌ 영역 선택이 취소되었습니다.")
        return

    print("\n" + "=" * 60)
    print("선택한 영역:")
    print("=" * 60)
    print(f"  X: {selected_region['left']}")
    print(f"  Y: {selected_region['top']}")
    print(f"  Width: {selected_region['width']}")
    print(f"  Height: {selected_region['height']}")
    print(f"\n  Python tuple: ({selected_region['left']}, {selected_region['top']}, {selected_region['width']}, {selected_region['height']})")
    print("=" * 60)

    # config.py 업데이트
    if update_config_file(selected_region):
        print("\n✅ 설정이 저장되었습니다!")
        print("이제 train.py 또는 test_environment.py를 실행하면")
        print("선택한 영역이 자동으로 캡쳐됩니다.")
    else:
        print("\n⚠️  자동 저장에 실패했습니다.")
        print("수동으로 config.py를 열고 다음 줄을 추가/수정하세요:")
        print(f"\nSCREEN_REGION = ({selected_region['left']}, {selected_region['top']}, {selected_region['width']}, {selected_region['height']})")

    # 선택한 영역 미리보기
    save_preview(selected_region)

    print("\n완료!")


if __name__ == "__main__":
    main()
