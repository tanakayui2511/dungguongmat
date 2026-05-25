import os
import sys

# Thêm thư mục hiện tại vào sys.path để đảm bảo import chéo giữa các file hoạt động tốt
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from camera import CameraManager
from emotion_detector import EmotionDetector
from response_system import ResponseManager
from gui import EmotionRobotGUI

def main():
    print("Khởi động hệ thống nhận diện cảm xúc tương tác người máy...")
    
    # 1. Khởi tạo các quản trị mô-đun chức năng
    camera_mgr = CameraManager(video_source=0, width=640, height=480)
    detector = EmotionDetector()
    response_mgr = ResponseManager()
    
    # 2. Khởi tạo và liên kết giao diện đồ họa
    app = EmotionRobotGUI(
        camera_mgr=camera_mgr,
        detector=detector,
        response_mgr=response_mgr
    )
    
    print("Mọi thứ đã sẵn sàng. Đang khởi chạy giao diện GUI...")
    # 3. Chạy vòng lặp giao diện chính
    app.run()

if __name__ == "__main__":
    main()
