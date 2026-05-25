import cv2

class CameraManager:
    """
    Quản lý việc kết nối, đọc dữ liệu hình ảnh từ Webcam và giải phóng tài nguyên.
    """
    def __init__(self, video_source=0, width=640, height=480):
        self.video_source = video_source
        self.width = width
        self.height = height
        self.cap = None
        self.is_running = False

    def start(self):
        """Mở kết nối tới camera."""
        if self.cap is not None:
            self.release()
            
        self.cap = cv2.VideoCapture(self.video_source)
        if not self.cap.isOpened():
            print(f"Lỗi: Không thể mở camera nguồn {self.video_source}")
            self.is_running = False
            return False
            
        # Cấu hình độ phân giải cho camera nếu phần cứng hỗ trợ
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        
        self.is_running = True
        return True

    def get_frame(self):
        """
        Đọc một khung hình từ camera.
        Trả về:
            ret: True nếu đọc thành công, False nếu thất bại.
            frame_bgr: Khung hình gốc định dạng BGR (cho OpenCV xử lý).
            frame_rgb: Khung hình định dạng RGB (cho GUI hiển thị).
        """
        if not self.is_running or self.cap is None:
            return False, None, None

        ret, frame = self.cap.read()
        if not ret or frame is None:
            return False, None, None

        # Đảm bảo resize frame về kích thước chuẩn (để xử lý mượt hơn trên i3-1220P)
        frame_bgr = cv2.resize(frame, (self.width, self.height))
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        
        return True, frame_bgr, frame_rgb

    def release(self):
        """Giải phóng camera."""
        self.is_running = False
        if self.cap is not None:
            if self.cap.isOpened():
                self.cap.release()
            self.cap = None
        print("Camera đã được giải phóng.")
