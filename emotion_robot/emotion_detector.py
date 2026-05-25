import cv2
from fer.fer import FER

class EmotionDetector:
    """
    Quản lý việc phát hiện khuôn mặt và nhận dạng cảm xúc bằng Haar Cascade và thư viện FER.
    """
    def __init__(self):
        # Khởi tạo bộ phát hiện khuôn mặt Haar Cascade để vẽ khung nhanh trong thời gian thực
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        # Khởi tạo mô hình FER để nhận diện cảm xúc
        # mtcnn=False giúp khởi chạy nhanh và nhẹ hơn, phù hợp cho CPU tầm trung
        self.emotion_detector = FER(mtcnn=False)

    def detect_faces(self, frame):
        """
        Phát hiện nhanh vị trí các khuôn mặt trong khung hình (dành cho luồng hiển thị camera mượt).
        Trả về:
            Danh sách các tọa độ khuôn mặt: [(x, y, w, h), ...]
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # detectMultiScale giúp tìm kiếm khuôn mặt trên ảnh xám
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(100, 100) # Chỉ nhận khuôn mặt có kích thước tối thiểu để lọc nhiễu
        )
        return faces

    def analyze_emotion(self, frame):
        """
        Phân tích cảm xúc của khuôn mặt lớn nhất trong khung hình.
        Trả về:
            dominant_emotion: Tên cảm xúc nổi bật (str) hoặc None.
            confidence: Độ tin cậy (float, từ 0.0 đến 1.0) hoặc 0.0.
            all_emotions: Dictionary chứa xác suất của tất cả cảm xúc hoặc None.
        """
        try:
            # detect_emotions trả về danh sách các khuôn mặt cùng điểm số cảm xúc của chúng
            results = self.emotion_detector.detect_emotions(frame)
            if not results:
                return None, 0.0, None

            # Lấy khuôn mặt đầu tiên (hoặc có thể chọn khuôn mặt lớn nhất)
            # FER trả về dạng: [{'box': [x, y, w, h], 'emotions': {'happy': 0.9, ...}}]
            first_face = results[0]
            emotions = first_face["emotions"]
            
            # Tìm cảm xúc có điểm số cao nhất
            dominant_emotion = max(emotions, key=emotions.get)
            confidence = emotions[dominant_emotion]
            
            return dominant_emotion, confidence, emotions
        except Exception as e:
            print(f"Lỗi khi nhận diện cảm xúc: {e}")
            return None, 0.0, None
