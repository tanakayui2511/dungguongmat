import pyttsx3
import threading
import queue
import time

class ResponseManager:
    """
    Quản lý các phản hồi từ Robot dạng văn bản và giọng nói thời gian thực.
    Sử dụng luồng chạy nền (threading + queue) để không làm đơ giao diện đồ họa.
    """
    def __init__(self):
        self.speech_queue = queue.Queue()
        self.is_running = True
        self.last_speech_time = 0
        self.speech_cooldown = 5.0 # Không lặp lại giọng nói quá nhanh (cách nhau 5 giây)
        self.last_emotion = None
        
        # Từ điển chứa các câu phản hồi theo cảm xúc (tiếng Việt thân thiện)
        self.emotion_responses = {
            "angry": [
                "Bạn có vẻ đang giận dữ. Hãy hít thở thật sâu để lấy lại bình tĩnh nhé!",
                "Tôi nhận thấy bạn đang bực mình. Có chuyện gì xảy ra vậy?"
            ],
            "disgust": [
                "Có điều gì làm bạn cảm thấy khó chịu hay sao?",
                "Hình như có thứ gì đó không vừa ý bạn thì phải."
            ],
            "fear": [
                "Đừng lo lắng, có tôi ở đây rồi. Mọi chuyện sẽ ổn thôi!",
                "Bạn đang cảm thấy sợ hãi à? Đừng lo nhé."
            ],
            "happy": [
                "Bạn có vẻ rất vui! Nụ cười của bạn thật tuyệt vời!",
                "Hôm nay là một ngày vui của bạn đúng không? Thật tuyệt!"
            ],
            "sad": [
                "Bạn đang buồn à? Hãy chia sẻ với tôi nhé, tôi luôn lắng nghe bạn.",
                "Đừng buồn nữa nhé, hãy lạc quan lên nào!"
            ],
            "surprise": [
                "Ồ! Có điều gì làm bạn ngạc nhiên đến thế?",
                "Bạn vừa khám phá ra điều gì bất ngờ à?"
            ],
            "neutral": [
                "Bạn trông rất thư thái và bình tĩnh.",
                "Trạng thái của bạn đang rất cân bằng."
            ]
        }

        # Khởi chạy luồng nói chạy nền
        self.speech_thread = threading.Thread(target=self._speech_worker, daemon=True)
        self.speech_thread.start()

    def _speech_worker(self):
        """Worker chạy trong luồng phụ chuyên xử lý giọng nói pyttsx3."""
        # Khởi tạo pyttsx3 ngay tại luồng này (bắt buộc trên Windows để tránh lỗi SAPI5)
        try:
            engine = pyttsx3.init()
            engine.setProperty('rate', 160)  # Tốc độ nói
            engine.setProperty('volume', 1.0) # Âm lượng (0.0 đến 1.0)

            # Tìm giọng đọc tiếng Việt nếu có
            voices = engine.getProperty('voices')
            vietnamese_voice_found = False
            for voice in voices:
                # Kiểm tra tên hoặc ID có chứa ký hiệu tiếng Việt
                if "vietnam" in voice.name.lower() or "vi" in voice.id.lower():
                    engine.setProperty('voice', voice.id)
                    vietnamese_voice_found = True
                    break
            
            if not vietnamese_voice_found:
                print("Lưu ý: Không tìm thấy giọng đọc tiếng Việt hệ thống, sử dụng giọng mặc định.")
        except Exception as e:
            print(f"Lỗi khởi tạo động cơ giọng nói pyttsx3: {e}")
            engine = None

        while self.is_running:
            try:
                # Chờ lệnh nói mới từ Queue (chờ tối đa 1 giây để kiểm tra cờ tắt ứng dụng)
                text_to_speak = self.speech_queue.get(timeout=1.0)
                if text_to_speak is None:
                    break # Nhận tín hiệu tắt luồng

                if engine is not None:
                    # Chạy phát âm và chờ phát xong
                    # Do chạy ở luồng phụ nên không lo đơ GUI
                    engine.say(text_to_speak)
                    engine.runAndWait()

                self.speech_queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Lỗi trong quá trình nói: {e}")
                
        print("Luồng giọng nói đã dừng.")

    def get_response_text(self, emotion):
        """Lấy câu phản hồi bằng chữ dựa trên cảm xúc."""
        import random
        if emotion in self.emotion_responses:
            return random.choice(self.emotion_responses[emotion])
        return "Tôi đang quan sát bạn."

    def trigger_response(self, emotion, voice_enabled=True):
        """
        Kích hoạt phản hồi dựa trên cảm xúc.
        Trả về câu phản hồi dạng text để hiển thị lên GUI.
        """
        current_time = time.time()
        
        # Chỉ lấy câu trả lời
        response_text = self.get_response_text(emotion)
        
        # Kiểm tra điều kiện giãn cách (cooldown) để tránh Robot nói liên tục gây khó chịu
        if voice_enabled and (emotion != self.last_emotion or (current_time - self.last_speech_time) > self.speech_cooldown):
            self.last_speech_time = current_time
            self.last_emotion = emotion
            
            # Gửi text vào hàng đợi để luồng phụ phát âm thanh
            self.speech_queue.put(response_text)
            
        return response_text

    def clean_up(self):
        """Dừng luồng chạy nền và giải phóng hàng đợi."""
        self.is_running = False
        self.speech_queue.put(None) # Gửi sentinel để ngắt vòng lặp thread
        if self.speech_thread.is_alive():
            self.speech_thread.join(timeout=2.0)
