import tkinter as tk
import customtkinter as ctk
from PIL import Image, ImageTk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import cv2
import numpy as np
import threading
import queue
import time
import random

# Khởi tạo giao diện CustomTkinter
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

class EmotionRobotGUI:
    """
    Giao diện điều khiển chính cho hệ thống tương tác người máy nhận diện cảm xúc.
    Hỗ trợ cả chế độ Webcam thực tế và chế độ Giả lập (Simulation Mode) nếu không có camera.
    """
    def __init__(self, camera_mgr, detector, response_mgr):
        self.camera_mgr = camera_mgr
        self.detector = detector
        self.response_mgr = response_mgr

        # Dữ liệu thống kê cảm xúc
        self.emotion_history = {
            "happy": 0, "sad": 0, "angry": 0, 
            "surprise": 0, "fear": 0, "disgust": 0, "neutral": 0
        }
        
        # Bảng màu tương ứng với từng cảm xúc
        self.emotion_colors = {
            "happy": "#2ecc71",     # Xanh lá
            "sad": "#3498db",       # Xanh dương
            "angry": "#e74c3c",     # Đỏ
            "surprise": "#e67e22",  # Cam
            "fear": "#9b59b6",      # Tím
            "disgust": "#1abc9c",   # Xanh ngọc
            "neutral": "#95a5a6",   # Xám
            "không rõ": "#7f8c8d"   # Xám đậm
        }

        # Khởi tạo cửa sổ chính
        self.root = ctk.CTk()
        self.root.title("Emotion Recognition HCI - Robot Tương Tác Cảm Xúc")
        self.root.geometry("1100x680")
        self.root.resizable(False, False)

        # Biến trạng thái
        self.is_camera_on = False
        self.is_simulating = False
        self.voice_enabled = tk.BooleanVar(value=True)
        
        # Threading cho xử lý AI
        self.predict_queue = queue.Queue(maxsize=1)
        self.prediction_thread = None
        self.predict_thread_running = False
        
        # Trạng thái kết quả phân tích hiện tại (an toàn đa luồng)
        self.current_emotion = "không rõ"
        self.current_confidence = 0.0
        self.current_response = "Bắt đầu camera hoặc chế độ Giả lập để bắt đầu!"
        self.data_lock = threading.Lock()

        # Tạo giao diện các widget
        self._build_ui()

    def _build_ui(self):
        """Thiết kế bố cục giao diện của ứng dụng."""
        
        # --- HEADER ---
        header_frame = ctk.CTkFrame(self.root, height=60, corner_radius=0, fg_color="#1a1a1a")
        header_frame.pack(fill="x", side="top")
        
        title_label = ctk.CTkLabel(
            header_frame, 
            text="HỆ THỐNG TƯƠNG TÁC NGƯỜI - MÁY NHẬN DIỆN CẢM XÚC THỜI GIAN THỰC",
            font=ctk.CTkFont(family="Inter", size=18, weight="bold"),
            text_color="#ffffff"
        )
        title_label.place(relx=0.5, rely=0.5, anchor="center")

        # --- CHỨA CHÍNH (MAIN CONTAINER) ---
        main_container = ctk.CTkFrame(self.root, fg_color="transparent")
        main_container.pack(fill="both", expand=True, padx=20, pady=20)

        # Chia 2 cột: Cột trái (Camera) rộng hơn, Cột phải (Stats & Control)
        main_container.grid_columnconfigure(0, weight=6, minsize=600)
        main_container.grid_columnconfigure(1, weight=4, minsize=400)
        main_container.grid_rowconfigure(0, weight=1)

        # ==================== CỘT TRÁI (CAMERA PANEL) ====================
        left_panel = ctk.CTkFrame(main_container, corner_radius=15)
        left_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        
        # Tiêu đề Camera
        camera_title = ctk.CTkLabel(
            left_panel, text="CAMERA GIÁM SÁT REAL-TIME", 
            font=ctk.CTkFont(size=14, weight="bold")
        )
        camera_title.pack(pady=10)

        # Khung hình Camera (Canvas/Label)
        self.video_label = ctk.CTkLabel(
            left_panel, text="CAMERA ĐANG TẮT\n\nNhấn 'Bật Camera' hoặc 'Chạy Giả Lập'",
            width=580, height=435, fg_color="#151515", corner_radius=10,
            font=ctk.CTkFont(size=14)
        )
        self.video_label.pack(padx=15, pady=5, expand=True)

        # Khung hiển thị chỉ số cảm xúc
        info_frame = ctk.CTkFrame(left_panel, fg_color="transparent")
        info_frame.pack(fill="x", padx=20, pady=(5, 15))
        
        # Chỉ số cảm xúc
        self.lbl_emotion = ctk.CTkLabel(
            info_frame, text="Cảm xúc: KHÔNG RÕ", 
            font=ctk.CTkFont(size=16, weight="bold"),
            text_color=self.emotion_colors["không rõ"]
        )
        self.lbl_emotion.pack(side="left", padx=20)
        
        # Độ tin cậy (Confidence)
        self.lbl_confidence = ctk.CTkLabel(
            info_frame, text="Độ tin cậy: 0.0%", 
            font=ctk.CTkFont(size=16, weight="bold")
        )
        self.lbl_confidence.pack(side="right", padx=20)

        # ==================== CỘT PHẢI (STATS & CONTROLS) ====================
        right_panel = ctk.CTkFrame(main_container, fg_color="transparent")
        right_panel.grid(row=0, column=1, sticky="nsew", padx=(10, 0))
        
        # Chia cột phải làm 3 phần dọc: Robot response (30%), Chart (45%), Control buttons (25%)
        right_panel.grid_rowconfigure(0, weight=3) # Robot Response
        right_panel.grid_rowconfigure(1, weight=5) # Chart
        right_panel.grid_rowconfigure(2, weight=3) # Buttons

        # 1. Khung phản hồi của Robot
        response_frame = ctk.CTkFrame(right_panel, corner_radius=15)
        response_frame.grid(row=0, column=0, sticky="nsew", pady=(0, 10))
        
        lbl_robot_header = ctk.CTkLabel(
            response_frame, text="🤖 PHẢN HỒI CỦA ROBOT", 
            font=ctk.CTkFont(size=13, weight="bold"), text_color="#3498db"
        )
        lbl_robot_header.pack(anchor="w", padx=15, pady=(8, 0))

        self.txt_robot_response = ctk.CTkTextbox(
            response_frame, font=ctk.CTkFont(size=14, family="Inter"),
            fg_color="#1f1f1f", text_color="#ffffff", wrap="word", corner_radius=10
        )
        self.txt_robot_response.pack(fill="both", expand=True, padx=15, pady=10)
        self._set_robot_response(self.current_response)

        # 2. Khung vẽ biểu đồ
        chart_frame = ctk.CTkFrame(right_panel, corner_radius=15)
        chart_frame.grid(row=1, column=0, sticky="nsew", pady=(0, 10))
        
        lbl_chart_header = ctk.CTkLabel(
            chart_frame, text="📊 THỐNG KÊ CẢM XÚC", 
            font=ctk.CTkFont(size=13, weight="bold")
        )
        lbl_chart_header.pack(anchor="w", padx=15, pady=(8, 0))

        # Tích hợp Matplotlib Figure
        self.fig, self.ax = plt.subplots(figsize=(4, 2.0), dpi=100)
        self.fig.patch.set_facecolor('#2b2b2b') # Trùng với màu nền CustomTkinter
        self.ax.set_facecolor('#2b2b2b')
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=chart_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=5)
        self._render_chart()

        # 3. Khung nút điều khiển
        control_frame = ctk.CTkFrame(right_panel, corner_radius=15)
        control_frame.grid(row=2, column=0, sticky="nsew")

        # Nút Bật/Tắt Camera
        self.btn_camera = ctk.CTkButton(
            control_frame, text="Bật Camera", command=self.toggle_camera,
            fg_color="#2ecc71", hover_color="#27ae60", text_color="#ffffff",
            font=ctk.CTkFont(weight="bold")
        )
        self.btn_camera.grid(row=0, column=0, padx=10, pady=10, sticky="ew")

        # Nút Bật/Tắt Chế độ Giả lập
        self.btn_sim = ctk.CTkButton(
            control_frame, text="Chạy Giả Lập", command=self.toggle_simulation,
            fg_color="#e67e22", hover_color="#d35400", text_color="#ffffff",
            font=ctk.CTkFont(weight="bold")
        )
        self.btn_sim.grid(row=0, column=1, padx=10, pady=10, sticky="ew")

        # Nút Reset Thống kê
        self.btn_reset = ctk.CTkButton(
            control_frame, text="Reset Thống kê", command=self.reset_statistics,
            fg_color="#34495e", hover_color="#2c3e50", text_color="#ffffff"
        )
        self.btn_reset.grid(row=1, column=0, padx=10, pady=10, sticky="ew")

        # Checkbox bật tắt âm thanh giọng nói
        self.chk_voice = ctk.CTkSwitch(
            control_frame, text="Giọng nói robot", variable=self.voice_enabled,
            onvalue=True, offvalue=False
        )
        self.chk_voice.grid(row=1, column=1, padx=15, pady=10)

        control_frame.grid_columnconfigure(0, weight=1)
        control_frame.grid_columnconfigure(1, weight=1)

    def _set_robot_response(self, text):
        """Hiển thị văn bản phản hồi lên Textbox."""
        self.txt_robot_response.configure(state="normal")
        self.txt_robot_response.delete("1.0", "end")
        self.txt_robot_response.insert("1.0", f'"{text}"')
        self.txt_robot_response.configure(state="disabled")

    def _render_chart(self):
        """Vẽ biểu đồ cột thống kê số lần nhận diện cảm xúc."""
        self.ax.clear()
        
        # Loại bỏ cảm xúc chưa có lượt nhận diện nào để biểu đồ sạch sẽ hơn
        filtered_data = {k: v for k, v in self.emotion_history.items() if v > 0}
        
        # Nếu chưa có dữ liệu nào, hiển thị biểu đồ rỗng và nhãn thông báo
        if not filtered_data:
            keys = ["Neutral"]
            values = [0]
            colors = [self.emotion_colors["neutral"]]
        else:
            keys = list(filtered_data.keys())
            values = list(filtered_data.values())
            colors = [self.emotion_colors.get(k, "#95a5a6") for k in keys]

        # Định dạng biểu đồ
        bars = self.ax.bar(keys, values, color=colors, width=0.5)
        
        # Thiết lập nhãn và màu sắc text cho hài hòa dark mode
        self.ax.set_ylabel("Số lần", color="#ffffff", fontsize=8)
        self.ax.tick_params(axis='x', colors='#ffffff', labelsize=8)
        self.ax.tick_params(axis='y', colors='#ffffff', labelsize=8)
        
        # Ẩn các đường viền trục không cần thiết
        for spine in ['top', 'right', 'left', 'bottom']:
            self.ax.spines[spine].set_color('#444444')
            
        # Thêm giá trị số phía trên cột
        if filtered_data:
            self.ax.bar_label(bars, color='#ffffff', padding=3, fontsize=8)
            
        self.fig.tight_layout()
        self.canvas.draw()

    def toggle_camera(self):
        """Bật/tắt camera từ nút bấm."""
        # Dừng chế độ giả lập nếu đang chạy
        if self.is_simulating:
            self.toggle_simulation()

        if not self.is_camera_on:
            # Bắt đầu bật camera
            if self.camera_mgr.start():
                self.is_camera_on = True
                self.btn_camera.configure(text="Tắt Camera", fg_color="#e74c3c", hover_color="#c0392b")
                
                # Bắt đầu luồng xử lý AI nhận diện cảm xúc ngầm
                self.predict_thread_running = True
                self.prediction_thread = threading.Thread(target=self._prediction_worker, daemon=True)
                self.prediction_thread.start()
                
                # Bắt đầu vòng lặp cập nhật GUI
                self.update_gui_loop()
            else:
                self._set_robot_response("Không thể mở webcam. Vui lòng kiểm tra lại thiết bị hoặc bấm 'Chạy Giả Lập'!")
        else:
            # Tắt camera
            self.is_camera_on = False
            self.predict_thread_running = False
            
            # Làm rỗng hàng đợi để luồng dự đoán có thể dừng nhanh
            try:
                self.predict_queue.get_nowait()
            except queue.Empty:
                pass
                
            self.camera_mgr.release()
            self.btn_camera.configure(text="Bật Camera", fg_color="#2ecc71", hover_color="#27ae60")
            self.video_label.configure(text="CAMERA ĐANG TẮT\n\nNhấn 'Bật Camera' hoặc 'Chạy Giả Lập'", image="")
            
            with self.data_lock:
                self.current_emotion = "không rõ"
                self.current_confidence = 0.0
            self.update_ui_elements()

    def toggle_simulation(self):
        """Bật/tắt chế độ giả lập cảm xúc không cần camera."""
        if self.is_camera_on:
            self.toggle_camera()

        if not self.is_simulating:
            self.is_simulating = True
            self.btn_sim.configure(text="Dừng Giả Lập", fg_color="#e74c3c", hover_color="#c0392b")
            self._set_robot_response("Bắt đầu chế độ Giả lập. Đang hiển thị mô phỏng...")
            
            # Khởi động vòng lặp giả lập
            self.simulate_loop()
        else:
            self.is_simulating = False
            self.btn_sim.configure(text="Chạy Giả Lập", fg_color="#e67e22", hover_color="#d35400")
            self.video_label.configure(text="CAMERA ĐANG TẮT\n\nNhấn 'Bật Camera' hoặc 'Chạy Giả Lập'", image="")
            
            with self.data_lock:
                self.current_emotion = "không rõ"
                self.current_confidence = 0.0
            self.update_ui_elements()

    def simulate_loop(self):
        """Vòng lặp chế độ giả lập: Tự sinh cảm xúc và vẽ khuôn mặt robot động lên màn hình."""
        if not self.is_simulating:
            return

        # 1. Tự sinh ngẫu nhiên cảm xúc (bỏ "không rõ")
        possible_emotions = ["happy", "sad", "angry", "surprise", "fear", "disgust", "neutral"]
        sim_emotion = random.choice(possible_emotions)
        sim_confidence = round(random.uniform(0.65, 0.98), 2)

        # 2. Sinh câu thoại và phát âm thanh
        response_text = self.response_mgr.trigger_response(
            sim_emotion, 
            voice_enabled=self.voice_enabled.get()
        )

        # 3. Lưu kết quả và cộng số liệu
        with self.data_lock:
            self.current_emotion = sim_emotion
            self.current_confidence = sim_confidence
            self.current_response = response_text
            self.emotion_history[sim_emotion] += 1

        # 4. Vẽ một khuôn mặt robot đồ họa phản ánh cảm xúc lên màn hình video
        self._draw_simulated_face(sim_emotion)
        
        # 5. Cập nhật giao diện và vẽ lại biểu đồ
        self.update_ui_elements()

        # Tiếp tục tự sinh cảm xúc sau mỗi 4.0 giây
        self.root.after(4000, self.simulate_loop)

    def _draw_simulated_face(self, emotion):
        """Vẽ một khuôn mặt Vector đơn giản thể hiện cảm xúc lên màn hình giả lập."""
        width, height = 580, 435
        # Tạo ảnh nền xám đậm
        img_np = np.zeros((height, width, 3), dtype=np.uint8)
        img_np[:] = [30, 30, 30] # Màu #1e1e1e

        # Vẽ đầu Robot (Hình tròn lớn ở tâm)
        center_x, center_y = width // 2, height // 2 - 20
        cv2.circle(img_np, (center_x, center_y), 110, (100, 100, 100), -1)
        cv2.circle(img_np, (center_x, center_y), 110, (180, 180, 180), 4)

        # Lấy màu cảm xúc hiện tại
        color_hex = self.emotion_colors.get(emotion, "#95a5a6")
        color_bgr = tuple(int(color_hex.lstrip('#')[i:i+2], 16) for i in (4, 2, 0)) # OpenCV dùng BGR

        # Vẽ 2 Mắt (Vị trí x: center_x-40 và center_x+40, y: center_y-25)
        eye_y = center_y - 25
        left_eye_x = center_x - 40
        right_eye_x = center_x + 40
        
        # Vẽ mắt robot sáng theo màu cảm xúc
        cv2.circle(img_np, (left_eye_x, eye_y), 18, color_bgr, -1)
        cv2.circle(img_np, (right_eye_x, eye_y), 18, color_bgr, -1)
        
        # Vẽ tròng mắt đen nhỏ bên trong
        cv2.circle(img_np, (left_eye_x, eye_y), 6, (0, 0, 0), -1)
        cv2.circle(img_np, (right_eye_x, eye_y), 6, (0, 0, 0), -1)

        # Vẽ Miệng dựa theo cảm xúc
        mouth_y = center_y + 40
        if emotion == "happy":
            # Nụ cười (Hình cung hướng lên)
            axes = (35, 20)
            cv2.ellipse(img_np, (center_x, mouth_y - 10), axes, 0, 0, 180, color_bgr, 4)
        elif emotion == "sad" or emotion == "fear":
            # Mếu (Hình cung hướng xuống)
            axes = (35, 20)
            cv2.ellipse(img_np, (center_x, mouth_y + 10), axes, 0, 180, 360, color_bgr, 4)
        elif emotion == "angry":
            # Tức giận (Vạch thẳng ngang và vẽ thêm lông mày xếch)
            cv2.line(img_np, (center_x - 30, mouth_y), (center_x + 30, mouth_y), color_bgr, 4)
            # Lông mày tức giận
            cv2.line(img_np, (left_eye_x - 20, eye_y - 25), (left_eye_x + 20, eye_y - 15), color_bgr, 3)
            cv2.line(img_np, (right_eye_x + 20, eye_y - 25), (right_eye_x - 20, eye_y - 15), color_bgr, 3)
        elif emotion == "surprise":
            # Ngạc nhiên (Hình tròn to ở miệng)
            cv2.circle(img_np, (center_x, mouth_y), 18, color_bgr, 4)
        else:
            # Bình thường (Neutral / Disgust) - Vạch thẳng ngang
            cv2.line(img_np, (center_x - 30, mouth_y), (center_x + 30, mouth_y), color_bgr, 4)

        # Thêm khung thông báo chế độ Giả Lập
        cv2.putText(
            img_np, "DEMO MODE: SIMULATION RUNNING", (20, 35), 
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 126, 34), 2
        )
        cv2.putText(
            img_np, f"Simulating: {emotion.upper()} ({sim_confidence*100:.0f}%)", (20, 410), 
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
        )

        # Hiển thị lên màn hình GUI
        frame_rgb = cv2.cvtColor(img_np, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        img_tk = ImageTk.PhotoImage(image=img)
        self.video_label.configure(image=img_tk, text="")
        self.video_label.image = img_tk

    def reset_statistics(self):
        """Khởi tạo lại toàn bộ số liệu thống kê cảm xúc."""
        for key in self.emotion_history:
            self.emotion_history[key] = 0
        self._render_chart()

    def _prediction_worker(self):
        """Luồng chạy nền xử lý tác vụ nhận diện cảm xúc nặng (FER)."""
        print("Luồng nhận diện cảm xúc bắt đầu...")
        
        last_prediction_time = 0
        prediction_interval = 0.4  # Thực hiện nhận diện mỗi 0.4 giây để giảm tải cho CPU

        while self.predict_thread_running:
            try:
                # Lấy frame từ Queue (không chặn để có thể ngắt luồng nhanh)
                frame = self.predict_queue.get(timeout=0.5)
                if frame is None:
                    break
                
                current_time = time.time()
                # Kiểm tra khoảng thời gian giữa các lần dự đoán
                if current_time - last_prediction_time >= prediction_interval:
                    last_prediction_time = current_time
                    
                    # Gọi mô hình nhận dạng cảm xúc
                    emotion, confidence, _ = self.detector.analyze_emotion(frame)
                    
                    if emotion:
                        # Kích hoạt âm thanh & chữ phản hồi
                        response_text = self.response_mgr.trigger_response(
                            emotion, 
                            voice_enabled=self.voice_enabled.get()
                        )
                        
                        # Cập nhật kết quả phân tích (đồng bộ an toàn)
                        with self.data_lock:
                            self.current_emotion = emotion
                            self.current_confidence = confidence
                            self.current_response = response_text
                            
                            # Cộng điểm thống kê
                            # Chỉ cộng nếu độ tin cậy tương đối cao để tránh nhận diện sai
                            if confidence > 0.4:
                                self.emotion_history[emotion] += 1
                                
                    self.predict_queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Lỗi trong luồng dự đoán: {e}")
                
        print("Luồng nhận diện cảm xúc kết thúc.")

    def update_gui_loop(self):
        """Cập nhật frame từ camera và vẽ khung khuôn mặt lên giao diện với tần suất 30 FPS."""
        if not self.is_camera_on:
            return

        ret, frame_bgr, frame_rgb = self.camera_mgr.get_frame()
        if ret:
            # 1. Phát hiện khuôn mặt nhanh bằng Haar Cascade trên luồng chính
            faces = self.detector.detect_faces(frame_bgr)
            
            # Vẽ các hộp nhận diện khuôn mặt
            for (x, y, w, h) in faces:
                # Vẽ khung trên frame_rgb (vì hiển thị lên GUI)
                # Màu khung tương ứng với cảm xúc hiện tại
                with self.data_lock:
                    color_hex = self.emotion_colors.get(self.current_emotion, "#00ff00")
                # Chuyển Hex color sang RGB tuple
                color_rgb = tuple(int(color_hex.lstrip('#')[i:i+2], 16) for i in (0, 2, 4))
                
                cv2.rectangle(frame_rgb, (x, y), (x + w, y + h), color_rgb, 2)
                
                # Ghi tên cảm xúc lên đầu hộp khuôn mặt
                with self.data_lock:
                    emotion_text = f"{self.current_emotion.upper()} ({self.current_confidence*100:.0f}%)"
                cv2.putText(
                    frame_rgb, emotion_text, (x, y - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_rgb, 2
                )

            # 2. Hiển thị hình ảnh lên Label của Tkinter
            img = Image.fromarray(frame_rgb)
            img_tk = ImageTk.PhotoImage(image=img)
            self.video_label.configure(image=img_tk, text="")
            self.video_label.image = img_tk

            # 3. Đưa frame vào Queue để luồng nền xử lý nhận diện cảm xúc
            # Nếu queue đã đầy (luồng xử lý chưa làm xong), ta lấy frame cũ ra để bỏ frame mới vào (đảm bảo không bị delay)
            if self.predict_queue.full():
                try:
                    self.predict_queue.get_nowait()
                except queue.Empty:
                    pass
            
            try:
                # Chỉ đưa frame gốc (không vẽ hình vuông) để thuật toán nhận diện cảm xúc chính xác
                self.predict_queue.put_nowait(frame_bgr)
            except queue.Full:
                pass

        # 4. Cập nhật các chỉ số văn bản và biểu đồ trên UI
        self.update_ui_elements()

        # Tiếp tục vòng lặp sau 30ms (~33 FPS)
        self.root.after(30, self.update_gui_loop)

    def update_ui_elements(self):
        """Cập nhật các nhãn trạng thái cảm xúc và vẽ lại biểu đồ cột."""
        with self.data_lock:
            emotion = self.current_emotion
            confidence = self.current_confidence
            response = self.current_response

        # Cập nhật Text
        self.lbl_emotion.configure(
            text=f"Cảm xúc: {emotion.upper()}",
            text_color=self.emotion_colors.get(emotion, "#95a5a6")
        )
        self.lbl_confidence.configure(text=f"Độ tin cậy: {confidence*100:.1f}%")
        self._set_robot_response(response)
        
        # Vẽ lại biểu đồ thống kê
        self._render_chart()

    def run(self):
        """Khởi chạy vòng lặp sự kiện chính của giao diện Tkinter."""
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.mainloop()

    def on_close(self):
        """Xử lý dọn dẹp tài nguyên khi tắt ứng dụng."""
        print("Đang đóng ứng dụng...")
        self.is_camera_on = False
        self.is_simulating = False
        self.predict_thread_running = False
        
        # Giải phóng hàng đợi dự đoán
        try:
            self.predict_queue.put(None)
        except Exception:
            pass
            
        if self.prediction_thread and self.prediction_thread.is_alive():
            self.prediction_thread.join(timeout=1.0)
            
        self.camera_mgr.release()
        self.response_mgr.clean_up()
        
        self.root.destroy()
        print("Đã đóng hoàn toàn ứng dụng.")
