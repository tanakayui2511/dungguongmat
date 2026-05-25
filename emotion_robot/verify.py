import os
import sys

print("Hệ thống: Bắt đầu kiểm tra môi trường và thư viện...")

try:
    import cv2
    print(" [OK] OpenCV đã được cài đặt thành công. Phiên bản:", cv2.__version__)
    
    # Thử tải Haar Cascade
    cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    if os.path.exists(cascade_path):
        print(f" [OK] Haar Cascade XML tồn tại tại: {cascade_path}")
    else:
        print(" [LỖI] Không tìm thấy file XML của Haar Cascade!")
except ImportError:
    print(" [LỖI] Không tìm thấy thư viện OpenCV (opencv-python)!")

try:
    from fer.fer import FER
    print(" [OK] Thư viện FER đã được cài đặt thành công.")
    # Thử khởi tạo FER
    detector = FER(mtcnn=False)
    print(" [OK] Khởi tạo mô hình FER thành công.")
except ImportError as e:
    print(f" [LỖI] Không tìm thấy thư viện FER hoặc TensorFlow! Chi tiết: {e}")
except Exception as e:
    print(f" [LỖI] Lỗi khi khởi tạo FER: {e}")

try:
    import pyttsx3
    print(" [OK] Thư viện pyttsx3 đã được cài đặt thành công.")
    # Thử khởi tạo âm thanh
    engine = pyttsx3.init()
    print(" [OK] Khởi tạo công cụ TTS (pyttsx3) thành công.")
    voices = engine.getProperty('voices')
    print(f"       Tìm thấy {len(voices)} giọng nói hệ thống.")
except ImportError:
    print(" [LỖI] Không tìm thấy thư viện pyttsx3!")
except Exception as e:
    print(f" [LỖI] Lỗi khi khởi tạo pyttsx3: {e}")

try:
    import customtkinter as ctk
    print(" [OK] Thư viện customtkinter đã được cài đặt thành công. Phiên bản:", ctk.__version__)
except ImportError:
    print(" [LỖI] Không tìm thấy thư viện customtkinter!")

try:
    import matplotlib
    import matplotlib.pyplot as plt
    print(" [OK] Thư viện matplotlib đã được cài đặt thành công. Phiên bản:", matplotlib.__version__)
except ImportError:
    print(" [LỖI] Không tìm thấy thư viện matplotlib!")

try:
    import pandas as pd
    print(" [OK] Thư viện pandas đã được cài đặt thành công. Phiên bản:", pd.__version__)
except ImportError:
    print(" [LỖI] Không tìm thấy thư viện pandas!")

print("Hệ thống: Kiểm tra hoàn tất.")
