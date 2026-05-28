import os
import urllib.request

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
MODEL_PATH = "models/pose_landmarker_full.task"

def download():
    os.makedirs("models", exist_ok=True)
    if os.path.exists(MODEL_PATH):
        size = os.path.getsize(MODEL_PATH) / 1024 / 1024
        print(f"模型已存在: {MODEL_PATH} ({size:.1f} MB)")
        return
    print("正在下载模型文件 (约 9.4 MB)...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    size = os.path.getsize(MODEL_PATH) / 1024 / 1024
    print(f"下载完成 ({size:.1f} MB)")

if __name__ == "__main__":
    download()
