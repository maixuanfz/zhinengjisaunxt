import argparse
import os
import urllib.request
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode

os.environ["GLOG_minloglevel"] = "2"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

MODEL_PATH = "models/pose_landmarker_full.task"

POSE_LANDMARK_NAMES = {
    0: "鼻子", 1: "左眼内", 2: "左眼", 3: "左眼外",
    4: "右眼内", 5: "右眼", 6: "右眼外", 7: "左耳",
    8: "右耳", 9: "嘴左", 10: "嘴右",
    11: "左肩", 12: "右肩", 13: "左肘", 14: "右肘",
    15: "左腕", 16: "右腕", 17: "左小指",
    18: "右小指", 19: "左食指", 20: "右食指",
    21: "左拇指", 22: "右拇指",
    23: "左髋", 24: "右髋", 25: "左膝", 26: "右膝",
    27: "左踝", 28: "右踝", 29: "左跟",
    30: "右跟", 31: "左足尖", 32: "右足尖"
}

CONNECTIONS = vision.PoseLandmarksConnections.POSE_LANDMARKS

def get_test_image():
    os.makedirs("test_images", exist_ok=True)
    path = "test_images/test.jpg"
    url = "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/lena.jpg"
    try:
        urllib.request.urlretrieve(url, path)
        img = cv2.imread(path)
        if img is not None:
            print(f"已下载测试图片: {img.shape[1]}x{img.shape[0]}")
            return img
    except:
        pass
    img = np.ones((400, 300, 3), dtype=np.uint8) * 200
    print("生成简单测试图片")
    return img

def detect_pose(image):
    options = PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.5)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    with PoseLandmarker.create_from_options(options) as landmarker:
        result = landmarker.detect(mp_image)
    return result

def draw_landmarks(image, result):
    annotated = image.copy()
    if result.pose_landmarks:
        for pose_landmarks in result.pose_landmarks:
            vision.drawing_utils.draw_landmarks(
                annotated, pose_landmarks, CONNECTIONS,
                landmark_drawing_spec=vision.drawing_utils.DrawingSpec(
                    color=(0, 0, 255), thickness=2, circle_radius=3),
                connection_drawing_spec=vision.drawing_utils.DrawingSpec(
                    color=(0, 255, 0), thickness=2))
            h, w, _ = image.shape
            for lm in pose_landmarks:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(annotated, (cx, cy), 4, (0, 0, 255), -1)
    return annotated

def print_keypoints(result, image_shape):
    if not result.pose_landmarks:
        print("未检测到人体")
        return
    h, w, _ = image_shape
    for idx, pose_landmarks in enumerate(result.pose_landmarks):
        print(f"检测到第 {idx+1} 个人体，共 {len(pose_landmarks)} 个关键点")
        for i, lm in enumerate(pose_landmarks):
            cx, cy = int(lm.x * w), int(lm.y * h)
            name = POSE_LANDMARK_NAMES.get(i, f"关键点{i}")
            print(f"  {name}: ({cx}, {cy})  visibility={lm.visibility:.2f}")

def process_image(input_path, output_path):
    image = cv2.imread(input_path)
    if image is None:
        print(f"错误：无法读取图片 {input_path}")
        return False
    print(f"读取图片: {input_path} ({image.shape[1]}x{image.shape[0]})")
    result = detect_pose(image)
    print_keypoints(result, image.shape)
    annotated = draw_landmarks(image, result)
    cv2.imwrite(output_path, annotated)
    print(f"结果已保存: {output_path}")
    try:
        cv2.imshow("人体关键点识别", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except:
        pass
    return True

def main():
    parser = argparse.ArgumentParser(description="图片人体关键点识别系统 v1.0.0")
    parser.add_argument("--input", "-i", help="输入图片路径")
    parser.add_argument("--output", "-o", help="输出图片路径（默认 result/output.jpg）")
    args = parser.parse_args()
    if not os.path.exists(MODEL_PATH):
        print(f"错误：模型文件不存在，请运行 download_model.py")
        return
    output_path = args.output or "result/output.jpg"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    if args.input:
        process_image(args.input, output_path)
    else:
        print("未指定输入图片，下载测试图片...")
        img = get_test_image()
        test_path = "test_images/test.jpg"
        cv2.imwrite(test_path, img)
        process_image(test_path, output_path)

if __name__ == "__main__":
    main()
