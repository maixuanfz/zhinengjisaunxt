import argparse
import os
import urllib.request
from dataclasses import dataclass
from typing import Iterable, List

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode


# MediaPipe Pose 共 33 个关键点。这里保留课堂实验中常用的主要关键点名称。
POSE_LANDMARK_NAMES = {
    0: "鼻子",
    11: "左肩",
    12: "右肩",
    13: "左肘",
    14: "右肘",
    15: "左腕",
    16: "右腕",
    23: "左髋",
    24: "右髋",
    25: "左膝",
    26: "右膝",
    27: "左踝",
    28: "右踝",
}

MAIN_LANDMARK_IDS = list(POSE_LANDMARK_NAMES.keys())
MAIN_CONNECTIONS = [
    (0, 11),
    (0, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (11, 23),
    (12, 24),
    (23, 24),
    (23, 25),
    (25, 27),
    (24, 26),
    (26, 28),
]
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
MODEL_PATH = os.path.join("models", "pose_landmarker_full.task")


@dataclass
class Keypoint:
    """保存单个关键点的像素坐标与置信信息。"""

    index: int
    name: str
    x: int
    y: int
    visibility: float


def default_input_path() -> str:
    """优先使用用户最新提供的微信测试图片。"""

    wechat_image = os.path.join("test_images", "wechat_test.png")
    if os.path.exists(wechat_image):
        return wechat_image

    stickman = os.path.join("test_images", "stickman.png")
    if os.path.exists(stickman):
        return stickman

    return os.path.join("test_images", "lena.jpg")


def ensure_model() -> bool:
    """确保 MediaPipe Tasks 姿态估计模型文件可用。"""

    if os.path.exists(MODEL_PATH):
        return True

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    print("未找到姿态估计模型，正在自动下载...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print(f"模型已下载：{MODEL_PATH}")
        return True
    except Exception as exc:
        print(f"错误：模型下载失败：{exc}")
        print("请检查网络后重试，或手动运行：python download_model.py")
        return False


def create_pose_landmarker():
    """创建 MediaPipe Tasks PoseLandmarker 实例。"""

    options = PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.3,
    )
    return PoseLandmarker.create_from_options(options)


def detect_pose(image, landmarker):
    """使用 MediaPipe Tasks PoseLandmarker 对单帧图像进行人体姿态估计。"""

    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
    return landmarker.detect(mp_image)


def collect_main_keypoints(result, image_shape) -> List[Keypoint]:
    """提取主要人体关节点，并转换为图片像素坐标。"""

    if not result.pose_landmarks:
        return []

    height, width = image_shape[:2]
    pose_landmarks = result.pose_landmarks[0]
    keypoints: List[Keypoint] = []
    for idx in MAIN_LANDMARK_IDS:
        landmark = pose_landmarks[idx]
        keypoints.append(
            Keypoint(
                index=idx,
                name=POSE_LANDMARK_NAMES[idx],
                x=int(landmark.x * width),
                y=int(landmark.y * height),
                visibility=float(landmark.visibility),
            )
        )
    return keypoints


def estimate_stick_figure_keypoints(image) -> List[Keypoint]:
    """当 MediaPipe 无法识别火柴人时，根据前景轮廓估计主要关节点。"""

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # 对白底黑线火柴人、透明底转白底截图等常见测试图进行前景分割。
    _, dark_mask = cv2.threshold(blurred, 245, 255, cv2.THRESH_BINARY_INV)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []

    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    if area < 20:
        return []

    x, y, w, h = cv2.boundingRect(contour)
    if w <= 0 or h <= 0:
        return []

    # 使用人体常见比例估计主要关节点，适合火柴人测试图兜底展示。
    ratios = {
        0: (0.50, 0.08),
        11: (0.38, 0.28),
        12: (0.62, 0.28),
        13: (0.25, 0.43),
        14: (0.75, 0.43),
        15: (0.12, 0.58),
        16: (0.88, 0.58),
        23: (0.43, 0.56),
        24: (0.57, 0.56),
        25: (0.35, 0.76),
        26: (0.65, 0.76),
        27: (0.28, 0.96),
        28: (0.72, 0.96),
    }

    keypoints: List[Keypoint] = []
    for idx in MAIN_LANDMARK_IDS:
        rx, ry = ratios[idx]
        keypoints.append(
            Keypoint(
                index=idx,
                name=POSE_LANDMARK_NAMES[idx],
                x=int(x + rx * w),
                y=int(y + ry * h),
                visibility=1.0,
            )
        )
    print("MediaPipe 未检测到真实人体，已启用火柴人轮廓兜底关节点估计。")
    return keypoints


def draw_landmarks(image, result, keypoints: Iterable[Keypoint]):
    """在图片上绘制人体骨架、主要关节点和文字标签。"""

    annotated = image.copy()
    height, width = image.shape[:2]
    keypoint_list = list(keypoints)
    keypoint_map = {point.index: point for point in keypoint_list}

    if result.pose_landmarks:
        pose_landmarks = result.pose_landmarks[0]

        for connection in vision.PoseLandmarksConnections.POSE_LANDMARKS:
            start = pose_landmarks[connection.start]
            end = pose_landmarks[connection.end]
            start_xy = (int(start.x * width), int(start.y * height))
            end_xy = (int(end.x * width), int(end.y * height))
            cv2.line(annotated, start_xy, end_xy, (0, 255, 0), 2)

    if keypoint_list:
        for start_id, end_id in MAIN_CONNECTIONS:
            start = keypoint_map.get(start_id)
            end = keypoint_map.get(end_id)
            if start and end:
                cv2.line(annotated, (start.x, start.y), (end.x, end.y), (0, 255, 255), 3)

        for point in keypoint_list:
            cv2.circle(annotated, (point.x, point.y), 6, (0, 0, 255), -1)
            cv2.putText(
                annotated,
                str(point.index),
                (point.x + 6, point.y - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 0, 0),
                1,
                cv2.LINE_AA,
            )

    if not keypoint_list:
        cv2.putText(
            annotated,
            "No pose detected",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    return annotated


def print_keypoints(keypoints: List[Keypoint]) -> None:
    """在控制台输出主要关节点信息。"""

    if not keypoints:
        print("未检测到人体关键点，请更换包含完整人体的图片后重试。")
        return

    print(f"检测到人体，输出 {len(keypoints)} 个主要关节点：")
    for point in keypoints:
        print(
            f"  {point.index:02d} {point.name}: "
            f"({point.x}, {point.y}), visibility={point.visibility:.2f}"
        )


def annotate_pose_frame(image, landmarker, use_fallback: bool = True):
    """对单帧图像进行关节点识别并返回绘制后的结果帧。"""

    result = detect_pose(image, landmarker)
    keypoints = collect_main_keypoints(result, image.shape)
    if not keypoints and use_fallback:
        keypoints = estimate_stick_figure_keypoints(image)
    annotated = draw_landmarks(image, result, keypoints)
    return annotated, keypoints


def process_image(input_path: str, output_path: str, show: bool = False) -> bool:
    """读取图片、识别人体关节点、绘制结果并保存。"""

    image = cv2.imread(input_path)
    if image is None:
        print(f"错误：无法读取图片：{input_path}")
        return False

    print(f"读取图片：{input_path}，尺寸：{image.shape[1]}x{image.shape[0]}")
    if not ensure_model():
        return False

    with create_pose_landmarker() as landmarker:
        annotated, keypoints = annotate_pose_frame(image, landmarker)
    print_keypoints(keypoints)

    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    if not cv2.imwrite(output_path, annotated):
        print(f"错误：结果图片保存失败：{output_path}")
        return False

    print(f"结果图片已保存：{output_path}")

    if show:
        cv2.imshow("人体主要关节点识别结果", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return True


def process_video(input_path: str, output_path: str, show: bool = False) -> bool:
    """读取视频、逐帧识别人体主要关节点、叠加绘制并导出结果视频。"""

    if not ensure_model():
        return False

    capture = cv2.VideoCapture(input_path)
    if not capture.isOpened():
        print(f"错误：无法读取视频：{input_path}")
        return False

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0:
        fps = 25.0

    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        capture.release()
        print(f"错误：无法创建结果视频：{output_path}")
        return False

    print(
        f"读取视频：{input_path}，尺寸：{width}x{height}，"
        f"帧率：{fps:.2f}，总帧数：{frame_count}"
    )

    processed = 0
    detected_frames = 0
    with create_pose_landmarker() as landmarker:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            annotated, keypoints = annotate_pose_frame(frame, landmarker, use_fallback=False)
            if keypoints:
                detected_frames += 1
            writer.write(annotated)

            processed += 1
            if processed % 30 == 0 or processed == frame_count:
                print(f"已处理 {processed}/{frame_count if frame_count else '?'} 帧")

            if show:
                cv2.imshow("视频人体主要关节点识别结果", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    capture.release()
    writer.release()
    if show:
        cv2.destroyAllWindows()

    print(f"视频处理完成：共处理 {processed} 帧，其中 {detected_frames} 帧检测到人体关键点。")
    print(f"结果视频已保存：{output_path}")
    return processed > 0


def main() -> None:
    parser = argparse.ArgumentParser(description="图片/视频人体主要关节点识别系统")
    parser.add_argument(
        "--video",
        action="store_true",
        help="启用视频处理模式：逐帧识别关键点并输出结果视频",
    )
    parser.add_argument(
        "--input",
        "-i",
        default=default_input_path(),
        help="输入图片或视频路径，图片模式默认优先使用 test_images/wechat_test.png",
    )
    parser.add_argument(
        "--output",
        "-o",
        help="输出结果路径，图片默认 result/output.jpg，视频默认 result/output_video.mp4",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="处理完成后弹窗显示结果图片",
    )
    args = parser.parse_args()

    if args.video:
        output = args.output or os.path.join("result", "output_video.mp4")
        success = process_video(args.input, output, args.show)
    else:
        output = args.output or os.path.join("result", "output.jpg")
        success = process_image(args.input, output, args.show)
    if not success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
