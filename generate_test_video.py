import os

import cv2


DEFAULT_IMAGE = os.path.join("test_images", "wechat_test.png")
DEFAULT_OUTPUT = os.path.join("test_videos", "wechat_test_video.mp4")


def generate_test_video(image_path: str = DEFAULT_IMAGE, output_path: str = DEFAULT_OUTPUT) -> bool:
    """根据项目测试图片生成一个短测试视频，便于验证视频关键点识别功能。"""

    image = cv2.imread(image_path)
    if image is None:
        print(f"错误：无法读取测试图片：{image_path}")
        return False

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    height, width = image.shape[:2]
    fps = 10
    total_frames = 30
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        print(f"错误：无法创建测试视频：{output_path}")
        return False

    for frame_index in range(total_frames):
        frame = image.copy()
        cv2.putText(
            frame,
            f"Frame {frame_index + 1:02d}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        writer.write(frame)

    writer.release()
    print(f"测试视频已生成：{output_path}")
    return True


if __name__ == "__main__":
    if not generate_test_video():
        raise SystemExit(1)
