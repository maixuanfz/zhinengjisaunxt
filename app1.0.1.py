import argparse
import os

import cv2

from pose_utils import annotate_pose_frame, create_pose_landmarker, ensure_model


def process_video(input_path: str, output_path: str, show: bool = False) -> bool:
    """app1.0.1：读取视频、逐帧识别人体主要关节点、绘制并导出结果视频。"""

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
                cv2.imshow("app1.0.1 视频人体主要关节点识别结果", annotated)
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
    parser = argparse.ArgumentParser(description="app1.0.1：视频人体主要关节点识别")
    parser.add_argument("--input", "-i", required=True, help="输入视频路径")
    parser.add_argument(
        "--output",
        "-o",
        default=os.path.join("result", "output_video.mp4"),
        help="输出结果视频路径，默认 result/output_video.mp4",
    )
    parser.add_argument("--show", action="store_true", help="处理视频时实时显示结果，按 q 退出")
    args = parser.parse_args()

    if not process_video(args.input, args.output, args.show):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
