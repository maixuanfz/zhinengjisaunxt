import argparse
import os

import cv2

from pose_utils import annotate_pose_frame, create_pose_landmarker, default_image_path, ensure_model, print_keypoints


def process_image(input_path: str, output_path: str, show: bool = False) -> bool:
    """app1.0.0：读取图片、识别人体主要关节点、绘制结果并保存。"""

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
        cv2.imshow("app1.0.0 图片人体主要关节点识别结果", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="app1.0.0：图片人体主要关节点识别")
    parser.add_argument(
        "--input",
        "-i",
        default=default_image_path(),
        help="输入图片路径，默认优先使用 test_images/wechat_test.png",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=os.path.join("result", "output.jpg"),
        help="输出结果图片路径，默认 result/output.jpg",
    )
    parser.add_argument("--show", action="store_true", help="处理完成后弹窗显示结果图片")
    args = parser.parse_args()

    if not process_image(args.input, args.output, args.show):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
