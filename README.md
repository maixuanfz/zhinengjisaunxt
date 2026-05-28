# 图片/视频人体主要关节点识别系统 v1.0.1

## 项目简介
基于 Python、OpenCV 和 MediaPipe Tasks 的人体姿态估计工具。程序支持上传/指定 1 张本地图片或 1 个本地视频文件，对图片或视频帧中的人物进行主要关节点识别，并将识别到的关节点和人体骨架绘制到结果图或结果视频中。

## 功能特性

- 支持 1 张本地图片作为输入
- 支持 1 个本地视频文件作为输入
- 使用 MediaPipe Tasks PoseLandmarker 进行人体姿态估计
- 输出鼻子、肩、肘、腕、髋、膝、踝等主要关节点坐标
- 在原图副本或视频帧上绘制人体骨架、主要关节点和编号
- 当测试图片为火柴人且 MediaPipe 无法识别真实人体时，程序会启用轮廓兜底估计，仍可绘制主要关节点
- 支持将处理结果保存到 `result/output.jpg` 或指定路径
- 支持将处理结果视频保存到 `result/output_video.mp4` 或指定路径
- 可选使用 `--show` 弹窗显示图片或视频处理结果

## 环境要求

- Python 3.8+
- 依赖库见 `requirements.txt`

## 安装依赖

```bash
pip install -r requirements.txt
```

首次运行时，程序会自动下载 MediaPipe 姿态估计模型到 `models/pose_landmarker_full.task`。如果自动下载失败，可手动执行：

```bash
python download_model.py
```

## 使用方法

```bash
# app1.0.0：处理图片，默认使用 test_images/wechat_test.png
python app1.0.0.py

# app1.0.0：处理指定图片
python app1.0.0.py -i test_images/wechat_test.png -o result/wechat_result.jpg

# app1.0.0：处理图片后弹窗显示结果
python app1.0.0.py -i test_images/wechat_test.png -o result/wechat_result.jpg --show

# 根据测试图片生成一个短测试视频
python generate_test_video.py

# app1.0.1：处理指定视频并导出结果视频
python app1.0.1.py -i test_videos/wechat_test_video.mp4 -o result/wechat_video_result.mp4

# app1.0.1：处理视频时实时显示结果，按 q 可退出
python app1.0.1.py -i test_videos/wechat_test_video.mp4 -o result/wechat_video_result.mp4 --show
```

## 程序文件说明

- `app1.0.0.py`：图片人体主要关节点识别程序；
- `app1.0.1.py`：视频人体主要关节点识别程序；
- `pose_utils.py`：图片和视频共用的模型下载、姿态识别、关节点绘制工具代码；
- `generate_test_video.py`：根据测试图片生成测试视频。

## 输出说明

- 控制台输出检测到的主要关节点坐标和可见度；
- 结果图片中绘制人体骨架；
- 主要关节点以红色圆点标记，并显示关节点名称；
- 输出结果默认保存到 `result/output.jpg`。
- 视频模式会逐帧处理并导出带关键点叠加效果的结果视频。

## 版本管理要求对应关系

- `master` 分支：保存稳定版本；
- `feature/video-pose` 分支：开发视频关键点识别功能；
- 基础文件：`README.md`、`requirements.txt`、`app1.0.0.py`、`app1.0.1.py`、`pose_utils.py`、`test_images/wechat_test.png`；
- 图片稳定版本标签：`v1.0.0`；
- 视频稳定版本标签：`v1.0.1`。
