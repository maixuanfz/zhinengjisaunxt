# 图片人体主要关节点识别系统 v1.0.0

## 项目简介
基于 Python、OpenCV 和 MediaPipe Tasks 的人体姿态估计工具。程序支持上传/指定 1 张本地图片，对图片中的人物进行主要关节点识别，并将识别到的关节点和人体骨架绘制到结果图中，最后保存或导出处理结果。

## 功能特性

- 支持 1 张本地图片作为输入
- 使用 MediaPipe Tasks PoseLandmarker 进行人体姿态估计
- 输出鼻子、肩、肘、腕、髋、膝、踝等主要关节点坐标
- 在原图副本上绘制人体骨架、主要关节点和中文标签
- 当测试图片为火柴人且 MediaPipe 无法识别真实人体时，程序会启用轮廓兜底估计，仍可绘制主要关节点
- 支持将处理结果保存到 `result/output.jpg` 或指定路径
- 可选使用 `--show` 弹窗显示处理结果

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
# 使用默认测试图片 test_images/wechat_test.png
python app.py

# 处理指定图片
python app.py -i test_images/wechat_test.png -o result/wechat_result.jpg

# 处理后弹窗显示结果
python app.py -i test_images/wechat_test.png -o result/wechat_result.jpg --show
```

## 输出说明

- 控制台输出检测到的主要关节点坐标和可见度；
- 结果图片中绘制人体骨架；
- 主要关节点以红色圆点标记，并显示关节点名称；
- 输出结果默认保存到 `result/output.jpg`。

## 版本管理要求对应关系

- `master` 分支：完成初始工程搭建和稳定功能实现；
- 基础文件：`README.md`、`requirements.txt`、`app.py`、`test_images/wechat_test.png`；
- 稳定版本标签：`v1.0.0`。
