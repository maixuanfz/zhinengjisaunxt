# 图片人体关键点识别系统 v1.0.0

## 项目简介
基于 MediaPipe 的人体姿态估计工具，支持对图片中的人物进行 33 个人体关键点检测，并将结果绘制并保存。

## 功能特性
- 单张图片人体关键点识别（33 个关键点）
- 关键点与骨架连线绘制
- 结果图片保存导出
- 支持命令行参数指定输入图片

## 环境要求
- Python 3.8+
- 依赖库见 `requirements.txt`

## 安装依赖
```bash
pip install -r requirements.txt
python download_model.py
```

## 使用方法
```bash
# 使用默认测试图片
python app.py

# 处理指定图片
python app.py -i your_image.jpg -o result.jpg
```

## 输出说明
- 控制台输出检测到的人数及关键点坐标
- 生成的结果图片中绘制了关键点（红色圆点）和骨架连线（绿色线条）
