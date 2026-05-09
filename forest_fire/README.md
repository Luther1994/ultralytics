# 🌲 森林火源检测 (基于 YOLOv11)

## 1. 环境准备
请确保你的电脑上已经安装了 Python (建议 3.8 - 3.11 版本)。
打开终端（Windows 系统的 CMD/PowerShell，或 Mac/Linux 的 Terminal），运行以下命令安装必需的依赖库：

pip install ultralytics 

## 2. 文件结构说明
为了确保代码正常运行，请解压后保持以下文件在 **同一个文件夹** 内：
├── best.pt                   # 训练好的 YOLOv11 模型权重
├── video_test.py             # 视频检测执行脚本
├── test_forest_video.mp4     # 用于测试的森林火灾视频  可以更换为任意需要测试的视频
└── 使用说明.txt              # 本文档

## 3. 文件运行
在文件video_test.py中
将 model_path 改为存放best.pt的路径
将 video_path 改为存放视频的路径

## 4. 如何运行
1. 打开终端或命令行。
2. 使用 `cd` 命令进入到当前这个文件夹的路径下。
3. 运行以下命令开启检测：
   python video_test.py

## 5. 查看结果
由于开启了后台静默处理，运行时终端可能不会弹出视频窗口。
当终端提示“✅ 稳定版检测处理完成！”后，请前往当前目录下自动生成的 `runs/detect/track` 文件夹中，即可找到最终输出视频