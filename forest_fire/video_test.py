from ultralytics import YOLO

def stable_video_tracking():
    # 1. 加载模型
    model_path = "/home/zyh/forest_fire/runs/detect/runs/detect/v11_merged_run/weights/best.pt"
    model = YOLO(model_path)

    video_path = "test_forest_video.mp4"

    print("🚀 启动检测...")

    # 2. track（追踪）模式
    results = model.track(
        source=video_path,
        conf=0.25,          # 置信度：0.30 
        iou=0.30,           # 交并比 NMS：大幅调低到 0.30！强行将靠在一起的碎框合并成一个大框
        tracker="botsort.yaml", # 开启追踪器
        save=True,          # 交给 YOLO 自动画框并保存
        show=False,
        stream=True,     
    )

    # 3. 触发执行进度
    for r in results:
        pass

    print("\n✅检测处理完成！")
    print("👉  ./runs/detect/track/test_forest_video.mp4")

if __name__ == '__main__':
    stable_video_tracking()