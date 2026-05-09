import argparse

from ultralytics import YOLO

# 这一句用于点进去修改导出源码，没有实际作用，修改完之后可以删掉
from ultralytics.engine.exporter import Exporter

def parse_imgsz(imgsz):
    # 解析输入参数
    if isinstance(imgsz, str):
        if "," in imgsz:
            h, w = imgsz.split(",")
            return [int(h), int(w)]
        return int(imgsz)
    if isinstance(imgsz, int):
        return imgsz
    raise ValueError(f"Invalid imgsz format: {imgsz}")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Export a trained Ultralytics model with a standalone CLI.",
        epilog=(
            "Examples:\n"
            "  python export.py --weights runs/detect/train5/weights/best.pt\n"
            "  python export.py --weights runs/detect/train5/weights/best.pt --format onnx --batch 4 --imgsz 1088,640\n"
            "  python export.py --weights runs/detect/train5/weights/best.pt --dynamic"
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--weights",
        "-W",
        type=str,
        required=True,
        help="Path to the trained weights file, for example best.pt.",
    )
    parser.add_argument(
        "--format",
        "-F",
        type=str,
        default="onnx",
        help="Export format, for example onnx, engine, openvino.",
    )
    parser.add_argument(
        "--batch",
        "-B",
        type=int,
        default=1,
        help="Batch size used during export.",
    )
    parser.add_argument(
        "--dynamic",
        action="store_true",
        default=False,
        help="Enable dynamic batch axis during export.",
    )
    parser.add_argument(
        "--imgsz",
        type=parse_imgsz,
        default=(1088, 1920),
        help="Input image size. Use a single value like 640 or h,w like 1088,640.",
    )
    return parser


def parse_args():
    return build_parser().parse_args()


def export_model(weights, fmt, batch, dynamic, imgsz):
    model = YOLO(model=weights)
    model.export(format=fmt, dynamic=dynamic, batch=batch, imgsz=imgsz)


def main():
    args = parse_args()
    export_model(
        weights=args.weights,
        fmt=args.format,
        batch=args.batch,
        dynamic=args.dynamic,
        imgsz=args.imgsz,
    )


if __name__ == "__main__":
    main()
