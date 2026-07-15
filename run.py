import argparse
from ultralytics import YOLO

TASK_CHOICES = ("detect", "segment", "classify", "pose", "obb")


def parse_imgsz(imgsz):
    if isinstance(imgsz, str):  # 确保输入是字符串
        if "," in imgsz:  # 如果是逗号分隔的格式
            h, w = imgsz.split(",")
            return [int(h), int(w)]
        else:  # 如果是单个整数的字符串
            return int(imgsz)
    elif isinstance(imgsz, int):  # 输入为整数
        return (imgsz, imgsz)
    else:
        raise ValueError(f"Invalid imgsz format: {imgsz}")


class YoloDetector:
    def __init__(self, weights, device, task=None):
        self.model = YOLO(model=weights, task=task)
        self.device = device

    def train(
        self,
        args,
    ):
        train_kwargs = {}
        if args.task:
            train_kwargs["task"] = args.task

        # Train the model
        self.model.train(
            data=args.data,  # path to dataset YAML
            epochs=args.epochs,  # number of training epochs
            imgsz=args.imgsz,  # training image size
            batch=args.batch,  # training batch size
            device=self.device,  # device to run on
            resume=args.resume,
            overlap_mask=args.overlap_mask,
            val=args.val,
            plots=args.plots,
            iou=args.iou,
            workers=args.workers,
            **train_kwargs,
        )

        # Evaluate model performance on the validation set
        metrics = self.model.val()
        print("Training complete. Metrics:", metrics)

    def predict(
        self, source, imgsz, save, save_txt, batch, device, conf=0.25, task=None
    ):
        predict_kwargs = {}
        if task:
            predict_kwargs["task"] = task

        self.model.predict(
            source,
            show=False,
            imgsz=imgsz,
            save=save,
            save_txt=save_txt,
            line_width=1,
            batch=batch,
            device=device,
            conf=conf,
            **predict_kwargs,
        )

    def track(self, source, tracker="bytetrack.yaml"):
        results = self.model.track(
            source,
            show=False,
            tracker=tracker,
            conf=0.45,
            device=self.device,
            save=True,
        )
        for i, r in enumerate(results):
            r.save(filename=f"track_result_{i}.jpg")

    def val(self, imgsz=640, data_path=None, batch=8, task=None, plots=None):
        """
        val model,if data_path is not None,val model with data_path else val model after training on val set in XXX.yaml cfg file
        """
        val_kwargs = {}
        if task:
            val_kwargs["task"] = task
        self.model.val(
            save_json=True,
            data=data_path,
            imgsz=imgsz,
            batch=batch,
            plots=plots,
            **val_kwargs,
        )

    def export(
        self,
        f="onnx",
        batch=1,
        dynamic=False,
        imgsz=(1920, 1080),
        quantize=False,
        data=None,
        fraction=1.0,
        separate_outputs=True,
        export_hw_optimized=True,
        uint8_io_dtype=False,
        device=None,
    ):
        if uint8_io_dtype and not quantize:
            raise ValueError("--uint8_io_dtype requires --quantize")

        is_litert = f.lower() in {"litert", "tflite", "tfjs"}
        export_kwargs = {
            "format": f,
            "dynamic": dynamic,
            "batch": batch,
            "imgsz": imgsz,
            "device": "cpu" if is_litert else device or self.device,
            "quantize": 8 if quantize else None,
            "data": data,
            "fraction": fraction,
        }
        if is_litert:
            export_kwargs.update(
                separate_outputs=separate_outputs,
                export_hw_optimized=export_hw_optimized,
                uint8_io_dtype=uint8_io_dtype,
            )
        elif uint8_io_dtype:
            raise ValueError("--uint8_io_dtype is only supported for LiteRT export")
        if f == "rknn":
            export_kwargs["name"] = "rk3588"
        self.model.export(**export_kwargs)
        # if format == "onnx":
        #     model = onnx.load(path)
        #     meta = model.metadata_props.add()
        #     meta.key = "InputDim"
        #     meta.value = ",".join([str(i) for i in [batch, 3, 640, 640]])
        #     onnx.save(model, path)


def add_task_argument(parser):
    parser.add_argument(
        "--task",
        "-T",
        type=str,
        choices=TASK_CHOICES,
        default=None,
        help="YOLO task type, e.g. detect or classify",
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Train or Detect using YOLO model")
    subparsers = parser.add_subparsers(dest="command")

    parser.add_argument(
        "--weights",
        "-W",
        type=str,
        default="weights/yolo11x.pt",
        help="Path to the pretrained weights",
    )
    parser.add_argument("--device", type=str, default="cuda:0", help="Device to run on")

    # Train command
    train_parser = subparsers.add_parser("train", help="Train the model")
    add_task_argument(train_parser)
    train_parser.add_argument(
        "--data",
        "-D",
        type=str,
        default="cfg/datasets/Intelligence.yaml",
        help="Path to dataset YAML",
    )
    train_parser.add_argument(
        "--epochs", "-E", type=int, default=100, help="Number of training epochs"
    )
    train_parser.add_argument(
        "--imgsz", "-S", type=int, default=1920, help="Training image size"
    )
    train_parser.add_argument("--batch", type=int, default=4, help="Batch size")
    train_parser.add_argument(
        "--resume", "-R", action="store_true", default=False, help="continue training"
    )
    train_parser.add_argument(
        "--val", action="store_true", help="validate during training"
    )
    train_parser.add_argument(
        "--workers", type=int, default=8, help="number of workers"
    )
    train_parser.add_argument(
        "--plots", action="store_true", help="save plots during training"
    )
    train_parser.add_argument(
        "--iou", type=float, default=0.7, help="NMS IoU threshold during training"
    )
    train_parser.add_argument(
        "--overlap_mask",
        action="store_true",
        help="use overlap mask during training",
    )
    # Predict command
    predict_parser = subparsers.add_parser("predict", help="Perform prediction")
    add_task_argument(predict_parser)
    predict_parser.add_argument(
        "--source", type=str, required=True, help="Path to the image for prediction"
    )
    predict_parser.add_argument(
        "--imgsz",
        type=parse_imgsz,
        required=False,
        default=(1088, 640),
        help="Image size for prediction",
    )
    predict_parser.add_argument("--save", action="store_true", help="save result")
    predict_parser.add_argument(
        "--save_txt", action="store_true", help="save result to txt"
    )
    predict_parser.add_argument("--batch", type=int, default=4, help="batch size")
    predict_parser.add_argument(
        "--device", type=str, default="cuda:0", help="Device to run on"
    )
    predict_parser.add_argument(
        "--conf", type=float, default=0.25, help="Confidence threshold"
    )

    track_parser = subparsers.add_parser("track", help="Track objects in a video")
    track_parser.add_argument(
        "--source", type=str, required=True, help="Path to the video for tracking"
    )
    # val commmand
    val_parser = subparsers.add_parser("val", help="val model")
    add_task_argument(val_parser)
    val_parser.add_argument(
        "--data", type=str, default="coco8.yaml", help="Path to dataset YAML"
    )
    val_parser.add_argument("--imgsz", type=int, default=640, help="image size for val")
    val_parser.add_argument("--batch", type=int, default=8, help="Batch size for val")
    val_parser.add_argument(
        "--plots",
        type=bool,
        default=True,
        help="Plotting result PR curve and statistic table",
    )
    # Export command
    export_parser = subparsers.add_parser(
        "export", help="Export the model to ONNX format"
    )
    export_parser.add_argument(
        "--format", "-F", type=str, default="onnx", help="Format to export to"
    )
    export_parser.add_argument(
        "--batch", "-B", type=int, default=1, help="Batch size for export"
    )
    export_parser.add_argument(
        "--dynamic",
        action="store_true",
        help="export with dynamic batch axis",
        default=False,
    )
    export_parser.add_argument(
        "--imgsz", type=parse_imgsz, default=(1088, 640), help="input image shape."
    )
    export_parser.add_argument(
        "--quantize", action="store_true", help="Apply static PTQ during export."
    )
    export_parser.add_argument(
        "--data", type=str, default=None, help="Dataset YAML used for PTQ calibration."
    )
    export_parser.add_argument(
        "--fraction",
        type=float,
        default=1.0,
        help="Fraction of the calibration dataset used for PTQ.",
    )
    separate_outputs_group = export_parser.add_mutually_exclusive_group()
    separate_outputs_group.add_argument(
        "--separate_outputs",
        dest="separate_outputs",
        action="store_true",
        help="Export three box and three class tensors (enabled by default).",
    )
    separate_outputs_group.add_argument(
        "--no_separate_outputs",
        dest="separate_outputs",
        action="store_false",
        help="Disable the M55M1 six-output export path.",
    )
    export_parser.set_defaults(separate_outputs=True)
    hw_optimized_group = export_parser.add_mutually_exclusive_group()
    hw_optimized_group.add_argument(
        "--export_hw_optimized",
        dest="export_hw_optimized",
        action="store_true",
        help="Enable the split-free C2f export path (enabled by default).",
    )
    hw_optimized_group.add_argument(
        "--no_export_hw_optimized",
        dest="export_hw_optimized",
        action="store_false",
        help="Disable the M55M1 split-free C2f export path.",
    )
    export_parser.set_defaults(export_hw_optimized=True)
    export_parser.add_argument(
        "--uint8_io_dtype",
        action="store_true",
        help="Use UINT8 instead of INT8 model input/output when applying PTQ.",
    )
    export_parser.add_argument(
        "--device", type=str, default=argparse.SUPPRESS, help="Device for model export"
    )
    args = parser.parse_args()
    return args


def run(args):
    model = YoloDetector(args.weights, args.device, task=getattr(args, "task", None))

    if args.command == "train":
        print(args.val, args.plots, args.iou)
        model.train(args)
    elif args.command == "predict":
        model.predict(
            source=args.source,
            imgsz=args.imgsz,
            save=args.save,
            save_txt=args.save_txt,
            batch=args.batch,
            device=args.device,
            conf=args.conf,
            task=args.task,
        )
    elif args.command == "val":
        model.val(
            data_path=args.data,
            imgsz=args.imgsz,
            batch=args.batch,
            task=args.task,
            plots=args.plots,
        )

    elif args.command == "export":
        model.export(
            args.format,
            batch=args.batch,
            dynamic=args.dynamic,
            imgsz=args.imgsz,
            quantize=args.quantize,
            data=args.data,
            fraction=args.fraction,
            separate_outputs=args.separate_outputs,
            export_hw_optimized=args.export_hw_optimized,
            uint8_io_dtype=args.uint8_io_dtype,
            device=args.device,
        )
    elif args.command == "track":
        model.track(args.source, tracker="bytetrack.yaml")
    else:
        print("Invalid command. Use 'train', 'predict', 'val', or 'export'.")


if __name__ == "__main__":
    args = parse_args()
    run(args)
