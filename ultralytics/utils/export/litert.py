# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import json
import re
import shutil
import tempfile
import zipfile
from pathlib import Path

import torch

from ultralytics.utils import LOGGER


def _embed_metadata(file: Path, metadata: dict | None) -> None:
    """Append Ultralytics metadata to a LiteRT model file."""
    with zipfile.ZipFile(file, "a", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("metadata.json", json.dumps(metadata or {}))


def _finalize_mcu_model(file: Path, metadata: dict | None, io_dtype) -> None:
    """Set the M55M1 NHWC input ABI and restore separated-output order in an onnx2tf LiteRT model.
    TODO 这里主要是为了和M55M1的官方示例的模型保持完全一致，避免未定义的行为。后续可以根据实际需求进行修改。
    """
    import numpy as np
    import flatbuffers
    from tensorflow.lite.python import schema_py_generated as schema

    # 读取tflite文件并进行反序列化，将其解析成TFLite schema对象，然后转换成可修改的ModelT对象
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(file.read_bytes(), 0))
    subgraph = model.subgraphs[0]
    if len(subgraph.inputs) != 1:
        # 确保只处理第一个子图
        raise RuntimeError(
            f"Expected one LiteRT model input, but found {len(subgraph.inputs)}."
        )
    # 把模型输入统一命名为images
    input_index = subgraph.inputs[0]
    subgraph.tensors[input_index].name = b"images"
    # 同时修改SignatureDef中引用同一个输入张量的名字
    for signature in model.signatureDefs or []:
        for signature_input in signature.inputs or []:
            if signature_input.tensorIndex == input_index:
                signature_input.name = b"images"
    # 边界张量只能有模型的输入，同时边界算子只能有量化、反量化等，不能有transpose
    boundary_tensors = {input_index}
    boundary_ops = {
        schema.BuiltinOperator.QUANTIZE,
        schema.BuiltinOperator.DEQUANTIZE,
        schema.BuiltinOperator.CAST,
    }
    # 对所有来自边界的算子进行判定，都不能有TRANSPOSE
    for op in subgraph.operators:
        if any(tensor_index in boundary_tensors for tensor_index in op.inputs):
            op_code = model.operatorCodes[op.opcodeIndex].builtinCode
            if op_code == schema.BuiltinOperator.TRANSPOSE:
                raise RuntimeError(
                    "M55M1 LiteRT input must be native NHWC, but its input path contains TRANSPOSE."
                )
            if op_code in boundary_ops:
                boundary_tensors.update(op.outputs)

    def output_index(tensor_index: int) -> int:
        # 从输出张量的名称的末尾提取数字，然后按照数字排序，保证输出为output:0,output:1...的顺序
        name = subgraph.tensors[tensor_index].name
        name = name.decode() if isinstance(name, bytes) else name
        match = re.search(r":(\d+)$", name)
        return int(match.group(1)) if match else -1

    if (metadata or {}).get("args", {}).get("separate_outputs", False):
        output_indices = [
            output_index(tensor_index) for tensor_index in subgraph.outputs
        ]
        if set(output_indices) != set(range(6)):
            # 必须是6个分支
            raise RuntimeError(
                f"Cannot restore separated output order from TFLite tensor names: {output_indices}."
            )
        # 排序
        subgraph.outputs = [
            tensor for _, tensor in sorted(zip(output_indices, subgraph.outputs))
        ]
    # 重新打包成TFLite 模型对象，写入到文件中
    builder = flatbuffers.Builder(0)
    packed_model = model.Pack(builder)
    builder.Finish(packed_model, file_identifier=b"TFL3")
    file.write_bytes(builder.Output())

    # 重新加载刚刚存储的模型文件，做校验
    from ai_edge_litert.interpreter import Interpreter

    interpreter = Interpreter(model_path=str(file))
    interpreter.allocate_tensors()
    inputs = interpreter.get_input_details()
    # 维度布局校验，通道数应该默认是3
    expected_channels = int((metadata or {}).get("channels", 3))
    # 验证输入输出张量名称
    if inputs[0]["name"] != "images":
        raise RuntimeError(
            f"Expected LiteRT input name 'images', but received '{inputs[0]['name']}'."
        )
    if len(inputs[0]["shape"]) != 4 or int(inputs[0]["shape"][-1]) != expected_channels:
        raise RuntimeError(
            f"Expected an NHWC LiteRT input with {expected_channels} channels, got {inputs[0]['shape']}."
        )
    # 验证输入输出张量数据类型
    details = inputs + interpreter.get_output_details()
    if not all(item["dtype"] == io_dtype for item in details):
        raise RuntimeError(
            f"Expected all LiteRT model inputs and outputs to use {np.dtype(io_dtype).name}."
        )


def onnx2litert_quantized(
    onnx_file: str | Path,
    file: str | Path,
    images,
    metadata: dict | None,
    prefix: str,
    uint8_io_dtype: bool = False,
) -> Path:
    """Export ONNX to a native-NHWC static-PTQ LiteRT model with INT8 or UINT8 model I/O using onnx2tf."""
    import numpy as np

    from ultralytics.utils.export.tensorflow import onnx2saved_model

    file = Path(file)
    io_dtype = np.uint8 if uint8_io_dtype else np.int8
    quant_tag = "uint8" if uint8_io_dtype else "int8"
    output_file = file.with_name(f"{file.stem}_{quant_tag}.tflite")
    with tempfile.TemporaryDirectory(
        prefix=f"{file.stem}_{quant_tag}_", dir=file.parent
    ) as temp_dir:
        output_dir = Path(temp_dir) / "saved_model"
        # 转换和量化
        onnx2saved_model(
            str(onnx_file),
            output_dir,
            quantize=8,
            images=images,
            uint8_io_dtype=uint8_io_dtype,
            preserve_io_names=True,
            per_tensor_quantization=True,
            prefix=prefix,
        )
        from ai_edge_litert.interpreter import Interpreter

        quantized_models = []
        # 转换过程会生成多个tflite文件，从中筛选，根据模型的输入输出类型，保留真正符合量化要求的模型
        for candidate in output_dir.rglob("*.tflite"):
            interpreter = Interpreter(model_path=str(candidate))
            interpreter.allocate_tensors()
            details = interpreter.get_input_details() + interpreter.get_output_details()
            if details and all(item["dtype"] == io_dtype for item in details):
                quantized_models.append(candidate)
        if len(quantized_models) != 1:
            raise RuntimeError(
                f"Expected one {quant_tag.upper()} LiteRT model, but found {len(quantized_models)} in '{output_dir}'."
            )
        shutil.copy2(quantized_models[0], output_file)
    _finalize_mcu_model(output_file, metadata, io_dtype)
    _embed_metadata(output_file, metadata)
    return output_file


class _NormalizeCoords(torch.nn.Module):
    """Wrap a model so box (and pose keypoint) coordinates are output normalized to [0, 1].

    LiteRT exports trace the raw PyTorch model, whose detection output concatenates pixel-space box coordinates
    (0-imgsz) with [0, 1] class scores in a single tensor. A single per-tensor INT8 scale cannot represent both ranges,
    so the scores collapse to zero. Normalizing coordinates to [0, 1] keeps the whole tensor in a unit range so
    quantization preserves score resolution; ``LiteRTBackend`` denormalizes by image size at runtime.

    Only the coordinate channels are divided — x/width and y/height — so the divisor is uniform-magnitude and quantizes
    cleanly to a single per-tensor scale. (Multiplying the whole tensor by a mixed-magnitude per-channel vector instead
    would round the small coordinate factors to zero and destroy box accuracy.) Per-axis division also supports
    non-square ``imgsz``; ``LiteRTBackend`` denormalizes by width/height to match.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        h: int,
        w: int,
        task: str,
        nc: int,
        kpt_shape: tuple | None,
    ):
        """Initialize with the wrapped model, input height/width, task, class count and optional keypoint shape."""
        super().__init__()
        self.model = model
        self.h = h
        self.w = w
        self.task = task
        self.nc = nc
        self.kpt_shape = kpt_shape

    def forward(self, x: torch.Tensor):
        """Run the wrapped model and normalize coordinate channels of the detection output to [0, 1]."""
        y = self.model(x)
        det = (
            y[0] if isinstance(y, (tuple, list)) else y
        )  # segment returns (detections, protos)
        box_wh = torch.tensor(
            [self.w, self.h, self.w, self.h], dtype=det.dtype, device=det.device
        ).view(1, 4, 1)
        parts = [det[:, :4] / box_wh]  # box xywh: x,w by width; y,h by height
        if self.task == "pose" and self.kpt_shape:
            parts.append(det[:, 4 : 4 + self.nc])  # class scores
            b, _, a = det.shape
            kpts = det[:, 4 + self.nc :].view(
                b, self.kpt_shape[0], self.kpt_shape[1], a
            )
            kpt_wh = torch.tensor(
                [self.w, self.h], dtype=det.dtype, device=det.device
            ).view(1, 1, 2, 1)
            kpts = torch.cat(
                [kpts[:, :, :2] / kpt_wh, kpts[:, :, 2:]], dim=2
            )  # normalize x, y; keep conf
            parts.append(kpts.reshape(b, -1, a))
        else:
            parts.append(det[:, 4:])  # class scores (+ mask coefficients / angle)
        det = torch.cat(parts, dim=1)
        return (det, *y[1:]) if isinstance(y, (tuple, list)) else det


def torch2litert(
    model: torch.nn.Module,
    im: torch.Tensor,
    file: Path,
    quantize: int | str | None,
    calibration_dataset: torch.utils.data.DataLoader | None,
    metadata: dict | None,
    prefix: str,
) -> Path:
    """Export a PyTorch model to LiteRT format using litert_torch, with optional INT8 quantization.

    Three INT8 schemes are supported via ``quantize``: ``8`` applies static INT8 (int8 weights + int8 activations) and
    ``'w8a16'`` applies static INT8 weights with int16 activations, both requiring a ``calibration_dataset``;
    ``'w8a32'`` applies dynamic/weight-only INT8 (int8 weights + FP32 activations) and needs no calibration.
    ``None``/``32`` exports FP32. FP16 is not exported as a separate model: LiteRT runs an FP32 model in FP16 at runtime
    via the GPU delegate (FP16 by default) or the XNNPACK ``FORCE_FP16`` flag on ARM.

    Args:
        model (torch.nn.Module): The PyTorch model to export.
        im (torch.Tensor): Example input tensor for tracing.
        file (Path | str): Source model file path used to derive output directory.
        quantize (int | str | None): Quantization scheme: ``8`` (static INT8), ``'w8a16'`` (static int8 weights + int16
            activations), ``'w8a32'`` (dynamic INT8), or ``None``/``32`` (FP32).
        calibration_dataset (DataLoader | None): Calibration dataloader for static quantization, as returned by
            ``get_int8_calibration_dataloader``. Required when ``quantize`` is ``8`` or ``'w8a16'``.
        metadata (dict | None): Optional metadata embedded in the ``.tflite`` as a ``metadata.json`` entry.
        prefix (str): Prefix for log messages.

    Returns:
        (Path): Path to the exported ``.tflite`` file with metadata embedded as a ``metadata.json`` entry.
    """
    from ultralytics.utils.checks import check_requirements

    check_requirements(("litert-torch>=0.9.0", "ai-edge-litert>=2.1.4"))
    import litert_torch

    static_int8 = quantize == 8
    static_int16 = quantize == "w8a16"
    dynamic_int8 = quantize == "w8a32"
    LOGGER.info(
        f"\n{prefix} starting export with litert_torch {litert_torch.__version__}..."
    )
    file = Path(file)
    quant_tag = (
        "_int8"
        if static_int8
        else "_w8a16" if static_int16 else "_w8a32" if dynamic_int8 else ""
    )

    # Normalize coordinate channels to [0, 1] so INT8 quantization preserves scores (denormalized in LiteRTBackend).
    # End-to-end models output post-NMS pixel coordinates in FP32 (no scale collapse), so they are left as-is.
    meta = metadata or {}
    task = meta.get("task")
    separate_outputs = meta.get("args", {}).get("separate_outputs", False)
    if (
        task in {"detect", "segment", "pose", "obb"}
        and not meta.get("end2end", False)
        and not separate_outputs
    ):
        model = _NormalizeCoords(
            model,
            int(im.shape[2]),
            int(im.shape[3]),
            task,
            len(meta.get("names", {})),
            meta.get("kpt_shape"),
        )

    edge_model = litert_torch.convert(model, (im,))
    tflite_file = file.with_name(f"{file.stem}{quant_tag}.tflite")
    edge_model.export(tflite_file)

    if static_int8 or static_int16 or dynamic_int8:
        check_requirements("ai-edge-quantizer>=0.6.0")
        from ai_edge_quantizer import qtyping, quantizer, recipe

        qt = quantizer.Quantizer(str(tflite_file))
        if (
            static_int8 or static_int16
        ):  # static schemes calibrate over representative images
            act = "int8" if static_int8 else "int16"
            LOGGER.info(
                f"{prefix} applying static quantization (int8 weights + {act} activations)..."
            )
            calib_samples = []
            for batch in calibration_dataset:
                imgs = batch["img"].cpu().float() / 255.0
                # litert-torch traces a fixed batch; tile under-sized batches up to im's batch dim (repeats are
                # statistics-identical for calibration)
                if imgs.shape[0] < im.shape[0]:
                    imgs = imgs.repeat(-(-im.shape[0] // imgs.shape[0]), 1, 1, 1)[
                        : im.shape[0]
                    ]
                calib_samples.append({"args_0": imgs.numpy()})
            qt.load_quantization_recipe(
                recipe.static_wi8_ai8() if static_int8 else recipe.static_wi8_ai16()
            )
            # Keep FP32 graph I/O for standard exports. MCU separated-output exports retain the recipe's INT8 I/O,
            # which is required by Nuvoton M55M1/Vela consumers and avoids boundary quantize/dequantize operators.
            if not (static_int8 and separate_outputs):
                for op in (
                    qtyping.TFLOperationName.INPUT,
                    qtyping.TFLOperationName.OUTPUT,
                ):
                    qt.update_quantization_recipe(
                        regex=".*",
                        operation_name=op,
                        algorithm_key=recipe.AlgorithmName.NO_QUANTIZE,
                    )
            result = qt.calibrate({"serving_default": calib_samples})
            qt.quantize(calibration_result=result).export_model(
                str(tflite_file), overwrite=True
            )
        else:  # dynamic / weight-only INT8: int8 weights, FP32 activations, no calibration needed
            LOGGER.info(
                f"{prefix} applying dynamic INT8 quantization (int8 weights + FP32 activations)..."
            )
            qt.load_quantization_recipe(recipe.dynamic_wi8_afp32())
            qt.quantize().export_model(str(tflite_file), overwrite=True)

    # Embed metadata as a JSON entry appended to the .tflite (zip-tolerant flatbuffer), so the model is a single
    # self-contained file that LiteRTBackend reads back at load time.
    _embed_metadata(tflite_file, metadata)
    return tflite_file
