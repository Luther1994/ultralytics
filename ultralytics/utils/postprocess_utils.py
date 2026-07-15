# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Postprocess hardware-friendly separated detection-head outputs on a host PC."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from ultralytics.nn.modules.block import DFL
from ultralytics.utils.tal import dist2bbox, make_anchors


def decode_bbox(
    preds: Sequence[torch.Tensor],
    img_shape: Sequence[int],
    device: torch.device | str | None = None,
    num_classes: int | None = None,
) -> torch.Tensor:
    """Decode six raw Detect outputs into standard YOLO boxes and class probabilities.

    Args:
        preds (Sequence[torch.Tensor]): Three box tensors followed by three class tensors, each shaped ``(B, A, C)``
            and dequantized to floating-point logits.
        img_shape (Sequence[int]): Model input shape ending in ``(height, width)``, such as ``(1, 3, 640, 640)``.
        device (torch.device | str, optional): Device used for decoding. Defaults to the first output tensor's device.
        num_classes (int, optional): Expected number of classes. Useful for detecting mismatched output ordering.

    Returns:
        (torch.Tensor): Decoded predictions shaped ``(B, 4 + num_classes, total_anchors)`` in ``xywh`` format.

    Raises:
        ValueError: If the output count, shapes, channels, or inferred feature strides are inconsistent.

    Examples:
        Decode dequantized LiteRT output tensors for a 640-pixel model:
        >>> outputs = [
        ...     torch.zeros(1, n, c) for n, c in [(6400, 64), (1600, 64), (400, 64), (6400, 80), (1600, 80), (400, 80)]
        ... ]
        >>> decoded = decode_bbox(outputs, (1, 3, 640, 640), num_classes=80)
        >>> tuple(decoded.shape)
        (1, 84, 8400)
    """
    if len(preds) != 6:
        raise ValueError(f"Expected 6 separated Detect outputs, but received {len(preds)}.")
    if len(img_shape) < 2:
        raise ValueError(f"Expected an image shape ending in (height, width), but received {tuple(img_shape)}.")

    first = preds[0]
    target_device = device or (first.device if isinstance(first, torch.Tensor) else "cpu")
    outputs = [torch.as_tensor(pred, device=target_device) for pred in preds]
    if any(pred.ndim != 3 for pred in outputs):
        raise ValueError(f"Expected every output to have shape (B, A, C), but got {[tuple(x.shape) for x in outputs]}.")
    if any(not torch.is_floating_point(pred) for pred in outputs):
        raise ValueError("Separated outputs must be dequantized to floating point before decoding.")

    boxes, scores = outputs[:3], outputs[3:]
    batch_sizes = {pred.shape[0] for pred in outputs}
    reg_channels = {pred.shape[2] for pred in boxes}
    class_channels = {pred.shape[2] for pred in scores}
    if len(batch_sizes) != 1 or len(reg_channels) != 1 or len(class_channels) != 1:
        raise ValueError(f"Inconsistent separated output shapes: {[tuple(x.shape) for x in outputs]}.")
    reg_channels = reg_channels.pop()
    inferred_classes = class_channels.pop()
    if reg_channels % 4:
        raise ValueError(f"Box output channels must be divisible by 4, but received {reg_channels}.")
    if num_classes is not None and inferred_classes != num_classes:
        raise ValueError(f"Expected {num_classes} class channels, but received {inferred_classes}.")

    height, width = int(img_shape[-2]), int(img_shape[-1])
    levels = []
    for box, score in zip(boxes, scores):
        if box.shape[1] != score.shape[1]:
            raise ValueError(f"Box and class anchor counts differ: {box.shape[1]} and {score.shape[1]}.")
        stride = round(math.sqrt(height * width / box.shape[1]))
        if stride < 1 or (height // stride) * (width // stride) != box.shape[1]:
            raise ValueError(
                f"Cannot infer a valid feature stride from {box.shape[1]} anchors and {(height, width)} input."
            )
        levels.append((stride, box, score))
    levels.sort(key=lambda x: x[0])

    box = torch.cat([level[1] for level in levels], 1).transpose(1, 2).contiguous()
    score = torch.cat([level[2] for level in levels], 1).transpose(1, 2).contiguous()
    reg_max = reg_channels // 4
    features = [box.new_zeros((1, 1, height // stride, width // stride)) for stride, _, _ in levels]
    anchors, strides = (x.transpose(0, 1) for x in make_anchors(features, [x[0] for x in levels], 0.5))
    dfl = DFL(reg_max).to(device=box.device, dtype=box.dtype) if reg_max > 1 else torch.nn.Identity()
    dbox = dist2bbox(dfl(box), anchors.unsqueeze(0), xywh=True, dim=1) * strides
    return torch.cat((dbox, score.sigmoid()), 1)
