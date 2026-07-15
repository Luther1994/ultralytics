# M55M1 LiteRT/TFLite 导出适配说明

## 1. 文档目的

本文说明为了让 Ultralytics 检测模型能够导出为适合新唐 M55M1、Arm Ethos-U55 和对应 Vela 工具链处理的
LiteRT/TFLite 模型，我们相对 `official-latest` 分支进行了哪些修改，以及这些修改如何集成到 `deve`
分支。

本文只描述 M55M1 LiteRT 导出相关修改。`deve` 中已有的训练配置、数据集、脚本和实验文件不属于本次适配，
不应通过整个 `official-latest..deve` 差异误判为 M55M1 改动。

## 2. 基线和集成记录

| 项目                      | 提交                                       | 说明                                                 |
| ------------------------- | ------------------------------------------ | ---------------------------------------------------- |
| `official-latest` 基线    | `344ce86667693149baad3150218db2f84db218b7` | 本次适配使用的官方代码基线                           |
| 官方基线合并到 `deve`     | `2dac20b398d4e0ee9d0132914a9ab923fc929b8c` | `Merge branch 'official-latest' into deve`           |
| M55M1 图结构适配          | `22541bfbebf73ec796f48ff31ce8b01e11d7319f` | 六输出 Detect、无 Split C2f、PC 后处理及测试         |
| M55M1 PTQ 与 I/O 类型适配 | `9d20bc1c44fd28d9018854297daf4efd351a8914` | `--quantize`、INT8/UINT8 I/O、输出重排及真实导出验证 |

集成顺序如下：

```text
official-latest @ 344ce8666
          │
          └── merge 到 deve @ 2dac20b39
                         └── M55M1 图结构适配 @ 22541bfbe
                                     └── M55M1 PTQ/I/O 适配 @ 9d20bc1c4
```

所有功能提交都直接位于 `deve` 的线性后继上，没有修改或回写 `official-latest`。

可以使用以下命令复核基线已合入，并分别查看两阶段适配内容：

```bash
git merge-base --is-ancestor official-latest deve
git show --stat 22541bfbe
git show --stat 9d20bc1c4
```

第一条命令返回状态码 0 表示当前 `official-latest` 是 `deve` 的祖先。

## 3. 目标与约束

本次适配解决以下问题：

1. 官方 Detect Head 默认把多尺度输出拼接并在图内完成 DFL、边框解码和 Sigmoid，不适合作为 MCU 侧的原始
   六输出接口。
2. 官方 C2f 使用 `chunk` 或 `split` 拆分通道，M55M1 NPU 编译链希望避免生成 Split 类算子。
3. M55M1 部署需要静态 PTQ，并能按运行时要求选择 INT8 或 UINT8 模型边界张量。
4. onnx2tf 可能重排多输出 TFLite 的输出索引，需要恢复固定 ABI。
5. PC 端需要能够把六个量化输出恢复成 Ultralytics 标准检测预测，用于精度和后处理验证。

适配遵守以下边界：

- 没有修改 `BaseModel.forward()`。
- 没有修改 `DetectionModel` 的推理流程。
- 官方 `YOLO.export()` 的三个新增参数默认均为 `False`，因此普通导出行为保持不变。
- M55M1 专用的 [run.py](../run.py) 默认开启六输出和硬件优化，但提供显式关闭选项。

## 4. 参数和配置修改

### 4.1 新增配置项

在 [ultralytics/cfg/default.yaml](../ultralytics/cfg/default.yaml) 中增加：

| 参数                  | 类型   | 核心默认值 | 作用                                           |
| --------------------- | ------ | ---------- | ---------------------------------------------- |
| `separate_outputs`    | `bool` | `False`    | Detect 导出三个 box 张量和三个 class 张量      |
| `export_hw_optimized` | `bool` | `False`    | 使用不包含通道 Split 的 C2f 导出路径           |
| `uint8_io_dtype`      | `bool` | `False`    | 静态 PTQ 时使用 UINT8 输入/输出；否则使用 INT8 |

在 [cfg 初始化模块](../ultralytics/cfg/__init__.py) 的 `CFG_BOOL_KEYS` 中注册这三个参数，确保
CLI、Python API 和配置覆盖均执行严格布尔类型检查，例如字符串 `"true"` 不会被静默当作布尔值。

### 4.2 LiteRT 支持参数注册

在 [ultralytics/engine/exporter.py](../ultralytics/engine/exporter.py) 的 `export_formats()` 中，把以下参数加入
LiteRT 格式的参数白名单：

```text
batch
quantize
data
fraction
separate_outputs
export_hw_optimized
uint8_io_dtype
```

### 4.3 参数约束

Exporter 增加以下校验：

- `separate_outputs=True` 仅支持 `task=detect`。
- Detect Head 必须正好有三个检测层级，即 `head.nl == 3`。
- 六个原始输出与图内 `nms=True` 不兼容。
- 对 end-to-end 模型关闭 end-to-end 分支，使用 one-to-many Detect Head。
- `uint8_io_dtype=True` 必须同时指定 `quantize=8`。
- `uint8_io_dtype` 只对 LiteRT/TFLite 导出链路有效。

## 5. Detect Head 六输出适配

### 5.1 Head 状态

在 [ultralytics/nn/modules/head.py](../ultralytics/nn/modules/head.py) 的 `Detect` 中增加类属性：

```python
separate_outputs = False
```

Exporter 在深拷贝并融合模型后，把导出参数写入每个 Detect 模块：

```python
m.separate_outputs = self.args.separate_outputs
```

该状态只影响导出副本，不改变训练模型，也不改变普通 Python 推理。

### 5.2 六输出分支

当 `self.export and self.separate_outputs` 为真时，`Detect.forward()` 不执行常规拼接、DFL 解码和 Sigmoid，
而是按检测层级直接返回：

```text
box_P3, box_P4, box_P5, cls_P3, cls_P4, cls_P5
```

输出 ABI 固定为：

| 索引 | 含义                     | 通用形状                        |
| ---- | ------------------------ | ------------------------------- |
| 0    | P3 box regression logits | `(B, H/8 × W/8, 4 × reg_max)`   |
| 1    | P4 box regression logits | `(B, H/16 × W/16, 4 × reg_max)` |
| 2    | P5 box regression logits | `(B, H/32 × W/32, 4 × reg_max)` |
| 3    | P3 class logits          | `(B, H/8 × W/8, nc)`            |
| 4    | P4 class logits          | `(B, H/16 × W/16, nc)`          |
| 5    | P5 class logits          | `(B, H/32 × W/32, nc)`          |

对于 `imgsz=192`、`reg_max=16` 的模型，三个 box 输出形状分别是：

```text
(1, 576, 64)
(1, 144, 64)
(1,  36, 64)
```

三个 class 输出的最后一维为类别数 `nc`。该接口保留原始 logits，M55M1 侧或 PC 端需要完成反量化、DFL、
anchor/stride 解码、Sigmoid 和 NMS。

### 5.3 ONNX 多输出名称

UINT8 兼容路径需要先导出 ONNX。启用六输出时，Exporter 将 ONNX 输出名固定为：

```text
output0, output1, output2, output3, output4, output5
```

这为后续 onnx2tf 转换和 TFLite 输出重排提供稳定标识。

## 6. C2f 无 Split 图结构适配

### 6.1 原始问题

官方 C2f 首层卷积输出 `2 × hidden_channels`，随后使用 `chunk(2, dim=1)` 或 `split()` 拆成两个分支。
这会在导出图中形成 Split 类算子，不利于 M55M1/Vela 的图编译和算子映射。

### 6.2 `forward_hw_optimized()`

在 [ultralytics/nn/modules/block.py](../ultralytics/nn/modules/block.py) 的 `C2f` 中增加
`forward_hw_optimized()`：

1. Exporter 先调用官方 `model.fuse()`，融合 Conv 和 BatchNorm。
2. 第一次执行硬件优化 forward 时，把原 `cv1` 的输出通道权重和 bias 分成上下两半。
3. 用两组共享原输入的并行 `Conv2d` 分别计算两个分支。
4. 两个分支继续经过原激活、Bottleneck 链和 `cv2`。

等价关系为：

```text
原路径：Conv(2C) → chunk/split → [C, C]
新路径：[Conv_1(C), Conv_2(C)] → [C, C]
```

两个新卷积直接复制融合后卷积的对应权重切片，因此输出与融合后的官方 C2f 数值等价，同时导出图不再包含
`SPLIT`/`SPLIT_V`。

Exporter 只在 `export_hw_optimized=True` 时，把导出副本中的 `C2f.forward` 绑定为
`forward_hw_optimized`。如果模型尚未融合，该方法会抛出错误，避免错误复制带 BatchNorm 的参数。

## 7. LiteRT 静态 PTQ 适配

### 7.1 `--quantize` 映射

[run.py](../run.py) 新增以下导出参数：

| CLI 参数                   | 默认值     | 说明                                                    |
| -------------------------- | ---------- | ------------------------------------------------------- |
| `--quantize`               | 关闭       | 开启时映射为核心参数 `quantize=8`，执行静态 PTQ         |
| `--data`                   | `None`     | 校准数据集 YAML；缺省时使用任务默认校准数据集           |
| `--fraction`               | `1.0`      | 使用校准 split 的比例                                   |
| `--separate_outputs`       | 开启       | 显式启用六输出                                          |
| `--no_separate_outputs`    | -          | 关闭六输出                                              |
| `--export_hw_optimized`    | 开启       | 显式启用无 Split C2f                                    |
| `--no_export_hw_optimized` | -          | 关闭 C2f 硬件优化                                       |
| `--uint8_io_dtype`         | 关闭       | 把量化模型边界从 INT8 改为 UINT8                        |
| `--device`                 | 继承全局值 | 可在 `export` 子命令后指定设备；LiteRT 最终固定使用 CPU |

LiteRT、TFLite 和 TFJS 别名均进入相同的 M55M1 参数映射。非 LiteRT 格式不会收到 M55M1 图结构参数。

### 7.2 默认 INT8 路径

默认命令：

```bash
python run.py --weights=runs/detect/train/weights/best.pt \
    export --format litert --imgsz 192 --quantize \
    --data path/to/dataset.yaml
```

数据流如下：

```text
PyTorch fused model
    → six-output Detect + split-free C2f
    → litert_torch.convert()
    → FP32 LiteRT flatbuffer
    → ai-edge-quantizer static_wi8_ai8 calibration
    → INT8 weights + INT8 activations + INT8 model I/O
    → <weights_stem>_int8.tflite
```

普通 Ultralytics LiteRT 静态量化仍保留 FP32 图边界；只有 `quantize=8` 且 `separate_outputs=True` 的 MCU
路径保留量化 recipe 的 INT8 输入/输出，避免边界增加 Quantize/Dequantize 算子。

当前 M55M1 默认模型接口为：

```text
input:  INT8, NCHW, (1, 3, H, W)
output: INT8, 六输出，顺序为 3 × box + 3 × class
```

### 7.3 UINT8 I/O 兼容路径

当增加 `--uint8_io_dtype` 时：

```bash
python run.py --weights=runs/detect/train/weights/best.pt \
    export --format litert --imgsz 192 --quantize --uint8_io_dtype \
    --data path/to/dataset.yaml
```

使用以下转换链：

```text
PyTorch fused model
    → six-output ONNX
    → onnx2tf static per-tensor PTQ
    → UINT8 input + UINT8 outputs
    → 校验所有边界张量 dtype
    → 恢复六输出顺序
    → 嵌入 metadata.json
    → <weights_stem>_uint8.tflite
```

相关实现位于：

- [ultralytics/utils/export/tensorflow.py](../ultralytics/utils/export/tensorflow.py)：增加 `uint8_io_dtype`，根据
  onnx2tf 版本选择旧的 `input_output_quant_dtype` 或新的 `input_quant_dtype`/`output_quant_dtype` 参数。
- [ultralytics/utils/export/litert.py](../ultralytics/utils/export/litert.py)：增加 `onnx2litert_uint8()`，筛选唯一一个
  输入和全部输出均为 `numpy.uint8` 的 TFLite 文件。

UINT8 模型接口为：

```text
input:  UINT8, NHWC, (1, H, W, 3)
output: UINT8, 六输出，顺序为 3 × box + 3 × class
```

当前新唐演示工程默认使用 INT8/NCHW；只有目标运行时明确要求 UINT8 边界时才应增加
`--uint8_io_dtype`。

### 7.4 UINT8 六输出重排

onnx2tf 生成的 TFLite 可能按内部张量遍历顺序暴露输出，而不是 ONNX 声明顺序。为保证 MCU 侧 ABI 固定，
`_reorder_separated_outputs()` 会：

1. 使用 TensorFlow Lite FlatBuffer schema 读取模型。
2. 从 `PartitionedCall:0` 到 `PartitionedCall:5` 提取原始输出索引。
3. 把 subgraph outputs 重排为 `0..5`。
4. 重新打包 TFLite flatbuffer。
5. 在重排完成后嵌入 Ultralytics `metadata.json`。

如果不能得到完整的 `0..5` 集合，导出会失败，不会输出一个顺序不确定的模型。

## 8. 校准数据行为

校准 DataLoader 由 `Exporter.get_int8_calibration_dataloader()` 创建：

- 默认读取数据 YAML 的 `val` split。
- `fraction=1.0` 时遍历整个所选 split。
- `fraction<1.0` 时只使用对应比例。
- DataLoader 使用 `drop_last=True`；当 batch 大于 1 时，最后不足一个 batch 的数据会被丢弃。
- 当前 LiteRT PTQ 路径不设置固定图片上限。
- 少于 300 张图片会给出警告；建议选择有代表性的 300～500 张作为常规起点，再通过精度验证决定是否增加。

`Running Calibration` 的总数不是图片数量，而是：

```text
校准 batch 数 × 模型参与统计的算子数
```

例如：

```text
505241 = 1997 个校准 batch × 253 个算子
```

默认 `batch=1` 时，1997 个 batch 基本等价于 1997 张校准图片。量化器启用
`experimental_preserve_all_tensors` 是为了采集中间张量范围；相关内存警告是通用提示，不代表量化失败。

## 9. PC 端后处理验证

新增 [ultralytics/utils/postprocess_utils.py](../ultralytics/utils/postprocess_utils.py)，提供 `decode_bbox()`。

使用前必须按每个输出自己的量化参数进行反量化：

```python
float_output = (quantized_output.astype("float32") - zero_point) * scale
```

随后按输出索引顺序传入：

```python
from ultralytics.utils.postprocess_utils import decode_bbox

prediction = decode_bbox(
    outputs,                 # 3 × box float logits + 3 × class float logits
    (1, 3, 192, 192),
    num_classes=nc,
)
```

`decode_bbox()` 会完成：

1. 校验六个输出的数量、batch、anchor 数和通道数。
2. 根据 anchor 数和输入分辨率推导三个 stride。
3. 合并三个尺度的 box 和 class logits。
4. 执行 DFL。
5. 创建 anchors 并调用 `dist2bbox()`。
6. 对类别 logits 执行 Sigmoid。
7. 返回标准 `(B, 4 + nc, total_anchors)`、`xywh` 格式预测。

NMS 仍在调用方执行，未被固化到 M55M1 TFLite 图中。

## 10. 逐文件修改清单

| 文件                                           | 修改内容                                                                                      |
| ---------------------------------------------- | --------------------------------------------------------------------------------------------- |
| `ultralytics/cfg/default.yaml`                 | 增加三个 M55M1/LiteRT 参数默认值                                                              |
| `ultralytics/cfg/__init__.py`                  | 注册三个布尔参数类型                                                                          |
| `ultralytics/engine/exporter.py`               | LiteRT 参数白名单、约束校验、Head 参数写入、C2f forward 替换、六输出 ONNX 名称、两条 PTQ 路径 |
| `ultralytics/nn/modules/head.py`               | Detect 六输出导出分支                                                                         |
| `ultralytics/nn/modules/block.py`              | C2f `forward_hw_optimized()`                                                                  |
| `ultralytics/utils/export/litert.py`           | INT8 MCU 边界策略、UINT8 转换、输出重排、元数据嵌入                                           |
| `ultralytics/utils/export/tensorflow.py`       | onnx2tf INT8/UINT8 I/O 类型选择和版本兼容                                                     |
| `ultralytics/utils/postprocess_utils.py`       | PC 端六输出解码                                                                               |
| `run.py`                                       | M55M1 默认导出参数、PTQ CLI、校准参数和 LiteRT CPU 选择                                       |
| `tests/test_exports.py`                        | 参数注册、UINT8 wrapper、M55M1 TFLite 图验证                                                  |
| `tests/test_python.py`                         | C2f 数值等价、六输出解码、run.py 参数映射测试                                                 |
| `docs/en/integrations/litert.md`               | LiteRT 参数、M55M1 用法和 PC 解码示例                                                         |
| `docs/macros/export-args.md`                   | 公共导出参数说明                                                                              |
| `docs/en/reference/utils/postprocess_utils.md` | PC 后处理 API 参考                                                                            |
| `docs/en/reference/utils/export/litert.md`     | LiteRT 新增导出 API 参考                                                                      |
| `mkdocs.yml`                                   | 注册新增后处理 API 文档                                                                       |

## 11. 验证结果

### 11.1 自动化测试

覆盖的关键测试包括：

- `test_litert_mcu_export_arguments`
- `test_litert_uint8_wrapper`
- `test_export_litert_m55m1`
- `test_mcu_optimized_c2f_matches_fused_forward`
- `test_separate_detect_outputs_decode_to_standard_predictions`
- `test_run_export_ptq_arguments`

测试检查：

- 参数注册和布尔类型校验。
- C2f 优化路径与融合官方路径数值一致。
- 六输出能够恢复成标准 Detect 推理结果。
- `--quantize` 映射为 `quantize=8`。
- LiteRT 自动使用 CPU。
- `--uint8_io_dtype` 未配合 `--quantize` 时拒绝导出。
- UINT8 模型筛选、六输出重排和 metadata 嵌入。
- INT8 M55M1 TFLite 无 `SPLIT` 算子。

### 11.2 真实模型导出

使用 `runs/detect/train/weights/best.pt`、`imgsz=192` 完成两条真实导出：

| 产物                | 输入                     | 输出                             | Split 检查 |
| ------------------- | ------------------------ | -------------------------------- | ---------- |
| `best_int8.tflite`  | INT8 `(1, 3, 192, 192)`  | 六个 INT8 输出，3 box + 3 class  | 无 `SPLIT` |
| `best_uint8.tflite` | UINT8 `(1, 192, 192, 3)` | 六个 UINT8 输出，3 box + 3 class | 无 `SPLIT` |

六输出顺序和形状已经通过 `ai_edge_litert.Interpreter` 检查。真实导出、Python 编译检查、目标测试、
`git diff --check` 和参考文档生成均通过。

## 12. 推荐使用方式

### 12.1 M55M1 默认 INT8

```bash
python run.py --weights=runs/detect/train/weights/best.pt \
    export --format litert --imgsz 192 --quantize \
    --data path/to/dataset.yaml --fraction 0.2
```

如果校准集约有 2000 张图片，`fraction=0.2` 会使用约 400 张。最终应使用与部署摄像头、光照和目标分布一致
的数据，并比较 FP32 与 INT8 的验证指标。

### 12.2 明确需要 UINT8 边界的运行时

```bash
python run.py --weights=runs/detect/train/weights/best.pt \
    export --format litert --imgsz 192 --quantize --uint8_io_dtype \
    --data path/to/dataset.yaml --fraction 0.2
```

### 12.3 直接调用 Python API

```python
from ultralytics import YOLO

model = YOLO("runs/detect/train/weights/best.pt")
model.export(
    format="litert",
    imgsz=192,
    device="cpu",
    quantize=8,
    data="path/to/dataset.yaml",
    fraction=0.2,
    separate_outputs=True,
    export_hw_optimized=True,
    uint8_io_dtype=False,
)
```

## 13. 依赖和平台

默认 LiteRT 导出依赖：

- `litert-torch>=0.9.0`
- `ai-edge-litert>=2.1.4`
- 静态或动态量化时需要 `ai-edge-quantizer>=0.6.0`

UINT8 兼容路径还需要 TensorFlow、onnx2tf、ONNX、onnxruntime、flatbuffers 等 TensorFlow 导出依赖。Exporter
会通过 Ultralytics 依赖检查尝试安装缺失包。

当前 LiteRT 导出支持 Linux x86 和 macOS；M55M1 的真实验证在 Linux x86、Python 3.12 环境完成。生成的
TFLite 仍需使用新唐提供的 M55M1/Ethos-U55 配置和 Vela 工具链完成离线编译，Vela 编译及 MCU 固件集成不在
本仓库导出代码范围内。

## 14. 已知限制

- 六输出只支持具有三个 Detect 特征层级的检测模型。
- 六输出不支持图内 NMS，必须在 MCU 或主机侧后处理。
- end-to-end Detect 分支会被关闭。
- UINT8 路径为 ONNX → onnx2tf 兼容路径，输入布局与默认 INT8 路径不同。
- INT8 为 NCHW；UINT8 为 NHWC，固件不能只修改 dtype 而忽略布局。
- UINT8 输出重排依赖 onnx2tf 保留的输出序号；序号不完整时导出会主动失败。
- 校准默认遍历所选 split 的全部数据，超大校准集应通过 `fraction` 控制。
- `experimental_preserve_all_tensors` 会增加校准阶段内存使用，这是收集中间张量范围的预期行为。
- 目前只验证了 batch 1 的 M55M1 部署接口。

## 15. 回退和兼容

如果需要恢复官方 LiteRT 图结构，可直接关闭两个 M55M1 图参数：

```bash
python run.py --weights=model.pt export --format litert \
    --no_separate_outputs --no_export_hw_optimized
```

通过核心 Python API 导出时，`separate_outputs=False`、`export_hw_optimized=False` 和
`uint8_io_dtype=False` 本来就是默认值。因此除 M55M1 专用 `run.py` 默认行为外，官方调用方式保持兼容。
