# M55M1 LiteRT/TFLite导出适配说明

## 1.说明

​	为了让Ultralytics检测模型能够导出为适合新唐M55M1、Arm Ethos-U55和对应Vela工具链处理的LiteRT/TFLite模型，参考新唐的ML_YOLO仓库，对ultralytics的最新版本做了修改，这里主要说明为什么要做修改，以及做了哪些改动。

## 2.模型结构修改目标

主要目标：

​	1、保持输入输出的维度结构和新唐的示例代码保持一致

​	2、去掉后处理部分，只做推理，后处理部分回退到CPU中执行

需要修改的点如下：

- ultralytics（官方）的Detect Head默认把多尺度输出拼接成三个输出tensor（对应小、中、大目标），并在图内完成DFL、边框解码和Sigmoid，新唐适配ethos NPU的模型直接输出6个分支，不做拼接处理
- 官方C2f使用`chunk`或`split`拆分通道，M55M1 NPU编译链希望避免生成Split类算子
- M55M1部署需要静态PTQ，并能按运行时要求选择INT8或UINT8量化
- onnx2tf可能重排多输出TFLite的输出索引，需要恢复固定ABI（这里可以修改模型输出，也可以修改部署代码中的输出tensor索引）
- M55M1要求的输入是NHWC、而官方模型是HCHW，网络第一层是一个transpose算子，需要修改之后保持输入维度分布一致。

- 保证模型结构修改只在导出的时候生效，避免影响训练和推理验证。

## 3.参数和配置修改

### 3.1新增配置项

在[ultralytics/cfg/default.yaml](../ultralytics/cfg/default.yaml)中增加：

| 参数                  | 类型   | 核心默认值 | 作用                                     |
| --------------------- | ------ | ---------- | ---------------------------------------- |
| `separate_outputs`    | `bool` | `False`    | Detect导出三个box张量和三个class张量     |
| `export_hw_optimized` | `bool` | `False`    | 使用不包含通道Split的C2f导出路径         |
| `uint8_io_dtype`      | `bool` | `False`    | 静态PTQ时使用UINT8量化；否则使用INT8量化 |

在[cfg初始化模块](../ultralytics/cfg/__init__.py)的`CFG_BOOL_KEYS`中注册这三个参数，确保CLI、PythonAPI和配置覆盖均执行严格布尔类型检查，例如字符串`"true"`不会被静默当作布尔值。

### 4.2LiteRT支持参数注册

在[ultralytics/engine/exporter.py](../ultralytics/engine/exporter.py)的`export_formats()`中，把以下参数加入LiteRT格式的参数白名单：

```text
batch
quantize
data
fraction
separate_outputs
export_hw_optimized
uint8_io_dtype
```

### 4.3参数约束

Exporter增加以下校验：

- `separate_outputs=True`仅支持`task=detect`。
- DetectHead必须正好有三个检测层级，即`head.nl==3`。
- 六个原始输出与图内`nms=True`不兼容。
- 对end-to-end模型关闭end-to-end分支，使用one-to-manyDetectHead。
- `uint8_io_dtype=True`必须同时指定`quantize=8`。
- `uint8_io_dtype`只对LiteRT/TFLite导出链路有效。

## 5.DetectHead六输出适配

### 5.1Head状态

在[ultralytics/nn/modules/head.py](../ultralytics/nn/modules/head.py)的`Detect`中增加类属性：

```python
separate_outputs=False
```

Exporter在深拷贝并融合模型后，把导出参数写入每个Detect模块：

```python
m.separate_outputs=self.args.separate_outputs
```

该状态只影响导出副本，不改变训练模型，也不改变普通Python推理。

### 5.2六输出分支

当`self.exportandself.separate_outputs`为真时，`Detect.forward()`不执行常规拼接、DFL解码和Sigmoid，
而是按检测层级直接返回：

```text
box_P3,box_P4,box_P5,cls_P3,cls_P4,cls_P5
```

输出ABI固定为：

| 索引 | 含义                  | 通用形状                  |
| ---- | --------------------- | ------------------------- |
| 0    | P3boxregressionlogits | `(B,H/8×W/8,4×reg_max)`   |
| 1    | P4boxregressionlogits | `(B,H/16×W/16,4×reg_max)` |
| 2    | P5boxregressionlogits | `(B,H/32×W/32,4×reg_max)` |
| 3    | P3classlogits         | `(B,H/8×W/8,nc)`          |
| 4    | P4classlogits         | `(B,H/16×W/16,nc)`        |
| 5    | P5classlogits         | `(B,H/32×W/32,nc)`        |

对于`imgsz=192`、`reg_max=16`的模型，三个box输出形状分别是：

```text
(1,576,64)
(1,144,64)
(1,36,64)
```

三个class输出的最后一维为类别数`nc`。该接口保留原始logits，M55M1侧或PC端需要完成反量化、DFL、
anchor/stride解码、Sigmoid和NMS。

### 5.3ONNX多输出名称

M55M1静态PTQ路径需要先导出ONNX。启用六输出时，Exporter将ONNX输出名固定为：

```text
output0,output1,output2,output3,output4,output5
```

这为后续onnx2tf转换和TFLite输出重排提供稳定标识。

## 6.C2f无Split图结构适配

### 6.1原始问题

官方C2f首层卷积输出`2×hidden_channels`，随后使用`chunk(2,dim=1)`或`split()`拆成两个分支。这会在导出图中形成Split类算子，不利于M55M1/Vela的图编译和算子映射。

### 6.2`forward_hw_optimized()`

在[ultralytics/nn/modules/block.py](../ultralytics/nn/modules/block.py)的`C2f`中增加
`forward_hw_optimized()`：

1. Exporter先调用官方`model.fuse()`，融合Conv和BatchNorm。
2. 第一次执行硬件优化forward时，把原`cv1`的输出通道权重和bias分成上下两半。
3. 用两组共享原输入的并行`Conv2d`分别计算两个分支。
4. 两个分支继续经过原激活、Bottleneck链和`cv2`。

等价关系为：

```text
原路径：Conv(2C)→chunk/split→[C,C]
新路径：[Conv_1(C),Conv_2(C)]→[C,C]
```

两个新卷积直接复制融合后卷积的对应权重切片，因此输出与融合后的官方C2f数值等价，同时导出图不再包含`SPLIT`/`SPLIT_V`。

`C2f.forward()`只在`self.exportandself.export_hw_optimized`时调用`forward_hw_optimized()`。Exporter只给已经深拷贝并融合的导出副本设置这两个状态，不替换原模型的`forward`；训练、普通推理和val中`self.export=False`，继续执行包含`chunk`的官方路径。如果模型尚未融合，硬件优化方法会抛出错误，避免错误复制带BatchNorm的参数。

## 7.LiteRT静态PTQ适配

### 7.1`--quantize`映射

[run.py](../run.py)新增以下导出参数：

| CLI参数                    | 默认值     | 说明                                                |
| -------------------------- | ---------- | --------------------------------------------------- |
| `--quantize`               | 关闭       | 开启时映射为核心参数`quantize=8`，执行静态PTQ       |
| `--data`                   | `None`     | 校准数据集YAML；缺省时使用任务默认校准数据集        |
| `--fraction`               | `1.0`      | 使用校准split的比例                                 |
| `--separate_outputs`       | 开启       | 显式启用六输出                                      |
| `--no_separate_outputs`    | -          | 关闭六输出                                          |
| `--export_hw_optimized`    | 开启       | 显式启用无SplitC2f                                  |
| `--no_export_hw_optimized` | -          | 关闭C2f硬件优化                                     |
| `--uint8_io_dtype`         | 关闭       | 把量化模型边界从INT8改为UINT8                       |
| `--device`                 | 继承全局值 | 可在`export`子命令后指定设备；LiteRT最终固定使用CPU |

LiteRT、TFLite和TFJS别名均进入相同的M55M1参数映射。非LiteRT格式不会收到M55M1图结构参数。

### 7.2默认INT8路径

默认命令：

```bash
pythonrun.py--weights=runs/detect/train/weights/best.pt\
export--formatlitert--imgsz192--quantize\
--datapath/to/dataset.yaml
```

数据流如下：

```text
PyTorchfusedmodel
→six-outputDetect+split-freeC2f
→six-outputONNX
→onnx2tfstaticper-tensorPTQ
→固定inputname=images
→校验原生NHWC且输入路径无Transpose
→INT8weights+INT8activations+INT8modelI/O
→<weights_stem>_int8.tflite
```

普通`separate_outputs=False`的UltralyticsLiteRT静态量化仍使用`litert_torch`并保留FP32图边界；
`quantize=8`且`separate_outputs=True`的M55M1路径改用onnx2tf，使输入布局直接成为NHWC，而不是导出
NCHW输入后在图内增加Transpose。

当前M55M1默认模型接口为：

```text
input:INT8,NHWC,(1,H,W,3),name=images
output:INT8,六输出，顺序为3×box+3×class
```

### 7.3UINT8I/O兼容路径

当增加`--uint8_io_dtype`时：

```bash
pythonrun.py--weights=runs/detect/train/weights/best.pt\
export--formatlitert--imgsz192--quantize--uint8_io_dtype\
--datapath/to/dataset.yaml
```

使用以下转换链：

```text
PyTorchfusedmodel
→six-outputONNX
→onnx2tfstaticper-tensorPTQ
→UINT8input+UINT8outputs
→固定inputname=images
→校验原生NHWC且输入路径无Transpose
→校验所有边界张量dtype
→恢复六输出顺序
→嵌入metadata.json
→<weights_stem>_uint8.tflite
```

相关实现位于：

- [ultralytics/utils/export/tensorflow.py](../ultralytics/utils/export/tensorflow.py)：增加`uint8_io_dtype`，根据
  onnx2tf版本选择旧的`input_output_quant_dtype`或新的`input_quant_dtype`/`output_quant_dtype`参数。
- [ultralytics/utils/export/litert.py](../ultralytics/utils/export/litert.py)：增加`onnx2litert_quantized()`，根据参数
  筛选唯一一个输入和全部输出均为`numpy.int8`或`numpy.uint8`的TFLite文件。

UINT8模型接口为：

```text
input:UINT8,NHWC,(1,H,W,3),name=images
output:UINT8,六输出，顺序为3×box+3×class
```

INT8与UINT8模型具有相同的`images`/NHWC输入ABI；只有目标运行时明确要求UINT8边界时才应增加
`--uint8_io_dtype`。默认INT8模型的输入路径以`PAD→CONV_2D`开始；UINT8模型允许先执行边界
`QUANTIZE`，但两者都不包含输入布局Transpose。

### 7.4M55M1输入ABI和六输出重排

onnx2tf生成的TFLite可能按内部张量遍历顺序暴露输出，而不是ONNX声明顺序。为保证MCU侧ABI固定，
`_finalize_mcu_model()`会：

1. 使用TensorFlowLiteFlatBufferschema读取模型。
2. 把subgraphinputtensor和SignatureDefinput同时命名为`images`。
3. 从输入张量沿允许的Quantize/Dequantize/Cast边界算子追踪，拒绝输入路径上的Transpose。
4. 校验输入为NHWC，并检查最后一维等于模型通道数。
5. 从`PartitionedCall:0`到`PartitionedCall:5`提取原始输出索引。
6. 把subgraphoutputs重排为`0..5`。
7. 校验输入、输出全部使用请求的INT8或UINT8dtype。
8. 重新打包TFLiteflatbuffer并嵌入Ultralytics`metadata.json`。

如果不能得到完整的`0..5`集合，导出会失败，不会输出一个顺序不确定的模型。

### 7.5M55M1后处理输出索引

完成上述重排后，`GetOutputTensor(N)`与`PartitionedCall:N`的分支后缀一致。当前192×192、四分类模型的
输出ABI为：

| 索引 | 输出分支            | Shape        | 检测层级 | 含义       |
| ---- | ------------------- | ------------ | -------- | ---------- |
| 0    | `PartitionedCall:0` | `[1,576,64]` | stride8  | DFLbox     |
| 1    | `PartitionedCall:1` | `[1,144,64]` | stride16 | DFLbox     |
| 2    | `PartitionedCall:2` | `[1,36,64]`  | stride32 | DFLbox     |
| 3    | `PartitionedCall:3` | `[1,576,4]`  | stride8  | confidence |
| 4    | `PartitionedCall:4` | `[1,144,4]`  | stride16 | confidence |
| 5    | `PartitionedCall:5` | `[1,36,4]`   | stride32 | confidence |

M55M1示例工程的后处理宏应与该ABI对齐：

```cpp
#defineYOLOV8N_OD_STRIDE8_CONFIDENCE_TENSOR_INDEX(3)
#defineYOLOV8N_OD_STRIDE16_CONFIDENCE_TENSOR_INDEX(4)
#defineYOLOV8N_OD_STRIDE32_CONFIDENCE_TENSOR_INDEX(5)

#defineYOLOV8N_OD_STRIDE8_BOX_TENSOR_INDEX(0)
#defineYOLOV8N_OD_STRIDE16_BOX_TENSOR_INDEX(1)
#defineYOLOV8N_OD_STRIDE32_BOX_TENSOR_INDEX(2)
```

工程配置还需要同步当前模型的输入尺寸和类别数：

```cpp
#defineYOLOV8_OD_INPUT_TENSOR(192)
#defineYOLOV8N_OD_CLASS(4)
```

原厂示例中的`confidence=2,4,3`和`box=0,1,5`只匹配原厂模型的历史混排输出，不能用于本文导出器
固定为`0..5`顺序的新模型。更换输入尺寸或类别数时，应重新核对每个输出的Shape；三个尺度的anchor数分别为
`(H/8)×(W/8)`、`(H/16)×(W/16)`和`(H/32)×(W/32)`。

## 8.校准数据行为

校准DataLoader由`Exporter.get_int8_calibration_dataloader()`创建：

- 默认读取数据YAML的`val`split。
- `fraction=1.0`时遍历整个所选split。
- `fraction<1.0`时只使用对应比例。
- DataLoader使用`drop_last=True`；当batch大于1时，最后不足一个batch的数据会被丢弃。
- 当前LiteRTPTQ路径不设置固定图片上限。
- 少于300张图片会给出警告；建议选择有代表性的300～500张作为常规起点，再通过精度验证决定是否增加。

`RunningCalibration`的总数不是图片数量，而是：

```text
校准batch数×模型参与统计的算子数
```

例如：

```text
505241=1997个校准batch×253个算子
```

默认`batch=1`时，1997个batch基本等价于1997张校准图片。量化器启用
`experimental_preserve_all_tensors`是为了采集中间张量范围；相关内存警告是通用提示，不代表量化失败。

## 9.PC端后处理验证

新增[ultralytics/utils/postprocess_utils.py](../ultralytics/utils/postprocess_utils.py)，提供`decode_bbox()`。

使用前必须按每个输出自己的量化参数进行反量化：

```python
float_output=(quantized_output.astype("float32")-zero_point)*scale
```

随后按输出索引顺序传入：

```python
fromultralytics.utils.postprocess_utilsimportdecode_bbox

prediction=decode_bbox(
outputs,#3×boxfloatlogits+3×classfloatlogits
(1,3,192,192),
num_classes=nc,
)
```

`decode_bbox()`会完成：

1. 校验六个输出的数量、batch、anchor数和通道数。
2. 根据anchor数和输入分辨率推导三个stride。
3. 合并三个尺度的box和classlogits。
4. 执行DFL。
5. 创建anchors并调用`dist2bbox()`。
6. 对类别logits执行Sigmoid。
7. 返回标准`(B,4+nc,total_anchors)`、`xywh`格式预测。

NMS仍在调用方执行，未被固化到M55M1TFLite图中。

## 10.逐文件修改清单

| 文件                                           | 修改内容                                                     |
| ---------------------------------------------- | ------------------------------------------------------------ |
| `ultralytics/cfg/default.yaml`                 | 增加三个M55M1/LiteRT参数默认值                               |
| `ultralytics/cfg/__init__.py`                  | 注册三个布尔参数类型                                         |
| `ultralytics/engine/exporter.py`               | LiteRT参数白名单、约束校验、Head/C2f导出状态写入、六输出ONNX名称、两条PTQ路径 |
| `ultralytics/nn/modules/head.py`               | Detect六输出导出分支                                         |
| `ultralytics/nn/modules/block.py`              | C2f`forward_hw_optimized()`                                  |
| `ultralytics/utils/export/litert.py`           | INT8/UINT8转换、原生NHWC输入ABI、输入命名、输出重排、元数据嵌入 |
| `ultralytics/utils/export/tensorflow.py`       | onnx2tfINT8/UINT8I/O类型选择、I/O名称保留、per-tensorPTQ和版本兼容 |
| `ultralytics/utils/postprocess_utils.py`       | PC端六输出解码                                               |
| `run.py`                                       | M55M1默认导出参数、PTQCLI、校准参数和LiteRTCPU选择           |
| `tests/test_exports.py`                        | 参数注册、INT8/UINT8wrapper、M55M1TFLite图和导出后源模型状态验证 |
| `tests/test_python.py`                         | C2f导出状态和数值等价、训练反向传播、六输出解码及run.py参数映射测试 |
| `docs/en/integrations/litert.md`               | LiteRT参数、M55M1用法和PC解码示例                            |
| `docs/macros/export-args.md`                   | 公共导出参数说明                                             |
| `docs/en/reference/utils/postprocess_utils.md` | PC后处理API参考                                              |
| `docs/en/reference/utils/export/litert.md`     | LiteRT新增导出API参考                                        |
| `mkdocs.yml`                                   | 注册新增后处理API文档                                        |

## 11.验证结果

### 11.1自动化测试

覆盖的关键测试包括：

- `test_litert_mcu_export_arguments`
- `test_litert_quantized_wrapper`
- `test_export_litert_m55m1`
- `test_mcu_optimized_c2f_matches_fused_forward`
- `test_separate_detect_outputs_decode_to_standard_predictions`
- `test_run_export_ptq_arguments`

测试检查：

- 参数注册和布尔类型校验。
- C2f优化路径与融合官方路径数值一致。
- C2f硬件路径和Detect六输出仅在`export=True`时启用；训练反向传播和普通eval保持官方路径。
- 六输出能够恢复成标准Detect推理结果。
- `--quantize`映射为`quantize=8`。
- LiteRT自动使用CPU。
- `--uint8_io_dtype`未配合`--quantize`时拒绝导出。
- INT8/UINT8模型筛选、六输出重排和metadata嵌入。
- 输入tensor和SignatureDef均使用名称`images`。
- INT8/UINT8输入均为NHWC，输入路径不存在布局Transpose。
- INT8M55M1TFLite无`SPLIT`算子。

### 11.2真实模型导出

使用`runs/detect/train/weights/best.pt`、`imgsz=192`完成两条真实导出：

| 产物                | 输入                          | 输入侧首算子   | 输出                       | Split检查 |
| ------------------- | ----------------------------- | -------------- | -------------------------- | --------- |
| `best_int8.tflite`  | `images`:INT8`(1,192,192,3)`  | `PAD→CONV_2D`  | 六个INT8输出，3box+3class  | 无`SPLIT` |
| `best_uint8.tflite` | `images`:UINT8`(1,192,192,3)` | `QUANTIZE→PAD` | 六个UINT8输出，3box+3class | 无`SPLIT` |

六输出顺序和形状已经通过`ai_edge_litert.Interpreter`检查。真实导出、Python编译检查、目标测试、
`gitdiff--check`和参考文档生成均通过。

### 11.3M55M1板端验证

| 日期       | 修改与验证结果                                               |
| ---------- | ------------------------------------------------------------ |
| 2026-07-15 | INT8/UINT8模型改为原生NHWC输入，入口`Transpose`消失；详细实现和图结构见第17章。 |
| 2026-07-16 | 按第7.5节的输出分支编号修改六个MCU宏，`tensorsizenotmatch`和满屏框消失，识别结果恢复正常。 |

沿用原厂输出宏时，stride8confidence会错误读取当前模型的输出2，即`[1,36,64]`的stride32box。
对于四分类模型，`36×64=576×4`，错误张量的字节数恰好通过stride8confidence的尺寸检查，DFL
数据随后被当成分类置信度，产生大量假框。处理stride32时又把`[1,576,4]`当成`[1,36,4]`，最终触发
`CalDetectionBox():errortensorsizenotmatch`。按`confidence=3,4,5`、`box=0,1,2`修正宏并重新
编译固件后，两种现象均消失。

## 12.推荐使用方式

### 12.1M55M1默认INT8

```bash
pythonrun.py--weights=runs/detect/train/weights/best.pt\
export--formatlitert--imgsz192--quantize\
--datapath/to/dataset.yaml--fraction0.2
```

如果校准集约有2000张图片，`fraction=0.2`会使用约400张。最终应使用与部署摄像头、光照和目标分布一致
的数据，并比较FP32与INT8的验证指标。

### 12.2明确需要UINT8边界的运行时

```bash
pythonrun.py--weights=runs/detect/train/weights/best.pt\
export--formatlitert--imgsz192--quantize--uint8_io_dtype\
--datapath/to/dataset.yaml--fraction0.2
```

### 12.3直接调用PythonAPI

```python
fromultralyticsimportYOLO

model=YOLO("runs/detect/train/weights/best.pt")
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

## 13.依赖和平台

标准LiteRT导出依赖：

- `litert-torch>=0.9.0`
- `ai-edge-litert>=2.1.4`
- 静态或动态量化时需要`ai-edge-quantizer>=0.6.0`

M55M1六输出静态PTQ的INT8和UINT8路径都需要TensorFlow、onnx2tf、ONNX、onnxruntime、flatbuffers等
TensorFlow导出依赖。Exporter会通过Ultralytics依赖检查尝试安装缺失包。

当前LiteRT导出支持Linuxx86和macOS；M55M1的真实验证在Linuxx86、Python3.12环境完成。生成的
TFLite仍需使用新唐提供的M55M1/Ethos-U55配置和Vela工具链完成离线编译，Vela编译及MCU固件集成不在
本仓库导出代码范围内。

## 14.已知限制

- 六输出只支持具有三个Detect特征层级的检测模型。
- 六输出不支持图内NMS，必须在MCU或主机侧后处理。
- end-to-endDetect分支会被关闭。
- M55M1INT8/UINT8静态PTQ均为ONNX→onnx2tf路径，输入固定为名为`images`的NHWC张量。
- UINT8与INT8只改变边界dtype，不改变输入布局和六输出顺序。
- 输出重排依赖onnx2tf保留的输出序号；序号不完整时导出会主动失败。
- 校准默认遍历所选split的全部数据，超大校准集应通过`fraction`控制。
- `experimental_preserve_all_tensors`会增加校准阶段内存使用，这是收集中间张量范围的预期行为。
- 目前只验证了batch1的M55M1部署接口。

## 15.回退和兼容

如果需要恢复官方LiteRT图结构，可直接关闭两个M55M1图参数：

```bash
pythonrun.py--weights=model.ptexport--formatlitert\
--no_separate_outputs--no_export_hw_optimized
```

通过核心PythonAPI导出时，`separate_outputs=False`、`export_hw_optimized=False`和
`uint8_io_dtype=False`本来就是默认值。因此除M55M1专用`run.py`默认行为外，官方调用方式保持兼容。

## 16.关键代码修改前后对比

本节记录前两阶段适配：“修改前”来自`official-latest@344ce86667693149baad3150218db2f84db218b7`，
“修改后”来自`deve@9d20bc1c44fd28d9018854297daf4efd351a8914`。后续原生NHWC输入修复见第17章。为便于阅读，
只省略与M55M1无关且前后完全相同的上下文。

代码块使用通用`diff`配色：以`-`开头的是修改前代码，通常显示为红色背景；以`+`开头的是修改后代码，
通常显示为绿色背景。实际色彩由GitHub、VSCode或MkDocs的当前主题决定。`-`/`+`是对比标记，不属于可执行
源码；复制代码时应去掉行首标记。

### 16.1导出配置参数

文件：`ultralytics/cfg/default.yaml`

修改前：

```diff
-workspace:#(float,optional)engine(TensorRT)only
-nms:False#(bool)fuseNMSintoexportedmodelwhenbackendsupports
-
-#Hyperparameters
```

修改后：

```diff
+workspace:#(float,optional)engine(TensorRT)only
+nms:False#(bool)fuseNMSintoexportedmodelwhenbackendsupports
+separate_outputs:False#LiteRTdetectonly;export3boxand3classtensors
+export_hw_optimized:False#LiteRTonly;replaceC2fsplitwithparallelconvolutions
+uint8_io_dtype:False#LiteRTstaticPTQonly;useUINT8insteadofINT8I/O
+
+#Hyperparameters
```

文件：`ultralytics/cfg/__init__.py`

修改前：

```diff
-CFG_BOOL_KEYS=frozenset(
-{
-#...otherbooleankeys...
-"end2end",
-"cls_remap",
-}
-)
```

修改后：

```diff
+CFG_BOOL_KEYS=frozenset(
+{
+#...otherbooleankeys...
+"end2end",
+"cls_remap",
+"separate_outputs",
+"export_hw_optimized",
+"uint8_io_dtype",
+}
+)
```

### 16.2LiteRT参数白名单和约束

文件：`ultralytics/engine/exporter.py`

修改前：

```diff
-["LiteRT","litert",".tflite",True,False,
-["batch","quantize","data","fraction"],"litert"]
```

修改后：

```diff
+[
+"LiteRT",
+"litert",
+".tflite",
+True,
+False,
+[
+"batch",
+"quantize",
+"data",
+"fraction",
+"separate_outputs",
+"export_hw_optimized",
+"uint8_io_dtype",
+],
+"litert",
+]
```

修改前没有M55M1参数校验，完成通用格式检查后直接继续处理模型：

```diff
-validate_args(fmt,self.args,fmt_keys)
-#...checksforotherexportformats...
-ifnothasattr(model,"names"):
-model.names=default_class_names()
```

修改后增加：

```diff
+validate_args(fmt,self.args,fmt_keys)
+#...checksforotherexportformats...
+ifself.args.separate_outputs:
+head=model.model[-1]
+ifmodel.task!="detect"ornotisinstance(head,Detect)orhead.nl!=3:
+raiseValueError(
+"'separate_outputs=True'requiresadetectionmodel"
+"withathree-levelDetecthead."
+)
+ifself.args.nms:
+raiseValueError(
+"'separate_outputs=True'exportsrawheadtensors"
+"andisincompatiblewith'nms=True'."
+)
+ifgetattr(model,"end2end",False):
+model.end2end=False
+LOGGER.warning(
+"Separate-outputexportrequirestheone-to-manyDetecthead,"
+"disablingend2endmode."
+)
+ifself.args.uint8_io_dtypeandself.args.quantize!=8:
+raiseValueError(
+"'uint8_io_dtype=True'requiresLiteRTstaticPTQwith'quantize=8'."
+)
+ifnothasattr(model,"names"):
+model.names=default_class_names()
```

### 16.3DetectHead六输出

文件：`ultralytics/nn/modules/head.py`

修改前的类状态不包含`separate_outputs`：

```diff
-dynamic=False
-export=False
-format=None
-max_det=300
-agnostic_nms=False
-shape=None
-anchors=torch.empty(0)
-strides=torch.empty(0)
-legacy=False
-xyxy=False
```

修改后增加：

```diff
+dynamic=False
+export=False
+format=None
+max_det=300
+agnostic_nms=False
+shape=None
+anchors=torch.empty(0)
+strides=torch.empty(0)
+legacy=False
+xyxy=False
+separate_outputs=False
```

修改前的`Detect.forward()`：

```diff
-defforward(self,x:list[torch.Tensor]):
-preds=self.forward_head(x,**self.one2many)
-ifself.end2end:
-x_detach=[xi.detach()forxiinx]
-one2one=self.forward_head(x_detach,**self.one2one)
-preds={"one2many":preds,"one2one":one2one}
-ifself.training:
-returnpreds
-y=self._inference(preds["one2one"]ifself.end2endelsepreds)
-ifself.end2end:
-y=self.postprocess(y.permute(0,2,1))
-returnyifself.exportelse(y,preds)
```

修改后的`Detect.forward()`：

```diff
+defforward(self,x:list[torch.Tensor]):
+ifself.exportandself.separate_outputs:
+boxes=[
+self.one2many["box_head"][i](x[i]).flatten(2).transpose(1,2)
+foriinrange(self.nl)
+]
+scores=[
+self.one2many["cls_head"][i](x[i]).flatten(2).transpose(1,2)
+foriinrange(self.nl)
+]
+returnboxes+scores
+preds=self.forward_head(x,**self.one2many)
+ifself.end2end:
+x_detach=[xi.detach()forxiinx]
+one2one=self.forward_head(x_detach,**self.one2one)
+preds={"one2many":preds,"one2one":one2one}
+ifself.training:
+returnpreds
+y=self._inference(preds["one2one"]ifself.end2endelsepreds)
+ifself.end2end:
+y=self.postprocess(y.permute(0,2,1))
+returnyifself.exportelse(y,preds)
```

### 16.4C2f无Split路径

文件：`ultralytics/nn/modules/block.py`

修改前只有标准`forward()`和`forward_split()`：

```diff
-defforward(self,x:torch.Tensor)->torch.Tensor:
-y=list(self.cv1(x).chunk(2,1))
-y.extend(m(y[-1])forminself.m)
-returnself.cv2(torch.cat(y,1))
-
-defforward_split(self,x:torch.Tensor)->torch.Tensor:
-y=self.cv1(x).split((self.c,self.c),1)
-y=[y[0],y[1]]
-y.extend(m(y[-1])forminself.m)
-returnself.cv2(torch.cat(y,1))
```

修改后保留`forward_split()`，并给标准`forward()`增加导出状态分流，再增加硬件优化实现：

```diff
+export=False
+export_hw_optimized=False
+
+defforward(self,x:torch.Tensor)->torch.Tensor:
+ifself.exportandself.export_hw_optimized:
+returnself.forward_hw_optimized(x)
+y=list(self.cv1(x).chunk(2,1))
+y.extend(m(y[-1])forminself.m)
+returnself.cv2(torch.cat(y,1))
+
+defforward_hw_optimized(self,x:torch.Tensor)->torch.Tensor:
+"""RunfusedC2fwithtwoparallelconvolutionsinsteadofachannelsplit."""
+ifnothasattr(self,"cv1_1"):
+ifhasattr(self.cv1,"bn"):
+raiseRuntimeError(
+"C2f.forward_hw_optimized()requiresafusedmodel"
+)
+conv=self.cv1.conv
+kwargs={
+"kernel_size":conv.kernel_size,
+"stride":conv.stride,
+"padding":conv.padding,
+"dilation":conv.dilation,
+"groups":conv.groups,
+"bias":True,
+"padding_mode":conv.padding_mode,
+}
+self.cv1_1=(
+nn.Conv2d(conv.in_channels,self.c,**kwargs)
+.to(device=conv.weight.device,dtype=conv.weight.dtype)
+.requires_grad_(False)
+)
+self.cv1_2=(
+nn.Conv2d(conv.in_channels,self.c,**kwargs)
+.to(device=conv.weight.device,dtype=conv.weight.dtype)
+.requires_grad_(False)
+)
+withtorch.no_grad():
+self.cv1_1.weight.copy_(conv.weight[:self.c])
+self.cv1_2.weight.copy_(conv.weight[self.c:])
+self.cv1_1.bias.copy_(conv.bias[:self.c])
+self.cv1_2.bias.copy_(conv.bias[self.c:])
+y=[self.cv1.act(self.cv1_1(x)),self.cv1.act(self.cv1_2(x))]
+y.extend(m(y[-1])forminself.m)
+returnself.cv2(torch.cat(y,1))
```

### 16.5Exporter把参数写入导出副本

文件：`ultralytics/engine/exporter.py`

修改前：

```diff
-ifisinstance(m,(Detect,RTDETRDecoder)):
-m.dynamic=self.args.dynamic
-m.export=True
-m.format=self.args.format
-#...commonDetectsetup...
-elifisinstance(m,C2f)andnotis_tf_format:
-m.forward=m.forward_split
```

修改后：

```diff
+ifisinstance(m,(Detect,RTDETRDecoder)):
+m.dynamic=self.args.dynamic
+m.export=True
+m.format=self.args.format
+ifisinstance(m,Detect):
+m.separate_outputs=self.args.separate_outputs
+#...commonDetectsetup...
+elifisinstance(m,C2f):
+m.export=True
+m.export_hw_optimized=self.args.export_hw_optimized
+ifnotm.export_hw_optimizedandnotis_tf_format:
+m.forward=m.forward_split
```

### 16.6ONNX六输出名称

文件：`ultralytics/engine/exporter.py`

修改前：

```diff
-output_names=(
-["output0","output1"]
-ifself.model.task=="segment"
-else["output0"]
-)
```

修改后：

```diff
+output_names=(
+[f"output{i}"foriinrange(6)]
+ifself.args.separate_outputs
+else["output0","output1"]
+ifself.model.task=="segment"
+else["output0"]
+)
```

### 16.7INT8模型边界类型

文件：`ultralytics/utils/export/litert.py`

修改前，静态量化始终把模型输入和输出排除在量化recipe之外，因此图边界保持FP32：

```diff
-qt.load_quantization_recipe(
-recipe.static_wi8_ai8()ifstatic_int8elserecipe.static_wi8_ai16()
-)
-foropin(qtyping.TFLOperationName.INPUT,qtyping.TFLOperationName.OUTPUT):
-qt.update_quantization_recipe(
-regex=".*",
-operation_name=op,
-algorithm_key=recipe.AlgorithmName.NO_QUANTIZE,
-)
-result=qt.calibrate({"serving_default":calib_samples})
-qt.quantize(calibration_result=result).export_model(
-str(tflite_file),overwrite=True
-)
```

修改后，普通导出仍保持FP32边界，但M55M1六输出静态INT8路径保留INT8模型I/O：

```diff
+qt.load_quantization_recipe(
+recipe.static_wi8_ai8()ifstatic_int8elserecipe.static_wi8_ai16()
+)
+ifnot(static_int8andseparate_outputs):
+foropin(
+qtyping.TFLOperationName.INPUT,
+qtyping.TFLOperationName.OUTPUT,
+):
+qt.update_quantization_recipe(
+regex=".*",
+operation_name=op,
+algorithm_key=recipe.AlgorithmName.NO_QUANTIZE,
+)
+result=qt.calibrate({"serving_default":calib_samples})
+qt.quantize(calibration_result=result).export_model(
+str(tflite_file),overwrite=True
+)
```

### 16.8LiteRTINT8/UINT8导出分流

文件：`ultralytics/engine/exporter.py`

修改前，LiteRT只有`litert_torch`路径：

```diff
-fromultralytics.utils.export.litertimporttorch2litert
-
-returntorch2litert(
-self.model,
-self.im,
-self.file,
-quantize=self.args.quantize,
-calibration_dataset=self.get_int8_calibration_dataloader(prefix)
-ifself.args.quantizein{8,"w8a16"}
-elseNone,
-metadata=self.metadata,
-prefix=prefix,
-)
```

修改后增加UINT8的ONNX→onnx2tf分支，默认INT8路径保持`litert_torch`：

```diff
+fromultralytics.utils.export.litertimportonnx2litert_uint8,torch2litert
+
+ifself.args.uint8_io_dtype:
+self.args.simplify=True
+returnonnx2litert_uint8(
+self.export_onnx(),
+self.file,
+images=self.get_int8_calibration_images(prefix),
+metadata=self.metadata,
+prefix=prefix,
+)
+
+returntorch2litert(
+self.model,
+self.im,
+self.file,
+quantize=self.args.quantize,
+calibration_dataset=self.get_int8_calibration_dataloader(prefix)
+ifself.args.quantizein{8,"w8a16"}
+elseNone,
+metadata=self.metadata,
+prefix=prefix,
+)
```

同时新增校准图片收集方法，把DataLoader的NCHWuint8图片转换为onnx2tf使用的BHWCfloat32：

```diff
+defget_int8_calibration_images(self,prefix="")->np.ndarray:
+images=[
+batch["img"]
+forbatchinself.get_int8_calibration_dataloader(prefix)
+]
+return(
+torch.nn.functional.interpolate(
+torch.cat(images,0).float(),size=self.imgsz
+)
+.permute(0,2,3,1)
+.numpy()
+.astype(np.float32)
+)
```

### 16.9onnx2tfI/O类型选择

文件：`ultralytics/utils/export/tensorflow.py`

修改前的函数签名和转换调用：

```diff
-defonnx2saved_model(
-onnx_file:str,
-output_dir:Path|str,
-quantize:int|str|None=None,
-images:np.ndarray|None=None,
-disable_group_convolution:bool=False,
-cuda:bool=False,
-prefix:str="",
-):
-#...prepareTensorFlowandcalibrationdata...
-keras_model=onnx2tf.convert(
-input_onnx_file_path=onnx_file,
-output_folder_path=str(output_dir),
-not_use_onnxsim=True,
-verbosity="error",
-output_integer_quantized_tflite=use_int8,
-custom_input_op_name_np_data_path=np_data,
-enable_batchmatmul_unfold=notuse_int8,
-output_signaturedefs=True,
-disable_group_convolution=disable_group_convolution,
-)
```

修改后增加`uint8_io_dtype`，并兼容onnx2tf新旧参数名称：

```diff
+defonnx2saved_model(
+onnx_file:str,
+output_dir:Path|str,
+quantize:int|str|None=None,
+images:np.ndarray|None=None,
+uint8_io_dtype:bool=False,
+disable_group_convolution:bool=False,
+cuda:bool=False,
+prefix:str="",
+):
+#...prepareTensorFlowandcalibrationdata...
+io_quant_dtype="uint8"ifuint8_io_dtypeelse"int8"
+quant_dtype_args=(
+{
+"input_quant_dtype":io_quant_dtype,
+"output_quant_dtype":io_quant_dtype,
+}
+if"input_quant_dtype"ininspect.signature(onnx2tf.convert).parameters
+else{"input_output_quant_dtype":io_quant_dtype}
+)
+keras_model=onnx2tf.convert(
+input_onnx_file_path=onnx_file,
+output_folder_path=str(output_dir),
+not_use_onnxsim=True,
+verbosity="error",
+output_integer_quantized_tflite=use_int8,
+quant_type="per-tensor"ifuint8_io_dtypeelse"per-channel",
+copy_onnx_input_output_names_to_tflite=uint8_io_dtype,
+custom_input_op_name_np_data_path=np_data,
+enable_batchmatmul_unfold=notuse_int8,
+output_signaturedefs=True,
+disable_group_convolution=disable_group_convolution,
+**quant_dtype_args,
+)
```

### 16.10UINT8文件筛选和六输出重排

文件：`ultralytics/utils/export/litert.py`

修改前不存在UINT8专用导出和重排函数。

修改后新增：

```diff
+def_reorder_separated_outputs(file:Path)->None:
+importflatbuffers
+fromtensorflow.lite.pythonimportschema_py_generatedasschema
+
+model=schema.ModelT.InitFromObj(
+schema.Model.GetRootAsModel(file.read_bytes(),0)
+)
+subgraph=model.subgraphs[0]
+
+defoutput_index(tensor_index:int)->int:
+name=subgraph.tensors[tensor_index].name
+name=name.decode()ifisinstance(name,bytes)elsename
+match=re.search(r":(\d+)$",name)
+returnint(match.group(1))ifmatchelse-1
+
+output_indices=[
+output_index(tensor_index)fortensor_indexinsubgraph.outputs
+]
+ifset(output_indices)!=set(range(6)):
+raiseRuntimeError(
+"CannotrestoreseparatedoutputorderfromTFLitetensornames:"
+f"{output_indices}."
+)
+subgraph.outputs=[
+tensorfor_,tensorinsorted(zip(output_indices,subgraph.outputs))
+]
+builder=flatbuffers.Builder(0)
+packed_model=model.Pack(builder)
+builder.Finish(packed_model,file_identifier=b"TFL3")
+file.write_bytes(builder.Output())
+
+
+defonnx2litert_uint8(
+onnx_file:str|Path,
+file:str|Path,
+images,
+metadata:dict|None,
+prefix:str,
+)->Path:
+importnumpyasnp
+fromultralytics.utils.export.tensorflowimportonnx2saved_model
+
+file=Path(file)
+output_file=file.with_name(f"{file.stem}_uint8.tflite")
+withtempfile.TemporaryDirectory(
+prefix=f"{file.stem}_uint8_",dir=file.parent
+)astemp_dir:
+output_dir=Path(temp_dir)/"saved_model"
+onnx2saved_model(
+str(onnx_file),
+output_dir,
+quantize=8,
+images=images,
+uint8_io_dtype=True,
+prefix=prefix,
+)
+fromai_edge_litert.interpreterimportInterpreter
+
+uint8_models=[]
+forcandidateinoutput_dir.rglob("*.tflite"):
+interpreter=Interpreter(model_path=str(candidate))
+interpreter.allocate_tensors()
+details=(
+interpreter.get_input_details()
++interpreter.get_output_details()
+)
+ifdetailsandall(item["dtype"]==np.uint8foritemindetails):
+uint8_models.append(candidate)
+iflen(uint8_models)!=1:
+raiseRuntimeError(
+f"ExpectedoneUINT8LiteRTmodel,butfound"
+f"{len(uint8_models)}in'{output_dir}'."
+)
+shutil.copy2(uint8_models[0],output_file)
+if(metadataor{}).get("args",{}).get("separate_outputs",False):
+_reorder_separated_outputs(output_file)
+_embed_metadata(output_file,metadata)
+returnoutput_file
```

### 16.11`run.py`导出接口和CLI

修改前，`YoloDetector.export()`不接受量化或M55M1参数：

```diff
-defexport(self,f="onnx",batch=1,dynamic=False,imgsz=(1920,1080)):
-iff=="rknn":
-self.model.export(
-format=f,
-dynamic=dynamic,
-batch=batch,
-imgsz=imgsz,
-device=self.device,
-name="rk3588",
-)
-self.model.export(
-format=f,
-dynamic=dynamic,
-batch=batch,
-imgsz=imgsz,
-device=self.device,
-)
```

修改后：

```diff
+defexport(
+self,
+f="onnx",
+batch=1,
+dynamic=False,
+imgsz=(1920,1080),
+quantize=False,
+data=None,
+fraction=1.0,
+separate_outputs=True,
+export_hw_optimized=True,
+uint8_io_dtype=False,
+device=None,
+):
+ifuint8_io_dtypeandnotquantize:
+raiseValueError("--uint8_io_dtyperequires--quantize")
+
+is_litert=f.lower()in{"litert","tflite","tfjs"}
+export_kwargs={
+"format":f,
+"dynamic":dynamic,
+"batch":batch,
+"imgsz":imgsz,
+"device":"cpu"ifis_litertelsedeviceorself.device,
+"quantize":8ifquantizeelseNone,
+"data":data,
+"fraction":fraction,
+}
+ifis_litert:
+export_kwargs.update(
+separate_outputs=separate_outputs,
+export_hw_optimized=export_hw_optimized,
+uint8_io_dtype=uint8_io_dtype,
+)
+elifuint8_io_dtype:
+raiseValueError(
+"--uint8_io_dtypeisonlysupportedforLiteRTexport"
+)
+iff=="rknn":
+export_kwargs["name"]="rk3588"
+self.model.export(**export_kwargs)
```

`official-latest` 的 CLI 中虽然存在三个占位参数，但使用了无效的 `type=bool` 与 `action=store_false` 组合，
也没有把解析结果传给 `YoloDetector.export()`：

```diff
- export_parser.add_argument(
-     "--separate_outputs",
-     type=bool,
-     action="store_false",
- )
- export_parser.add_argument(
-     "--export_hw_optimized",
-     type=bool,
-     action="store_false",
- )
- export_parser.add_argument(
-     "--uint8_io_dtype",
-     type=bool,
-     action="store_false",
- )
-
- # Parsed values were not forwarded.
- model.export(
-     args.format,
-     batch=args.batch,
-     dynamic=args.dynamic,
-     imgsz=args.imgsz,
- )
```

修改后使用标准布尔开关，并增加 PTQ 校准参数：

```diff
+ export_parser.add_argument("--quantize", action="store_true")
+ export_parser.add_argument("--data", type=str, default=None)
+ export_parser.add_argument("--fraction", type=float, default=1.0)
+
+ separate_outputs_group = export_parser.add_mutually_exclusive_group()
+ separate_outputs_group.add_argument(
+     "--separate_outputs",
+     dest="separate_outputs",
+     action="store_true",
+ )
+ separate_outputs_group.add_argument(
+     "--no_separate_outputs",
+     dest="separate_outputs",
+     action="store_false",
+ )
+ export_parser.set_defaults(separate_outputs=True)
+
+ hw_optimized_group = export_parser.add_mutually_exclusive_group()
+ hw_optimized_group.add_argument(
+     "--export_hw_optimized",
+     dest="export_hw_optimized",
+     action="store_true",
+ )
+ hw_optimized_group.add_argument(
+     "--no_export_hw_optimized",
+     dest="export_hw_optimized",
+     action="store_false",
+ )
+ export_parser.set_defaults(export_hw_optimized=True)
+
+ export_parser.add_argument("--uint8_io_dtype", action="store_true")
+ export_parser.add_argument(
+     "--device",
+     type=str,
+     default=argparse.SUPPRESS,
+ )
+
+ model.export(
+     args.format,
+     batch=args.batch,
+     dynamic=args.dynamic,
+     imgsz=args.imgsz,
+     quantize=args.quantize,
+     data=args.data,
+     fraction=args.fraction,
+     separate_outputs=args.separate_outputs,
+     export_hw_optimized=args.export_hw_optimized,
+     uint8_io_dtype=args.uint8_io_dtype,
+     device=args.device,
+ )
```

### 16.12 PC 后处理文件

文件：`ultralytics/utils/postprocess_utils.py`

修改前该文件不存在。

修改后新增的核心实现：

```diff
+ def decode_bbox(
+     preds: Sequence[torch.Tensor],
+     img_shape: Sequence[int],
+     device: torch.device | str | None = None,
+     num_classes: int | None = None,
+ ) -> torch.Tensor:
+     if len(preds) != 6:
+         raise ValueError(
+             f"Expected 6 separated Detect outputs, but received {len(preds)}."
+         )
+     if len(img_shape) < 2:
+         raise ValueError(
+             "Expected an image shape ending in (height, width), but received "
+             f"{tuple(img_shape)}."
+         )
+
+     first = preds[0]
+     target_device = device or (
+         first.device if isinstance(first, torch.Tensor) else "cpu"
+     )
+     outputs = [torch.as_tensor(pred, device=target_device) for pred in preds]
+     if any(pred.ndim != 3 for pred in outputs):
+         raise ValueError(
+             "Expected every output to have shape (B, A, C), but got "
+             f"{[tuple(x.shape) for x in outputs]}."
+         )
+     if any(not torch.is_floating_point(pred) for pred in outputs):
+         raise ValueError(
+             "Separated outputs must be dequantized to floating point "
+             "before decoding."
+         )
+
+     boxes, scores = outputs[:3], outputs[3:]
+     batch_sizes = {pred.shape[0] for pred in outputs}
+     reg_channels = {pred.shape[2] for pred in boxes}
+     class_channels = {pred.shape[2] for pred in scores}
+     if (
+         len(batch_sizes) != 1
+         or len(reg_channels) != 1
+         or len(class_channels) != 1
+     ):
+         raise ValueError(
+             f"Inconsistent separated output shapes: "
+             f"{[tuple(x.shape) for x in outputs]}."
+         )
+     reg_channels = reg_channels.pop()
+     inferred_classes = class_channels.pop()
+     if reg_channels % 4:
+         raise ValueError(
+             f"Box output channels must be divisible by 4, "
+             f"but received {reg_channels}."
+         )
+     if num_classes is not None and inferred_classes != num_classes:
+         raise ValueError(
+             f"Expected {num_classes} class channels, "
+             f"but received {inferred_classes}."
+         )
+
+     height, width = int(img_shape[-2]), int(img_shape[-1])
+     levels = []
+     for box, score in zip(boxes, scores):
+         if box.shape[1] != score.shape[1]:
+             raise ValueError(
+                 f"Box and class anchor counts differ: "
+                 f"{box.shape[1]} and {score.shape[1]}."
+             )
+         stride = round(math.sqrt(height * width / box.shape[1]))
+         if stride < 1 or (height // stride) * (width // stride) != box.shape[1]:
+             raise ValueError(
+                 f"Cannot infer a valid feature stride from {box.shape[1]} "
+                 f"anchors and {(height, width)} input."
+             )
+         levels.append((stride, box, score))
+     levels.sort(key=lambda x: x[0])
+
+     box = (
+         torch.cat([level[1] for level in levels], 1)
+         .transpose(1, 2)
+         .contiguous()
+     )
+     score = (
+         torch.cat([level[2] for level in levels], 1)
+         .transpose(1, 2)
+         .contiguous()
+     )
+     reg_max = reg_channels // 4
+     features = [
+         box.new_zeros((1, 1, height // stride, width // stride))
+         for stride, _, _ in levels
+     ]
+     anchors, strides = (
+         x.transpose(0, 1)
+         for x in make_anchors(features, [x[0] for x in levels], 0.5)
+     )
+     dfl = (
+         DFL(reg_max).to(device=box.device, dtype=box.dtype)
+         if reg_max > 1
+         else torch.nn.Identity()
+     )
+     dbox = (
+         dist2bbox(dfl(box), anchors.unsqueeze(0), xywh=True, dim=1)
+         * strides
+     )
+     return torch.cat((dbox, score.sigmoid()), 1)
```

## 17. 原生 NHWC 输入修复代码对比

本章记录 `9d20bc1c4` 到 `cee59a251` 的输入 ABI 修复。背景颜色规则与第 16 章相同：红色 `-` 为修复前，
绿色 `+` 为修复后。

### 17.1 导出图入口

修复前，M55M1 默认 INT8 仍走 `litert_torch`，TFLite 对外暴露 NCHW 输入并在入口执行布局转换：

```diff
- serving_default_args_0: INT8 (1, 3, 192, 192)
-     → TRANSPOSE
-     → PAD
-     → CONV_2D
```

修复后，INT8 与 UINT8 都通过 onnx2tf 生成原生 NHWC 图，并统一输入名：

```diff
+ images: INT8/UINT8 (1, 192, 192, 3)
+     → [optional boundary QUANTIZE for UINT8]
+     → PAD
+     → CONV_2D
```

### 17.2 Exporter 路由

文件：`ultralytics/engine/exporter.py`

修复前只有 UINT8 使用 onnx2tf，默认 INT8 继续使用 `litert_torch`：

```diff
- from ultralytics.utils.export.litert import onnx2litert_uint8, torch2litert
-
- if self.args.uint8_io_dtype:
-     self.args.simplify = True
-     return onnx2litert_uint8(
-         self.export_onnx(),
-         self.file,
-         images=self.get_int8_calibration_images(prefix),
-         metadata=self.metadata,
-         prefix=prefix,
-     )
```

修复后，六输出静态 INT8 和显式 UINT8 都进入统一的 onnx2tf PTQ 路径：

```diff
+ from ultralytics.utils.export.litert import (
+     onnx2litert_quantized,
+     torch2litert,
+ )
+
+ if self.args.uint8_io_dtype or (
+     self.args.separate_outputs and self.args.quantize == 8
+ ):
+     self.args.simplify = True
+     return onnx2litert_quantized(
+         self.export_onnx(),
+         self.file,
+         images=self.get_int8_calibration_images(prefix),
+         metadata=self.metadata,
+         prefix=prefix,
+         uint8_io_dtype=self.args.uint8_io_dtype,
+     )
```

普通 `separate_outputs=False` 的 LiteRT 导出仍保留官方 `litert_torch` 路径，不受此修改影响。

### 17.3 统一 INT8/UINT8 转换函数

文件：`ultralytics/utils/export/litert.py`

修复前函数只筛选 UINT8 模型：

```diff
- def onnx2litert_uint8(
-     onnx_file: str | Path,
-     file: str | Path,
-     images,
-     metadata: dict | None,
-     prefix: str,
- ) -> Path:
-     file = Path(file)
-     output_file = file.with_name(f"{file.stem}_uint8.tflite")
-     # onnx2saved_model(..., uint8_io_dtype=True)
-     # Select the only model whose inputs and outputs are np.uint8.
```

修复后按 `uint8_io_dtype` 选择 INT8 或 UINT8，并强制 M55M1 使用 per-tensor PTQ、保留 ONNX I/O 名称：

```diff
+ def onnx2litert_quantized(
+     onnx_file: str | Path,
+     file: str | Path,
+     images,
+     metadata: dict | None,
+     prefix: str,
+     uint8_io_dtype: bool = False,
+ ) -> Path:
+     file = Path(file)
+     io_dtype = np.uint8 if uint8_io_dtype else np.int8
+     quant_tag = "uint8" if uint8_io_dtype else "int8"
+     output_file = file.with_name(f"{file.stem}_{quant_tag}.tflite")
+     onnx2saved_model(
+         str(onnx_file),
+         output_dir,
+         quantize=8,
+         images=images,
+         uint8_io_dtype=uint8_io_dtype,
+         preserve_io_names=True,
+         per_tensor_quantization=True,
+         prefix=prefix,
+     )
+     # Select exactly one model whose input and outputs use io_dtype.
+     _finalize_mcu_model(output_file, metadata, io_dtype)
+     _embed_metadata(output_file, metadata)
+     return output_file
```

### 17.4 输入命名、布局和输入路径校验

修复前只有六输出重排：

```diff
- def _reorder_separated_outputs(file: Path) -> None:
-     # Parse PartitionedCall:0..5 and reorder subgraph.outputs.
```

修复后把输入 ABI 与输出 ABI 放在同一个 FlatBuffer finalize 步骤中：

```diff
+ def _finalize_mcu_model(
+     file: Path,
+     metadata: dict | None,
+     io_dtype,
+ ) -> None:
+     model = schema.ModelT.InitFromObj(
+         schema.Model.GetRootAsModel(file.read_bytes(), 0)
+     )
+     subgraph = model.subgraphs[0]
+     if len(subgraph.inputs) != 1:
+         raise RuntimeError(
+             f"Expected one LiteRT model input, but found {len(subgraph.inputs)}."
+         )
+
+     input_index = subgraph.inputs[0]
+     subgraph.tensors[input_index].name = b"images"
+     for signature in model.signatureDefs or []:
+         for signature_input in signature.inputs or []:
+             if signature_input.tensorIndex == input_index:
+                 signature_input.name = b"images"
+
+     boundary_tensors = {input_index}
+     boundary_ops = {
+         schema.BuiltinOperator.QUANTIZE,
+         schema.BuiltinOperator.DEQUANTIZE,
+         schema.BuiltinOperator.CAST,
+     }
+     for op in subgraph.operators:
+         if any(index in boundary_tensors for index in op.inputs):
+             op_code = model.operatorCodes[op.opcodeIndex].builtinCode
+             if op_code == schema.BuiltinOperator.TRANSPOSE:
+                 raise RuntimeError(
+                     "M55M1 LiteRT input must be native NHWC, "
+                     "but its input path contains TRANSPOSE."
+                 )
+             if op_code in boundary_ops:
+                 boundary_tensors.update(op.outputs)
+
+     # Restore PartitionedCall:0..5 output order and repack the model.
+     # Reopen with Interpreter and validate:
+     #   input.name == "images"
+     #   input.shape[-1] == metadata["channels"]
+     #   every model input/output dtype == io_dtype
```

该校验不是简单删除一个 Transpose 节点。模型先通过 onnx2tf 重新生成原生 NHWC 卷积图；finalize 阶段只负责
拒绝错误图并固定 ABI，避免直接删除 Transpose 后造成卷积读取错误布局的数据。

### 17.5 onnx2tf 参数

文件：`ultralytics/utils/export/tensorflow.py`

修复前只有 UINT8 自动启用 per-tensor 和名称保留：

```diff
- quant_type="per-tensor" if uint8_io_dtype else "per-channel"
- copy_onnx_input_output_names_to_tflite=uint8_io_dtype
```

修复后允许 INT8 M55M1 路径显式启用相同行为，同时不改变其他 TensorFlow 导出默认值：

```diff
+ def onnx2saved_model(
+     # ... existing arguments ...
+     uint8_io_dtype: bool = False,
+     preserve_io_names: bool = False,
+     per_tensor_quantization: bool = False,
+     # ...
+ ):
+     # ...
+     quant_type=(
+         "per-tensor"
+         if uint8_io_dtype or per_tensor_quantization
+         else "per-channel"
+     )
+     copy_onnx_input_output_names_to_tflite=(
+         uint8_io_dtype or preserve_io_names
+     )
```

### 17.6 修复后真实模型检查

```text
best_int8.tflite
  input: images, INT8,  [1, 192, 192, 3]
  first operators: PAD, CONV_2D, LOGISTIC

best_uint8.tflite
  input: images, UINT8, [1, 192, 192, 3]
  first operators: QUANTIZE, PAD, CONV_2D

both
  outputs: 6 tensors ordered as box_P3, box_P4, box_P5, cls_P3, cls_P4, cls_P5
  input-layout Transpose: absent
  C2f Split operators: absent
```
