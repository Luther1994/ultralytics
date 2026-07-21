# M55M1 LiteRT/TFLite导出适配说明

## 1.说明

​	为了让Ultralytics检测模型能够导出为适合新唐M55M1、Arm Ethos-U55和对应Vela工具链处理的LiteRT/TFLite模型，参考新唐的ML_YOLO仓库，对ultralytics的最新版本做了修改，这里主要说明为什么要做修改，以及做了哪些改动。

## 2.模型结构修改目标

主要目标：

​	1、保持输入输出的维度结构和新唐的示例代码保持一致

​	2、去掉后处理部分，只做推理，后处理部分回退到CPU中执行

需要修改的点如下：

- ultralytics（官方）的Detect Head默认把多尺度输出拼接成三个输出tensor（对应小、中、大目标），并在图内完成DFL、边框解码和Sigmoid，新唐适配ethos NPU的模型直接输出6个分支，不做拼接处理
- 官方的C2f层使用`chunk`或`split`拆分通道，M55M1的NPU编译链希望避免生成Split类算子
- M55M1部署需要静态PTQ，并能按运行时要求选择INT8或UINT8量化
- onnx2tf可能重排多输出TFLite的输出索引，需要恢复固定ABI（这里可以修改模型输出，也可以修改部署代码中的输出tensor索引）
- M55M1要求的输入是NHWC、而官方模型是HCHW，网络第一层是一个transpose算子，需要修改之后保持输入维度分布一致。

- 保证模型结构修改只在导出的时候生效，避免影响训练和推理验证。

## 5.Detect Head六输出适配

### 5.1 Head状态

在[ultralytics/nn/modules/head.py](../ultralytics/nn/modules/head.py)的`Detect`中增加类属性：

```python
separate_outputs=False
```

Exporter在深拷贝并融合模型后，把导出参数写入每个Detect模块：

```python
m.separate_outputs=self.args.separate_outputs
```

这个状态只用于导出的时候，不会改变模型训练过程，和PC上的推理/评估过程。

### 5.2 六输出分支

当`self.export and self.separate_outputs`为真时，`Detect.forward()`不执行常规拼接、DFL解码和Sigmoid，而是按检测层级直接输出6个检测头box_P3, box_P4,box_P5,cls_P3,cls_P4,cls_P5，后处理过程在CPU中对每个检测头分别处理。同时将输出ABI固定为：

| 索引 | 含义                     | 通用形状                  |
| ---- | ------------------------ | ------------------------- |
| 0    | P3 box regression logits | `(B,H/8×W/8,4×reg_max)`   |
| 1    | P4 box regression logits | `(B,H/16×W/16,4×reg_max)` |
| 2    | P5 boxregressionlogits   | `(B,H/32×W/32,4×reg_max)` |
| 3    | P3 class logits          | `(B,H/8×W/8,nc)`          |
| 4    | P4 class logits          | `(B,H/16×W/16,nc)`        |
| 5    | P5 class logits          | `(B,H/32×W/32,nc)`        |

对于`imgsz=192`、`reg_max=16`的模型，三个box输出形状分别是：

```text
(1,576,64)
(1,144,64)
(1,36,64)
```

三个class输出的最后一维为类别数`nc`。该接口保留原始logits，M55M1侧或PC端需要完成反量化、DFL、anchor/stride解码、Sigmoid和NMS。

## 6.C2f无Split图结构适配

### 6.1原始问题

​	官方C2f首层卷积输出`2×hidden_channels`，随后使用`chunk(2,dim=1)`或`split()`拆成两个分支，两个分支中一个分支直接走，另一个分支会经过多次的BottleNeck计算，保留每次计算结果，最后将第一个分支和第二个分支的所有计算结果全部融合成一个tensor，再通过一个卷积保持channels一致，从而形成类似Resnet的效果，但是对特征保留更好。

​	这个操作会在导出图中形成一个Split类算子，不利于M55M1/Vela的图编译和算子映射。M55M1的解决方法是用两个并行的卷积流来模拟这个行为，为此添加了forward_hw_optimized函数，专门实现了一个硬件优化的版本。

### 6.2`forward_hw_optimized()`

在[ultralytics/nn/modules/block.py](../ultralytics/nn/modules/block.py)的`C2f`中增加`forward_hw_optimized()`，函数实现如下：

```python
def forward(self, x: torch.Tensor) -> torch.Tensor:
    """Forward pass through C2f layer."""
    if self.export and self.export_hw_optimized:
        # 导出的时候会打开这个开关，走硬件优化链路
        return self.forward_hw_optimized(x)
    y = list(self.cv1(x).chunk(2, 1))
    y.extend(m(y[-1]) for m in self.m) # 中间的每一层BottleNeck计算结果都会被保留
    return self.cv2(torch.cat(y, 1))

def forward_hw_optimized(self, x: torch.Tensor) -> torch.Tensor:
    """Run fused C2f with two parallel convolutions instead of a channel split for MCU NPUs."""
    if not hasattr(self, "cv1_1"):
        if hasattr(self.cv1, "bn"):
            # 这个分支只在导出的时候用到，导出不应该有bn层了，会和conv融合到一起变成一个层
            raise RuntimeError("C2f.forward_hw_optimized() requires a fused model")
        conv = self.cv1.conv
        kwargs = {
            "kernel_size": conv.kernel_size,
            "stride": conv.stride,
            "padding": conv.padding,
            "dilation": conv.dilation,
            "groups": conv.groups,
            "bias": True,
            "padding_mode": conv.padding_mode,
        }
        # 定义两路卷积
        self.cv1_1 = (
            nn.Conv2d(conv.in_channels, self.c, **kwargs)
            .to(device=conv.weight.device, dtype=conv.weight.dtype)
            .requires_grad_(False)
        )
        self.cv1_2 = (
            nn.Conv2d(conv.in_channels, self.c, **kwargs)
            .to(device=conv.weight.device, dtype=conv.weight.dtype)
            .requires_grad_(False)
        )
        with torch.no_grad():
            # 将第一次的卷积的权重拆开，分成对称的两个卷积核，用来模拟chunk的行为
            self.cv1_1.weight.copy_(conv.weight[: self.c])
            self.cv1_2.weight.copy_(conv.weight[self.c :])
            self.cv1_1.bias.copy_(conv.bias[: self.c])
            self.cv1_2.bias.copy_(conv.bias[self.c :])
    # 这里分成两路，模拟chunk行为，避免split算子
    y = [self.cv1.act(self.cv1_1(x)), self.cv1.act(self.cv1_2(x))]
    # 一路经过多次BottleNeck,然后结果融合
    y.extend(m(y[-1]) for m in self.m)
    return self.cv2(torch.cat(y, 1))
```

1. 在导出的时候，Exporter先调用`model.fuse()`，融合Conv和BatchNorm。
2. 第一次执行硬件优化forward时，把原`cv1`的输出通道权重和bias分成上下两半。
3. 用两组共享原输入的并行`Conv2d`分别计算两个分支。
4. 两个分支继续经过原激活、Bottleneck链和`cv2`。

等价关系为：

```text
原路径：Conv(2C)→chunk/split→[C,C]
新路径：[Conv_1(C),Conv_2(C)]→[C,C]
```

两个新卷积直接复制融合后卷积的对应权重切片，因此输出与融合后的官方C2f数值等价，同时导出图不再包含`SPLIT`/`SPLIT_V`。`C2f.forward()`只在`self.export and self.export_hw_optimized`时调用`forward_hw_optimized()`。Exporter只给已经深拷贝并融合的导出副本设置这两个状态，不替换原模型的`forward`；训练、普通推理和val中`self.export=False`，继续执行包含`chunk`的官方路径。如果模型尚未融合，硬件优化方法会抛出错误，避免错误复制带BatchNorm的参数。

## 7.LiteRT静态PTQ适配

### 7.1`--quantize`映射

[run.py](../run.py) 新增以下导出参数：

| CLI参数                 | 默认值     | 说明                                                         |
| ----------------------- | ---------- | ------------------------------------------------------------ |
| `--quantize`            | 开启       | 模型量化                                                     |
| `--data`                | `None`     | 量化用数据集，默认与训练时相同，会调用验证集中的图片做量化   |
| `--fraction`            | `1.0`      | 使用数据集中图片的比例，一般300~500张图就可以了，根据数据集中图片数量决定比例 |
| `--separate_outputs`    | 开启       | 输出不做融合，直接输出6个tensor                              |
| `--export_hw_optimized` | 开启       | 显式启用无Split算子的C2F模块                                 |
| `--uint8_io_dtype`      | 关闭       | uint8量化                                                    |
| `--device`              | 继承全局值 | 可在`export`子命令后指定设备；LiteRT最终固定使用CPU          |

### 3 代码修改

### 3.1 默认参数 default.yaml

文件：`ultralytics/cfg/default.yaml`，添加了前面所说的几个默认参数，修改内容如下：

```yaml
workspace: #(float,optional) engine(TensorRT)only
nms: False #(bool)fuse NMS into exported model when backend supports
separate_outputs: False #LiteRT detect only;export 3 box and 3 class tensors
export_hw_optimized: False #LiteRT only;replace C2f split with parallel convolutions
uint8_io_dtype: False #LiteRT static PTQ only;use UINT8 instead of INT8 I/O

#Hyperparameters
```

### 3.2 `ultralytics/cfg/__init__.py`

​	同样添加了这些默认参数：

```python
CFG_BOOL_KEYS=frozenset(
    {
        #...other boolean keys ...
        "end2end",
        "cls_remap",
        "separate_outputs",
        "export_hw_optimized",
        "uint8_io_dtype",
    }
)
```

### 3.3 ultralytics/engine/exporter.py

	#### 3.3.1 export_formats函数

​	默认格式部分添加了默认参数

```python
[
    "LiteRT",
    "litert",
    ".tflite",
    True,
    False,
    [
        "batch",
        "quantize",
        "data",
        "fraction",
        "separate_outputs",
        "export_hw_optimized",
        "uint8_io_dtype",
    ],
    "litert",
],
```

#### 3.3.2  \_\_call\_\_函数

​	添加了参数判定断言

```python
if self.args.separate_outputs:
    head = model.model[-1]
    if model.task != "detect" or not isinstance(head, Detect) or head.nl != 3:
        raise ValueError("'separate_outputs=True' requires a detection model with a three-level Detect head.")
    if self.args.nms:
        raise ValueError(
            "'separate_outputs=True' exports raw head tensors and is incompatible with 'nms=True'."
        )
    if getattr(model, "end2end", False):
        model.end2end = False
        LOGGER.warning("Separate-output export requires the one-to-many Detect head, disabling end2end mode.")
if self.args.uint8_io_dtype and self.args.quantize != 8:
    raise ValueError("'uint8_io_dtype=True' requires LiteRT static PTQ with 'quantize=8'.")
```

#### 3.3.3 新增get_int8_calibration_images函数

​	用于获取量化过程中用到的图片，其实是把1307行，export_saved_model中的获取量化所用的图片的代码做了封装，将原代码替换成了``` images = self.get_int8_calibration_images(prefix) if self.args.quantize == 8 and self.args.data else None```。

```python
def get_int8_calibration_images(self, prefix="") -> np.ndarray:
    """Collect calibration images in BHWC format for onnx2tf static PTQ."""
    images = [batch["img"] for batch in self.get_int8_calibration_dataloader(prefix)]
    return (
        torch.nn.functional.interpolate(torch.cat(images, 0).float(), size=self.imgsz)
        .permute(0, 2, 3, 1)
        .numpy()
        .astype(np.float32)
    )
```

#### 3.3.4 export_onnx函数

​	添加了指定输出tensor名称的功能，使输出tensor统一命名为output_i的格式。

```python
# output_names = ["output0", "output1"] if self.model.task == "segment" else ["output0"]
# 从单输出，加上了考虑6分支输出的情况
output_names = (
    [f"output{i}" for i in range(6)] if self.args.separate_outputs else ["output0", "output1"]
    if self.model.task == "segment" else ["output0"]
)
```

#### 3.3.5 export_litert函数

​	添加了专门的量化导出部分，当明确按照uint8格式导出的时候，调用专门的量化导出函数，这里做了专门的修改，包括取消输入张量后面的transpose层，保持输入维度分布和M55M1的示例模型保持一致。

```python
if self.args.uint8_io_dtype or (self.args.separate_outputs and self.args.quantize == 8):
    self.args.simplify = True
    return onnx2litert_quantized(
        self.export_onnx(),
        self.file,
        images=self.get_int8_calibration_images(prefix),
        metadata=self.metadata,
        prefix=prefix,
        uint8_io_dtype=self.args.uint8_io_dtype,
    )
```

### 3.4 ultralytics/nn/modules/head.py文件

#### 3.4.1 Detect类的forward函数

​	核心的修改，在forward中将输出从一个分支改成了6个分支:

```python
if self.export and self.separate_outputs:
    boxes = [self.one2many["box_head"][i](x[i]).flatten(2).transpose(1, 2) for i in range(self.nl)]
    scores = [self.one2many["cls_head"][i](x[i]).flatten(2).transpose(1, 2) for i in range(self.nl)]
    return boxes + scores
preds = self.forward_head(x, **self.one2many)
```

if 判断是后加上的，如果是导出行为而且开启了分离输出选项（默认总是开启）,则保留6个输出分支。

### 3.5 ultralytics/utils/export/litert.py文件

​	主要添加了针对tflite转换和量化以及对模型结构做判断和调整的代码：

```python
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
```

这里的核心代码还是```onnx2saved_model```函数，其它都是为了确保转换之后的.tflite模型和M55M1官方的示例模型保持一致，避免未定义行为所用。另外注意，新版本的TFLite导出格式名为```litert```，二者没有任何区别，仅仅是后缀名不同。