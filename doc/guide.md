首先安装环境 
```bash
pip install -r requirements.txt
```

安装完之后进入环境所在的目录(假设环境位置在.venv)*.venv/lib/python3.10/site-packages/ultralytics/engine*，打开该目录的exporter.py文件，在代码的第462行，进行如下修改:
```python
if dynamic:
    # dynamic = {"images": {0: "batch", 2: "height", 3: "width"}}  # shape(1,3,640,640)
    dynamic = {"images": {0: "batch"}}  # shape(1, 3, 640, 640)
    if isinstance(self.model, SegmentationModel):
        dynamic["output0"] = {0: "batch", 2: "anchors"}  # shape(1, 116, 8400)
        dynamic["output1"] = {0: "batch", 2: "mask_height", 3: "mask_width"}  # shape(1,32,160,160)
    elif isinstance(self.model, DetectionModel):
        dynamic["output0"] = {0: "batch", 2: "anchors"}  # shape(1, 84, 8400)
```
即将动态维度从batch/width/height改成只针对batch动态，输入图像尺寸保持固定。修改完之后使用之前提供的导出脚本export.py，执行如下命令:
```bash
python export.py --weights=your/model/path --imgsz=your_input_shape --dynamic
```
example
```bash
python export.py --weights=visDrone_best.pt --imgsz=1920,1280 --dynamic
```