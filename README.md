# AI Plane Brightener

夜间拍机照片的自动主体增亮工具。网页版推荐使用 YOLO segmentation ONNX 模型识别飞机完整形状，生成飞机像素级蒙版，然后只对飞机形状内部做提亮、阴影提升和轻微对比保护，减少手动描边和拉蒙版的时间。

## 适合场景

- 夜晚、黄昏、逆光下飞机主体偏暗
- 想批量处理 JPG/PNG/TIFF/WebP 照片
- 想保留背景夜空，不希望整张照片一起变亮

## 环境建议

当前机器上的 Python 是 3.14。很多 AI 推理包可能暂时不支持 3.14，所以建议安装 Python 3.11 或 3.12 后使用本项目。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

如果你只有 Python 3.14，可以先试：

```powershell
python -m pip install -r requirements.txt
```

如果 `onnxruntime` 安装失败，请换 Python 3.11/3.12。

## 准备模型

推荐使用能输出分割蒙版的 YOLO segmentation ONNX 模型。当前项目会优先使用 `yolov8s-seg.onnx`，它比 `yolov8n-seg.onnx` 更强，更适合夜拍里保留机翼、尾翼这类细结构；`yolov8n-seg.onnx` 作为轻量备用。普通检测模型 `yolov8n.onnx` 只能给飞机矩形框，不满足严格识别完整飞机形状。

建议放到：

```text
models/yolov8s-seg.onnx
```

常见方式：

```powershell
pip install ultralytics
yolo export model=yolov8s-seg.pt format=onnx imgsz=1024
mkdir models
copy yolov8s-seg.onnx models\yolov8s-seg.onnx
```

## 网页版

推荐先用网页版。照片和模型都在本机浏览器内处理，不需要上传。

```powershell
node local-server.cjs
```

然后打开：

```text
http://127.0.0.1:4173/
```

网页会自动加载项目里的 `yolov8s-seg.onnx` 分割模型。通常只需要选择照片，然后点击处理；如果自动加载失败，再点 `加载内置飞机分割模型` 或手动选择 ONNX。处理完成后可以下载当前结果、飞机蒙版，也可以下载带半透明蒙版和描边的检查图，用来确认 AI 是否识别完整飞机形状。结果图默认保存为 PNG，避免 JPEG 压缩改动飞机蒙版外的背景像素。批量处理后还可以下载 `质量报告` CSV，记录每张照片的处理状态、蒙版覆盖率、整图选区、目标覆盖率和失败原因，方便先筛出需要重新调阈值或换模型的照片。

注意：网页版会从 CDN 加载 ONNX Runtime Web 和图标库，所以第一次打开需要联网。

处理建议：

- `检测置信度` 建议先用 0.25 左右；调得太低会把机头、机身、整机重复识别出来
- `类别模式` 默认 `COCO airplane`，适合内置 `yolov8s-seg.onnx`；如果使用只训练飞机的单类别专用 ONNX，切换为 `自动最高类别`
- `分割阈值` 控制飞机像素级蒙版的松紧；工具会先保留 YOLO-seg 概率蒙版、放回原图尺寸，再用双阈值连通保留机翼/尾翼这类低置信但连着主体的细结构。如果初始蒙版相对检测框明显太小，还会按飞机框长宽比自动小幅放宽阈值补完整。如果机翼、尾翼仍漏选，先降到 0.25 到 0.30；如果背景被选进来，再提高到 0.38 到 0.45
- `暗部轮廓补全` 会从已有飞机蒙版向外连通生长，只补检测框附近比背景更暗的剪影，适合夜拍里机翼/尾翼被 AI 分割漏掉的情况；如果夜空或地面被带进蒙版，把它调低或关闭
- 严格模式下还会做 `连通主体补全`：当 YOLO 只选中机头、机翼或半截机身时，工具会从已有蒙版继续寻找和飞机主体相连、并且明显不像夜空背景的区域，尽量补回机尾、垂尾和机翼尖；如果补全后仍像半截飞机或背景混入过多，会拒绝输出
- `边缘羽化` 只在最终飞机硬蒙版内部做柔化，不会把增亮范围扩散到飞机外面
- `要求分割模型` 默认开启；普通 `yolov8n.onnx` 只有检测框，不满足严格识别完整飞机形状的要求
- `严格蒙版质量` 默认开启；如果飞机蒙版几乎为空、明显太小、横向/纵向跨度不足，或主体连通率过低，工具会拒绝增亮并提示调整阈值/换模型，避免只选中机身、漏掉机翼尾翼，或把背景碎片混进飞机选区仍当成完整飞机
- 网页和批处理会先全图检测飞机，再对选中的飞机框附近做一次裁剪放大二次分割；裁剪蒙版会和全图蒙版合并，避免二次分割补细节时丢掉原来已经识别到的部分
- `仅主目标` 默认开启，适合一张照片里主要只有一架飞机的场景
- `显示蒙版` 只是检查识别范围，不代表最终下载结果的亮度
- `显示飞机描边` 会沿最终飞机选区画轮廓；增亮只作用在这个轮廓内部
- `下载检查图` 会保存原图叠加蒙版和描边的 PNG，适合直接检查机翼、尾翼、机身边缘有没有漏选
- 判断结果时优先看 `检查图`：青色半透明区域就是实际会被增亮的飞机选区，细亮描边是最终边界；如果机翼尖、尾翼、发动机或起落架不在青色区域内，就说明当前模型/阈值仍不够精确
- 质量面板里的 `覆盖率` 是飞机参考范围内的蒙版占比；`整图选区` 是整张照片里实际会被增亮的比例，偏小可能漏选，异常偏大可能混入背景
- `显示检测框` 只是调试 YOLO 识别范围，默认关闭
- 使用 `yolov8s-seg.onnx` / `yolov8n-seg.onnx` 这类分割模型时，会使用模型原生蒙版；普通 `yolov8n.onnx` 只有检测框，会被拒绝，不再退回到框内轮廓估算
- 如果飞机已经接近纯黑剪影，原图没有细节可恢复；建议把 `主体亮度上限` 控制在 0.35 到 0.45，避免灰块感

## 接入外部 AI 轮廓分析

网页左侧的 `AI 轮廓分析` 面板用于接入视觉大模型复查飞机蒙版。先选择照片并点击 `处理当前照片`，生成飞机蒙版和检查图后，再填写：

- `API 地址`：默认是 OpenAI Responses API：`https://api.openai.com/v1/responses`；如果使用兼容 Chat Completions 的服务，也可以填 `/chat/completions` 地址
- `模型`：填写支持图片输入的视觉模型名
- `API Key`：只保存在当前浏览器会话中，不写入项目文件
- `分析要求`：可以改成你自己的检查标准，例如重点检查机翼尖、尾翼、起落架或夜空灯光误选

点击 `AI 分析当前轮廓` 后，网页会把当前检查图发送给本机代理 `/api/ai-analyze`，本机代理再调用外部 AI。AI 看到的是原图叠加青色蒙版和亮色描边的检查图，因此它分析的是实际会被增亮的范围。

建议让 AI 输出三件事：`漏选部位`、`误选背景`、`调参建议`。如果 AI 判断青色区域没有完整覆盖机身、机翼、尾翼、发动机或起落架，就不要把结果当成合格成片。

## 使用桌面界面

```powershell
python run_app.py
```

选择照片或文件夹，设置模型路径和输出文件夹，然后点击开始处理。

桌面版勾选 `保存蒙版用于检查识别范围` 时，会同时保存蒙版和检查图；处理日志会显示每张照片的蒙版覆盖率和目标覆盖率，方便筛查可能漏掉机翼/尾翼的照片。
桌面版的 `类别 ID` 默认填 `4`，对应 COCO airplane；如果换成只训练飞机的单类别专用模型，填 `auto`。

## 命令行批处理

处理单张：

```powershell
python -m ai_plane_brightener.cli input.jpg -o output
```

处理文件夹：

```powershell
python -m ai_plane_brightener.cli "D:\photos\night planes" -o "D:\photos\brightened"
```

常用参数：

```powershell
python -m ai_plane_brightener.cli input.jpg `
  --model yolov8s-seg.onnx `
  --strength 1.0 `
  --shadow-lift 0.45 `
  --confidence 0.25 `
  --class-id 4 `
  --mask-threshold 0.32 `
  --silhouette-grow 0.35 `
  --save-mask `
  --save-proof `
  --quality-report
```

## 参数说明

- `--strength`：整体增亮强度，建议 0.6 到 1.4
- `--shadow-lift`：暗部提升强度，夜间飞机主体暗时很有用
- `--confidence`：飞机检测置信度，找不到飞机时可降到 0.15
- `--class-id`：飞机类别 ID；COCO 模型里 airplane 是 4。若使用只训练飞机的单类别专用模型，可设为 `auto`
- `--mask-threshold`：分割蒙版阈值，机翼/尾翼漏选时降低，背景混入时提高
- `--silhouette-grow`：暗部剪影连通补全强度，默认 0.35，设为 0 可关闭
- `--no-refine-crop`：关闭飞机框裁剪二次分割；默认开启，用于提高小飞机或远距离飞机的有效分割分辨率
- `--feather`：蒙版羽化半径，越大过渡越自然
- `--save-mask`：同时保存蒙版，方便检查 AI 识别范围
- `--save-proof`：保存原图叠加蒙版和描边的检查图，方便批量筛出漏机翼/尾翼的照片
- `--quality-report`：保存 `quality_report.csv`，记录每张照片的蒙版覆盖率、整图选区、检测框整图占比、目标覆盖率、横向/纵向跨度、主体连通率和失败原因，方便批量筛查
- 质量报告里的 `image_coverage_percent` 是整张照片中实际被选中的比例；`box_image_coverage_percent` 是 AI 检测框本身占整张照片的比例；`image_to_box_coverage_ratio` 是两者的比值。实际选区明显大于检测框占比时，通常意味着天空、云层或地面被带进飞机蒙版
- 质量报告里的 `horizontal_slice_percent` / `vertical_slice_percent` 越低，越可能漏掉长机身、机翼或尾翼；`horizontal_weak_run_percent` / `vertical_weak_run_percent` 越高，越可能只是靠细线或碎片把跨度撑大，并不是真正完整飞机轮廓

## 重要限制

严格形状识别必须使用分割模型，例如 `yolov8s-seg.onnx`、更大的 YOLO-seg 模型，或专门训练的飞机分割模型。普通检测模型 `yolov8n.onnx` 只能作为调试/备用，不能保证完整机翼、尾翼、起落架等细节。

## 接入飞机专用分割模型

如果通用 COCO 模型仍然漏机翼、尾翼或夜间暗部剪影，真正的提升方向是训练飞机专用 segmentation 模型。数据标注时要沿完整飞机轮廓画多边形，包括机翼、尾翼、发动机、起落架等你希望被增亮的部分；不要只框机身。

建议训练单类别 `aircraft`/`plane` 分割模型，然后导出 ONNX：

```powershell
yolo segment train model=yolov8s-seg.pt data=aircraft.yaml imgsz=1024 epochs=100
yolo export model=runs\segment\train\weights\best.pt format=onnx imgsz=1024
```

网页使用专用单类别模型时：

- 手动选择导出的 `best.onnx`
- `类别模式` 选 `自动最高类别`
- 保持 `要求分割模型` 和 `严格蒙版质量` 开启
- 处理后下载 `检查图` 验证完整轮廓

CLI 使用专用单类别模型时：

```powershell
python -m ai_plane_brightener.cli input.jpg `
  -o output `
  --model best.onnx `
  --class-id auto `
  --save-mask `
  --save-proof `
  --quality-report
```
