# 模型蓝图编辑器

把 Ultralytics 的模型 YAML 渲染成可点击、可编辑、可导出的蓝图。

## 运行环境

- 需要一个装有 `torch`、`opencv-python`、`pyyaml` 的 Python 环境；启动时会检查，缺失会直接给出提示。
  ONNX 可视化额外使用 `onnx`（装了 `onnxruntime` 时会实跑一次取精确形状，否则退回 ONNX 形状推断）。
- 工具优先加载仓库内的 `ultralytics/` 子模块源码，无需 `pip install ultralytics`，与模型 YAML 保持同版本。

## 命令

三个子命令共用同一套构建与前向采集逻辑，`MODEL.yaml` 需含顶层 `backbone:` / `head:`。

- **`render MODEL.yaml [-o OUT.html] [--imgsz 640]`**
  构建一次模型并前向一次，把结构、每层输出形状与参数量固化进单个 HTML 文件。
  适合离线查看和轻量编辑；编辑后形状不会自动重算，需要重新 `render`，或导出 YAML 后跑 `check`。
  未指定 `-o` 时输出到当前目录的 `<模型名>.blueprint.html`。

- **`check MODEL.yaml [--imgsz 640]`**
  校验 YAML 能否构建并成功前向一次，打印 JSON：`layers`、`params`、`activation_counts`、`nc`。
  用于确认编辑后的结构可构建、参数量符合预期；构建失败会直接报错。

- **`serve [--host 127.0.0.1] [--port 8765] [--root DIR] [--imgsz 640]`**
  启动本地在线编辑器：首页可把本地模型 YAML / ONNX 拖入页面或点击选择文件导入，
  副本保存到 `<root>/.bp-uploads/`（浏览器不会暴露本地绝对路径）；也可从 `--root` 下的
  默认模型进入。首页默认只显示内置 `yolov8.yaml`（复制到 `.bp-defaults/`），
  不自动扫描 `--root`；其他模型必须由用户拖入/选择导入。进入后可实时重算形状、展开内部结构、
  保存 `<文件名>.edited.yaml`（覆盖时自动留 `.bak`）。默认只监听 `127.0.0.1`，
  `--root` 默认仓库根目录；服务只读写 `--root` 内的模型文件。

## 用法

```bash
PY=./.venv/bin/python   # 项目内环境，需装好 torch/opencv/pyyaml
$PY tools/model-blueprint/blueprint.py render ultralytics/ultralytics/cfg/models/11/yolo11.yaml -o tools/model-blueprint/out/yolo11.blueprint.html
$PY tools/model-blueprint/blueprint.py render ultralytics/ultralytics/cfg/models/26/yolo26-p2.yaml --imgsz 640   # 默认输出到当前目录
```

打开生成的 HTML（单文件，无 CDN、无服务端）：

- **点击节点**：右侧显示/编辑 `from`、`repeat`、`module`、`args`、行尾注释；
  `from` 下方同步显示解析后的绝对层号（如 `-1` → `14`）。
- **拖拽节点**：按住节点拖动可调整位置，连线、标注与分组框会跟随重排；双击节点复位。
  拖拽只改变画布位置，不写入 YAML；拖动空白处仍是平移画布。
- **右键菜单**：画布内屏蔽浏览器原生右键菜单。节点上右击可编辑、插入模块、快速插入 Conv、
  删除层、删除整个输出头、复位位置、展开/收起内部结构；空白处右击可插入模块、
  追加输出头、适应窗口、重置视图、取消选择。
- **添加模块**：顶栏「添加模块」或节点菜单打开模块对话框，可从模块目录选择 Conv/C2f/SPP/
  Concat/Upsample/Detect 等，设置 repeat、args、插入位置（选中层后、输出头前、Backbone 末尾、
  追加到末尾）和所属段；插入后自动修正后续层的 from 索引。
- **重连/拼接**：每个节点右侧圆点可拖到后面的目标节点，直接追加一条输入边；
  目标节点若是输出头就等同于新增检测尺度。右侧「输入来源」区可逐个添加/删除输入，
  或一键设为上一层/图像，支持 Concat/Add 等多输入结构，也支持把已有分支重新接到新层。
- **多尺度头**：Detect 框上右击或右侧输出头面板可添加/删除单个检测尺度（如 P3/P4/P5）；
  输出头类型可切换 Detect/Segment/Pose/OBB/Classify，也可直接改 `module`/`args` 定义自定义头；
  整个输出头可删除后重新追加。
- **节点详情**：简易模式下悬停任意节点（含 Detect）显示浮层，含模块、输入/输出 `H×W×C`
  （Concat/Detect 列出全部输入）、参数量、阶段、`from` 相对值与绝对层号、args；
  右侧面板同样列出输入/输出尺寸。详情模式的这些信息直接写在节点框内。
- **删除层**：删除该节点，同时移除其他节点里指向它的绝对输入，并把更大的绝对索引前移，
  避免留下悬空引用；相对引用（如 `-1`）会自然接到前一个节点。输出头请用「删除整个输出头」。
- **追加输出头**：如果最后一层不是 Detect/Segment/Pose/OBB/Classify，可追加 Detect 头或通过
  模块对话框追加自定义输出头；已有输出头时请直接编辑或先删除，避免出现多个未使用的头。
- **激活**：顶栏下拉切换 `nn.ReLU()` / `nn.SiLU()` 等，导出时改的是 YAML 顶部的 `activation:`。
- **撤销**：`Ctrl+Z`；`Ctrl+Shift+Z` 重做；`Ctrl+S` 导出。
- **导出 YAML**：未修改的部分逐字节保留（注释、空行、scales 全部原样），只重写被编辑的层。
- 节点右侧数字是该层**真实输出形状**（用 ultralytics 构建 + 前向一次 640×640 得到）；
  节点左上角的黄点表示该层被改过，结构改动后形状显示 `?`，需重新渲染或跑 `check`。

## 在线编辑器

```bash
PY=./.venv/bin/python
$PY tools/model-blueprint/blueprint.py serve                      # 127.0.0.1:8765，root=仓库根目录
$PY tools/model-blueprint/blueprint.py serve --port 9000 --root /data/models
```

打开 `http://127.0.0.1:8765/`，可直接把模型 YAML 拖入页面或点击选择文件导入，
在列表里点任意 `.yaml` 也能进入蓝图。

- 导入：首页的拖放区支持点击选择或从文件管理器拖入 `.yaml/.yml/.onnx`；编辑器顶栏「载入」
  同样可选文件，也可把文件拖到编辑器任意位置。浏览器不会暴露本地绝对路径，文件会先上传
  为 `<root>/.bp-uploads/` 下的副本，再以该路径打开；首页「已导入」列表可再次打开。
  上传上限 256 MB；YAML 只接受含顶层 `backbone:` 或 `head:` 的模型，ONNX 会先解析并做一次
  形状推断；失败的模型不落盘并直接在首页提示错误。
- ONNX 视图为只读：按节点名里的 `/model.N` 作用域聚合为层组，按拓扑分列展示，
  点击节点可看输入/输出形状、参数量、`from` 和内部算子列表；YAML 的编辑、保存、
  撤销等控件会隐藏。形状优先用 ONNX Runtime 实跑一次获取，未安装时退回 ONNX 形状推断，
  动态维显示 `?`。ONNX 不使用 `render`/`check` 子命令。

- 顶栏可直接改 `nc` 与 `imgsz`；每次应用/插入/删除/切激活/撤销后，服务器会真正构建模型并前向一次，
  自动回填每层输出形状与参数量（约 1–2 秒，带「重算中」提示，连续编辑只采用最后一次结果）。
- 架构排布：Backbone 单列在左，FPN/PAN 双列在右，Detect 按 P3/P4/P5 与对应特征层对齐；
  右列整体下移一行，P3 检测线从上方直通，列间有虚线分隔，块右侧窄栏显示层号与 P1–P5 阶段；
  连线用平滑曲线，两端自动选最近的边接入（上/左偏输入、下/右偏输出）；
  每个侧面只承担输入或输出，不会在同一端同时接入进出线；隔列长连接沿列间通道绕行；
  边上标注 `H×W×C`，块内显示关键参数（k/s/p、shortcut、n）。
- 顶栏勾选「详情」切换详情模式：节点框加宽为三栏，左侧列出每个输入节点的绝对层号与
  `H×W×C`，中间显示层号、模块名、args、参数量与阶段，右侧显示输出尺寸和被引用层；
  详情模式下隐藏连线上的尺寸标注，Detect 框同样展开详情。
  阶段优先取行尾注释里的 `P3/8`；没有注释时按输出分辨率推断（`stride = imgsz / H`，
  为 2 的幂则显示 `P{log2(stride)}/{stride}`），空间尺寸未变的层保持同一阶段。
- 选中节点后，右侧「内部结构」可展开 C2f / SPPF / Detect 等复合模块：节点原位变高，
  框内按执行顺序画出「输入 → 内部子模块卡片与曲线连线 → 输出」（含调用的类型、名称、
  参数量、输出形状），同列后续节点自动下移；Detect 输出头仍在下方以列表卡片展示。
  结构有任何修改时展开会自动收起。
- 「保存」一键写回 `<源目录>/<文件名>.edited.yaml`；再次保存覆盖上一版时自动留 `.bak`。
  「另存为」可指定 `--root` 内的任意路径。原始 YAML 不会被默认改写。
- 服务默认只监听 `127.0.0.1`，只读写 `--root` 内的 `.yaml/.yml`；远程访问请走 SSH 隧道或 Tailscale，
  不要把端口直接暴露到公网。
- 模型列表默认只显示内置 `yolov8.yaml` 和 `.bp-uploads/` 下的用户导入文件；
  不再递归扫描 `--root`，避免把数据集/跟踪器/历史模型全部带出来。

## 编辑后的校验闭环

```bash
$PY tools/model-blueprint/blueprint.py check tools/model-blueprint/out/yolo11.edited.yaml
# 输出 layers / params / activation_counts / nc，构建失败会直接报错
```

`check` 会真正构建一次网络并前向一次，用于确认编辑后的结构可构建、参数量符合预期。

## 完整流程

```bash
$PY tools/model-blueprint/blueprint.py render <model.yaml> -o tools/model-blueprint/out/xxx.html   # 1) 生成蓝图
# 2) 浏览器里点节点改结构 → 导出 xxx.edited.yaml
$PY tools/model-blueprint/blueprint.py check tools/model-blueprint/out/xxx.edited.yaml     # 3) 校验
```

也可以跳过 1–2 步，用在线编辑器：`blueprint.py serve` → 浏览器里改 → 「保存」得到 `.edited.yaml`，
再从第 3 步继续。

## 代码结构

- `blueprint.py`：CLI 入口（`render` / `check` / `serve`）。
- `bplib/model.py`：构建模型、前向取形状、展开子模块、`check`。
- `bplib/onnx_model.py`：ONNX 形状推断/实跑取样、按 `/model.N` 作用域聚合、内部算子统计。
- `bplib/yaml_format.py`：保留头部/注释/尾部原文所需的 YAML 文本解析。
- `bplib/page.py`：把模板与静态资源拼成单文件 HTML。
- `bplib/server.py`：模型列表、编辑器页面与重算/展开/保存 API。
- `static/blueprint.css`、`static/js/{core,draw,editor,menu,app}.js`：前端资源，按序内联；
  离线导出的 HTML 仍是单文件。
- `blueprint_template.html`：只保留页面骨架与 `__BP_CSS__` / `__BP_JS__` / `__MODEL_JSON__` 占位符。

## 注意

- 离线 `render` 生成的 HTML，形状是生成时算的，编辑后不会重算；「展开内部结构」
  依赖在线服务构建模型，离线版不提供。用在线编辑器可实时重算，或导出后跑 `check`。
