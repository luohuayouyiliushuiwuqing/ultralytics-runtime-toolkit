# 模型蓝图编辑器

把 Ultralytics 的模型 YAML 渲染成可点击、可编辑、可导出的蓝图。

## 用法

```bash
PY=/code/ultralytics/.venv/bin/python
$PY tools/model-blueprint/blueprint.py render tools/model-blueprint/models/yolov8n_relu.yaml -o tools/model-blueprint/out/yolov8n_relu.blueprint.html
$PY tools/model-blueprint/blueprint.py render /code/yolo26_relu/yolo26x_relu.yaml --imgsz 640   # 默认输出到当前目录
```

打开生成的 HTML（单文件，无 CDN、无服务端）：

- **点击节点**：右侧显示/编辑 `from`、`repeat`、`module`、`args`、行尾注释。
- **下方插入**：在选中层后插入一层（默认 `Conv [64,3,1]`，自动把后续引用 +1）。
- **删除**：被别的层引用时拒绝；输出头（最后一层）不可删/不可在其后插入。
- **激活**：顶栏下拉切换 `nn.ReLU()` / `nn.SiLU()` 等，导出时改的是 YAML 顶部的 `activation:`。
- **撤销**：`Ctrl+Z`；`Ctrl+Shift+Z` 重做；`Ctrl+S` 导出。
- **导出 YAML**：未修改的部分逐字节保留（注释、空行、scales 全部原样），只重写被编辑的层。
- 节点右侧数字是该层**真实输出形状**（用 ultralytics 构建 + 前向一次 640×640 得到）；
  节点左上角的黄点表示该层被改过，结构改动后形状显示 `?`，需重新渲染或跑 `check`。

## 在线编辑器

```bash
PY=/code/ultralytics/.venv/bin/python
$PY tools/model-blueprint/blueprint.py serve                      # 127.0.0.1:8765，root=仓库根目录
$PY tools/model-blueprint/blueprint.py serve --port 9000 --root /data/models
```

打开 `http://127.0.0.1:8765/`，在列表里点任意 `.yaml` 进入蓝图。

- 顶栏可直接改 `nc` 与 `imgsz`；每次应用/插入/删除/切激活/撤销后，服务器会真正构建模型并前向一次，
  自动回填每层输出形状与参数量（约 1–2 秒，带「重算中」提示，连续编辑只采用最后一次结果）。
- 顶栏「视图」可切换 **分层** / **链式**：分层视图按最后一个头的输入拆成多条泳道
  （YOLOv8 为 P3/P4/P5，标签取自各层行尾注释），跨泳道依赖画虚线；链式视图保留原来的按层序号排布。
- 选中节点后，右侧「内部结构」可展开 C2f / SPPF / Detect 等复合模块的子模块层级
  （类型、激活、参数量、输出形状），画布上同时浮出结构卡片；结构有任何修改时展开会自动收起。
- 「保存」一键写回 `<源目录>/<文件名>.edited.yaml`；再次保存覆盖上一版时自动留 `.bak`。
  「另存为」可指定 `--root` 内的任意路径。原始 YAML 不会被默认改写。
- 服务默认只监听 `127.0.0.1`，只读写 `--root` 内的 `.yaml/.yml`；远程访问请走 SSH 隧道或 Tailscale，
  不要把端口直接暴露到公网。
- 列表扫描 `--root` 下全部 `.yaml/.yml`（跳过隐藏目录与 `provenance/`），可用过滤框按路径筛选。

## 编辑后的校验闭环

```bash
$PY tools/model-blueprint/blueprint.py check out/yolov8n_relu.edited.yaml
# 输出 layers / params / activation_counts / nc，构建失败会直接报错
```

`check` 会真正构建一次网络并前向一次，等价于训练前的结构校验。

## 完整流程

```bash
$PY tools/model-blueprint/blueprint.py render tools/model-blueprint/models/xxx.yaml -o tools/model-blueprint/out/xxx.html   # 1) 生成蓝图
# 2) 浏览器里点节点改结构 → 导出 xxx.edited.yaml
$PY tools/model-blueprint/blueprint.py check tools/model-blueprint/out/xxx.edited.yaml     # 3) 校验
$PY _tmp/ablate.py run <exp.yaml>                             # 4) 训练（配置里指向 edited.yaml）
$PY _tmp/ablate.py collect /data/runs/<project>               # 5) 汇总对比
```

也可以跳过 1–2 步，用在线编辑器：`blueprint.py serve` → 浏览器里改 → 「保存」得到 `.edited.yaml`，
再从第 3 步继续。

训练与溯源工具（`ablate.py`、`SPEC.md`）已归档到 `_tmp/`，本仓库主线只保留蓝图；实验配置未随迁移带过来。

## 注意

- 蓝图里改的是**结构**；训练超参、数据集仍在 `_tmp/ablate.py` 的 exp 配置里，二者互不覆盖。
- 离线 `render` 生成的 HTML，形状是生成时算的，编辑后不会重算；分层/链式视图可切换，但「展开内部结构」
  依赖在线服务构建模型，离线版不提供。用在线编辑器可实时重算，或导出后跑 `check`。
- YAML 里 `nc` 与数据集类别数不一致时，`_tmp/ablate.py` 会拒绝训练；蓝图顶栏显示的是 YAML 里的 `nc`。
