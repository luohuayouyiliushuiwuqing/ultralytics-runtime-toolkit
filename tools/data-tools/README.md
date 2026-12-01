# Data Tools：数据集处理与 Web UI

本目录把原先的 tools/data-enhancement 和 tools/cv-data-tools 合并成一套工具：

- 一个统一 CLI：datatools.py
- 一个本地 Web UI：server.py + web/index.html
- 核心 dataset 命令：enhance.py
- 高级视频/前景/压缩命令：cv_data_tools/

详细命令说明：

- 数据集清洗、划分、增强：[DATAOPS.md](DATAOPS.md)
- 视频抽帧、前景合成、压缩上传：[ADVANCED.md](ADVANCED.md)

## 目录

    tools/data-tools/
    ├── datatools.py            # 统一 CLI
    ├── server.py               # Web UI 后端
    ├── web/index.html          # 单页 Web UI
    ├── enhance.py              # 数据集核心命令
    ├── utils/                  # 路径和 YOLO 标签工具
    ├── scripts/                # 压缩/解包/上传 shell
    ├── cv_data_tools/          # 高级命令包
    ├── cvtools.py              # 高级命令兼容入口
    ├── DATAOPS.md              # 核心命令文档
    ├── ADVANCED.md             # 高级命令文档
    ├── requirements.txt
    ├── requirements-augment.txt
    └── requirements-foreground.txt

## 安装

核心依赖：

    pip install -r tools/data-tools/requirements.txt

数据增强（augment）额外需要：

    pip install -r tools/data-tools/requirements-augment.txt

前景/SegFormer 相关命令额外需要：

    pip install -r tools/data-tools/requirements-foreground.txt

Web UI 只用 Python 标准库，不需要额外 Web 框架。

## 统一 CLI

    python tools/data-tools/datatools.py --help

核心命令示例：

    python tools/data-tools/datatools.py count --labels /data/ds/labels --classes Drone,Car
    python tools/data-tools/datatools.py split --images /data/ds/images --labels /data/ds/labels --out /data/ds_split --val-ratio 0.3
    python tools/data-tools/datatools.py remap-labels --labels /data/ds/labels --mapping "0=1,2=1,4=3"
    python tools/data-tools/datatools.py motion-blur --images /data/ds/images --labels /data/ds/labels --out /data/blur

高级命令示例：

    python tools/data-tools/datatools.py video2img --input /data/videos --output /data/frames --interval 10
    python tools/data-tools/datatools.py draw_boxes --images /data/ds/images --labels /data/ds/labels --output /data/vis
    python tools/data-tools/datatools.py compress --input /data/ds_split --output /data/archive.tar.zst

只使用高级命令时，也可以走兼容入口：

    python tools/data-tools/cvtools.py --help

安装高级命令（可选）：

    pip install -e tools/data-tools
    cvtools --help

统一入口不依赖安装，直接运行 python tools/data-tools/datatools.py 即可。

## Web UI

启动：

    python tools/data-tools/datatools.py web --host 127.0.0.1 --port 8765

或者：

    python tools/data-tools/server.py --port 8765

浏览器打开：

    http://127.0.0.1:8765/

页面能力：

- 填写 images / labels 目录，点“扫描”查看图片数、标签数、空标签、目标框和类别分布。
- 图片缩略图预览，点击可查看原图。
- 左侧按“数据集 / 划分与抽样 / 清洗与标注 / 增强与转换 / 视频与可视化 / 高级与模型 / 打包与传输”分组。
- 选择操作后自动生成参数表单；路径字段带目录浏览器。
- 后台线程执行任务，页面实时轮询运行日志。
- 完成后显示统计卡片、类别条形图、输出图片网格和文件列表。
- 支持深色/浅色主题，路径和主题会保存在浏览器本地。

Web UI 暴露的操作：

- 数据集：扫描、补空标签、找无标签图片、类别重映射、过滤大目标、顺序重命名、分离无标签图片。
- 划分与抽样：train/val/test 划分、随机抽样、按概率抽取、folder_N 切分。
- 增强与转换：运动模糊、按框裁剪、批量转 JPG、数据增强、VOC 转 YOLO。
- 视频与可视化：视频抽帧、绘制 YOLO 框。
- 高级与模型：过滤断裂前景、下载 SegFormer、SAM 生成前景、前景背景合成、背景遮挡 mask。
- 打包与传输：tar.zst 压缩（上传和摄像头录制保留在 CLI）。

## 注意

- Web 服务默认只绑定 127.0.0.1，不做登录鉴权；不要直接暴露到公网。
- Web UI 可以读写本机任意路径，这是本地工具的设计前提。
- 高级模型命令需要本地模型权重和额外依赖；缺失时任务会失败并在日志里给出原因。
- cv_data_tools 部分保留 AGPL-3.0 许可证，见 [LICENSE-AGPL](LICENSE-AGPL)；仓库根目录仍为 MIT。

## 已验证

- 统一 CLI 的核心命令和高级命令 help。
- Web 页面加载、操作列表、目录浏览、扫描、划分、画框、视频抽帧、压缩。
- 缺失 albumentations 时 augment 任务会返回清晰错误。
