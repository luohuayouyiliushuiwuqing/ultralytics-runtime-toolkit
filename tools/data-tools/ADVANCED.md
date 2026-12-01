# 高级数据与视频工具（cv_data_tools）

本目录并入自 https://gitee.com/yhj2919276084/cv-data-tools.git ，
提供视频抽帧、空标签分离、画框、前景/SegFormer 合成、压缩与上传。

注意：这部分代码原仓库使用 AGPL-3.0，许可证见 [LICENSE-AGPL](LICENSE-AGPL)；
它与仓库根目录的 MIT 许可证是分开的。

## 和核心命令的关系

简单数据集清洗、划分、增强优先用 [DATAOPS.md](DATAOPS.md) 里的命令；
视频抽帧、画框、前景合成、压缩上传用这里的命令。

两者都统一到 datatools.py 入口：

- 核心命令：python tools/data-tools/datatools.py split ...
- 高级命令：python tools/data-tools/datatools.py video2img ...

也可以用只包含高级命令的兼容入口 cvtools.py。

## 安装

核心依赖（抽帧、划分、统计、画框、压缩、上传）：

    pip install -r tools/data-tools/requirements.txt

前景/SegFormer 相关命令额外需要：

    pip install -r tools/data-tools/requirements-foreground.txt

也可以只安装高级命令：

    pip install -e tools/data-tools
    cvtools --help

不安装时直接运行：

    python tools/data-tools/datatools.py --help

CLI 按命令懒加载依赖，因此不加 torch 也能使用 video2img、draw_boxes、compress 等命令。

## 命令

### 视频抽帧

    python tools/data-tools/datatools.py video2img --input /data/videos --output /data/frames --interval 10

- --input 可以是单个视频或视频目录。
- --interval 表示每隔多少帧保存一张。

### 数据集划分（兼容实现）

    python tools/data-tools/datatools.py dataset_split --input /data/ds --output /data/ds_split --train 0.8 --val 0.2 --test 0 --seed 42

输入目录需要包含 images/（或 JPEGImages/）和 labels/（或 YOLOLabels/）。
输出 images/{train,val,test} 与 labels/{train,val,test}。

### 空标签分离

    python tools/data-tools/datatools.py separate_empty_labels --input /data/ds --output /data/unlabeled

默认把没有标签文件的图片移动到输出目录；加 --remove 直接删除这些图片。

### 标签统计（兼容实现）

    python tools/data-tools/datatools.py count_labels --input /data/ds/labels

### 随机抽样（兼容实现）

    python tools/data-tools/datatools.py sample_dataset --images /data/ds/images --labels /data/ds/labels --output /data/ds_small --num-samples 3000 --seed 42

- 默认给缺失标签的图片创建空标签。
- 加 --skip-empty-labels 跳过没有标签的图片。

### 画 YOLO 框

    python tools/data-tools/datatools.py draw_boxes --images /data/ds/images --labels /data/ds/labels --output /data/vis

### 前景处理

    # 1) 下载 SegFormer 背景分割模型
    python tools/data-tools/datatools.py download_model --output ./models/segformer-b0

    # 2) 用 SAM 从图像和 YOLO 标签生成前景 RGBA
    python tools/data-tools/datatools.py get_fg --images /data/ds/images --labels /data/ds/labels --sam-model-path ./models/sam2.pt --output ./uav_fg --min-box-size 150

    # 3) 过滤断裂前景
    python tools/data-tools/datatools.py filter_foregrounds --input ./uav_fg --output ./uav_fg_clean

    # 4) 前景 + 背景合成增强
    python tools/data-tools/datatools.py pipeline --foregrounds ./uav_fg_clean --backgrounds /data/backgrounds --output-images /data/aug/images --output-labels /data/aug/labels --class-id 0 --num-samples 100 --model-path ./models/segformer-b0

    # 单独生成背景遮挡 mask
    python tools/data-tools/datatools.py background_mask --input /data/backgrounds/bg.jpg --output /data/mask.png --model-path ./models/segformer-b0

### 压缩与上传

    # 压缩文件或目录为 tar.zst
    python tools/data-tools/datatools.py compress --input /data/ds_split --output /data/archive.tar.zst --level 15 --threads 0

    # SFTP 断点续传、自动重试
    python tools/data-tools/datatools.py upload --local-dir /data/compressed --remote ubuntu@example.com --remote-dir /data --pattern "archive_*.tar.zst*" --workers 4

也可以使用原来的 shell 脚本：

    tools/data-tools/cv_data_tools/scripts/tar_split_datas.sh -d /data/split -n 8

## 相对原仓库的改动

- 统一到 datatools.py，同时保留 cvtools.py 兼容入口。
- CLI 改为按命令懒加载，避免简单命令强依赖 torch/transformers。
- separate_empty_labels 的 --remove 改为布尔 flag，修复原实现把字符串 "False" 当真值的问题。
- dataset_split 新增 --seed，划分可复现。
- 暴露 compress 和 upload 命令，直接复用包内压缩/SFTP 模块。
- 去掉 config 加载时的 print 噪音。
- 修复 dataset_processing 中无效的 cv2.log 导入。
- 未复制原仓库 demo 资产（coco128、示例图片/视频），只并入代码和脚本。
