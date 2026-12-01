# YOLO 数据集准备与增强 (data-enhancement/v1)

本目录把原 /code/data_enhancement 里的一次性脚本整合成一套可参数化的命令，
用于 YOLO 数据集清洗、划分、增强、格式转换和打包上传。所有路径都由命令行传入，
不再依赖作者机器上的写死路径。

入口是 enhance.py，规则与示例见下文。训练、验证分别见
[../training/SPEC.md](../training/SPEC.md) 和 [../val/VAL.md](../val/VAL.md)。

## 1. 依赖

- 必需：Python 3.9+、opencv-python、numpy。
- 可选：albumentations（只有 augment 需要）。
- 可选：PyYAML（--data 读类别名、voc2yolo --write-data-yaml 需要）。

    pip install opencv-python numpy
    pip install albumentations
    pip install pyyaml

## 2. 目录

    tools/data-tools/
    ├── enhance.py              # 统一 CLI
    ├── datatools.py            # 统一入口（核心 + 高级命令）
    ├── server.py               # Web UI 服务
    ├── DATAOPS.md              # 本文件
    ├── utils/
    │   ├── pathutils.py        # images/labels 目录发现、路径映射
    │   └── yolo.py             # 标签读写
    └── scripts/
        ├── compress_split.sh   # folder_* -> tar.zst + sha256
        ├── extract_archives.sh # 校验、解包、合并
        └── upload_archives.sh  # rsync 断点重试上传

## 3. 通用约定

- --images 和 --labels 默认按文件名主干一一对应；加 --recursive 时保留相对子目录。
- 空标签文件表示背景图，不会被当作缺标签。
- 除 record-video 外，会写文件的命令都支持 --dry-run，先打印计划再执行。
- convert-jpg 按顺序扁平命名；其余命令在 --recursive 时保留相对子目录。
- 默认尽量不破坏原数据：find-unlabeled、extract、split、split-folders 默认复制，
  需要移动时显式加 --move。
- 输出目录已存在时按同名覆盖；重要数据请先在副本上试跑。

## 4. 命令

以下示例中：

    PY=/path/to/venv/bin/python
    ENH=tools/data-tools/datatools.py

### 4.1 统计与检查

    $PY $ENH count --labels /data/ds/labels --classes Drone,Car
    $PY $ENH count --labels /data/ds/labels --data /data/ds/data.yaml --json counts.json
    $PY $ENH find-unlabeled --images /data/ds/images --labels /data/ds/labels --out /data/ds/unlabeled
    $PY $ENH empty-labels --images /data/ds/images --labels /data/ds/labels

| 命令 | 原脚本 | 说明 |
|---|---|---|
| count | count_labels.py | 统计每个 class 的目标框数量，可输出 JSON |
| find-unlabeled | findNone.py | 挑出没有标签文件的图片，默认复制 |
| empty-labels | create_none_labels.py | 给无标签图片补空 txt |

### 4.2 清洗与重命名

    # 0->1, 2->1, 4->3；默认保留未映射类别，加 --drop-unmapped 才删除
    $PY $ENH remap-labels --labels /data/ds/labels --mapping "0=1,2=1,4=3"

    # 删除宽 >0.5 或高 >0.8 的目标框；默认保留图片和空标签
    $PY $ENH filter-large --images /data/ds/images --labels /data/ds/labels

    # 顺序重命名，图片和标签同步；缺标签默认补空文件
    $PY $ENH rename --images /data/ds/images --labels /data/ds/labels --prefix img_ --digits 6

| 命令 | 原脚本 | 说明 |
|---|---|---|
| remap-labels | label_change.py | 类别 id 重映射 |
| filter-large | optimized_tag.py | 删除过大的目标框 |
| rename | rename_img_labels.py | 顺序重命名图片和标签 |

filter-large 默认不删除图片；确认要丢弃整张图时加 --delete-if-empty。
rename 采用两阶段临时文件名，目标已存在且不在源集合中时会拒绝执行；
确认覆盖时加 --overwrite。

### 4.3 划分与抽样

    # 7:3 划分，seed 固定后可复现
    $PY $ENH split --images /data/ds/images --labels /data/ds/labels --out /data/ds/coco73 --val-ratio 0.3 --seed 0

    # 按 10% 概率抽取图片+标签
    $PY $ENH extract --base /data/ds --prob 0.1 --seed 0

    # 随机抽 400 张图（可带标签）做 RKNN 校验集
    $PY $ENH sample --images /data/ds/images --labels /data/ds/labels --out /data/rk400 --count 400 --seed 0

    # 每 5000 张切一个 folder_N；无标签图片进 folder_back
    $PY $ENH split-folders --base /data/ds --out /data/split --limit 5000

    # 只切图片、不要求标签
    $PY $ENH split-folders --images /data/ds/images --out /data/split --limit 1000 --no-labels

| 命令 | 原脚本 | 说明 |
|---|---|---|
| split | partition_dataset.py | train/val/test 划分，输出 images/labels 子目录 |
| extract | random_extract.py | 按概率抽取成对图片和标签 |
| sample | create_rk_dataset.py | 随机抽固定数量图片，写 sample.txt |
| split-folders | split_datas_file.py / split_imgs_file.py | 按数量切 folder_N |

split 输出结构：

    OUT/images/{train,val,test}/...
    OUT/labels/{train,val,test}/...

partition_dataset_demo.py 的 tight/loose 双标签划分，可以用同一份图片和同一个
--seed 跑两次 split，分别指向两套标签目录，得到完全一致的图片划分。

### 4.4 增强与转换

    # albumentations 增强，每张图生成 1 份
    $PY $ENH augment --images /data/ds/images --labels /data/ds/labels --out /data/ds/aug --times 1

    # 70% 概率生成运动模糊副本，框按 degree 扩张
    $PY $ENH motion-blur --images /data/ds/images --labels /data/ds/labels --out /data/ds/blur --prob 0.7 --degree-min 2 --degree-max 20

    # 按每个 YOLO 框裁出单目标图片
    $PY $ENH crop --images /data/ds/images --labels /data/ds/labels --out /data/ds/crops

    # 批量转 JPG 并顺序命名
    $PY $ENH convert-jpg --input /data/raw --out /data/ds/images --prefix image_ --digits 6

    # Pascal VOC XML -> YOLO，并划分 train/val
    $PY $ENH voc2yolo --images /data/voc/JPEGImages --annotations /data/voc/Annotations --out /data/voc_yolo --classes Drone,Car --train-ratio 0.8 --write-data-yaml

| 命令 | 原脚本 | 说明 |
|---|---|---|
| augment | data_augmentation.py | GaussNoise/翻转/亮度/形态学/ZoomBlur |
| motion-blur | motionblur_img_txt.py | 运动模糊图 + 扩张后的标签 |
| crop | crop_image_from_yolo_txt.py | 按框裁剪单目标 |
| convert-jpg | move_rename_img.py | 批量转 JPG、处理透明通道 |
| voc2yolo | xmltoyolo.py | VOC XML 转 YOLO 并划分 |

augment 的输出为 OUT/images/*.jpg 和 OUT/labels/*.txt。
motion-blur 的输出为 OUT/images/blur_*.jpg 和 OUT/labels/blur_*.txt。
voc2yolo 输出 images/{train,val}、labels/{train,val}、train.txt、val.txt；
加 --write-data-yaml 时再写 data.yaml（需要 PyYAML）。

### 4.5 摄像头录制

    $PY $ENH record-video --out /data/videos/capture.mp4 --camera 0 --width 640 --height 480 --fps 30 --duration 60

无显示环境加 --no-preview。按 q 可提前结束。

## 5. 压缩、解包、上传

    # folder_1 ... -> compressed/archive_folder_1.tar.zst + .sha256
    tools/data-tools/scripts/compress_split.sh /data/split

    # 校验 sha256、解包到临时目录，再合并到目标目录
    tools/data-tools/scripts/extract_archives.sh /data/split/compressed /data/extract /data/merged --cleanup

    # rsync 上传，失败自动重试
    tools/data-tools/scripts/upload_archives.sh /data/split/compressed ubuntu@example.com /data

## 6. 与训练/验证工具的关系

- split / voc2yolo 生成的目录可以直接写进 train/v1 的 data.yaml。
- 清洗、增强后的数据再交给 tools/training/train.py 训练。
- 多模型对比使用 tools/val/val.py；验证集划分保持同一 seed 和同一份图片列表。
- 视频抽帧、前景合成、压缩上传等完整工作流见 [ADVANCED.md](ADVANCED.md)。
- 本工具只处理数据，不训练、不验证、不修改权重。

## 7. 安全与可复现

- 所有随机命令都有 --seed；同图片列表、同 seed、同参数得到同结果。
- split 按整张图片划分，不会把同一张图同时放进 train 和 val。
- remap-labels 默认保留未映射目标，避免误删标注。
- filter-large 默认保留图片；只有显式 --delete-if-empty 才删除图片和标签。
- rename 先写临时名再落最终名，避免批量改名时互相覆盖。
