#!/bin/bash
set -e pipefail

# 显示帮助信息
function usage() {
    cat << EOF
Usage: $0 [-d BASE_DIR] [-p OUT_PREFIX] [-n NPROC] [-h]

压缩指定目录下的所有folder_*子目录为tar.zst格式

选项:
  -d BASE_DIR    要处理的基准目录 (默认: /tmp)
  -p OUT_PREFIX  输出文件的前缀名 (默认: archive)
  -n NPROC       并行压缩的进程数 (默认: 8，需为正整数)
  -h             显示此帮助信息并退出
EOF
}

# 默认参数设置
OUT_PREFIX="archive"
NPROC=8
BASE_DIR="/tmp"       # 默认使用当前目录

# 解析命令行参数
while getopts ":d:p:n:h" opt; do
    case $opt in
        d) BASE_DIR="$OPTARG"
        ;;
        p) OUT_PREFIX="$OPTARG"
        ;;
        n) NPROC="$OPTARG"
        ;;
        h) usage ; exit 0
        ;;
        \?) echo "Invalid option -$OPTARG" >&2 ; usage >&2 ; exit 1
        ;;
        :) echo "Option -$OPTARG requires an argument." >&2 ; usage >&2 ; exit 1
        ;;
    esac
done


# 参数验证
# 检查基准目录是否存在
if [ ! -d "$BASE_DIR" ]; then
    echo "错误: 基准目录 '$BASE_DIR' 不存在或不是目录" >&2
    exit 1
fi

# 检查进程数是否为正整数
if ! [[ "$NPROC" =~ ^[1-9][0-9]*$ ]]; then
    echo "错误: 进程数 NPROC 必须是正整数，当前值: $NPROC" >&2
    exit 1
fi


# 确保输出目录存在
OUT_DIR="$BASE_DIR/compressed"
mkdir -p "$OUT_DIR" || {
    echo "错误: 无法创建输出目录 '$OUT_DIR'" >&2
    exit 1
}



# 压缩函数
compress_folder() {
    local folder="$1"
    local name=$(basename "$folder")
    local out_file="$OUT_DIR/${OUT_PREFIX}_${name}.tar.zst"

    # 检查输入文件夹是否有效
    if [ ! -d "$folder" ]; then
        echo "警告: 跳过无效目录 '$folder' (不存在或不是目录)" >&2
        return 1
    fi

    echo "开始压缩: $name -> $out_file"
    
    # 压缩命令：抑制文件变化警告，使用指定线程数和高压缩率
    if ! tar --warning=no-file-changed -cf - -C "$(dirname "$folder")" "$name" | zstd -T"$NPROC" -19 -o "$out_file"; then
        echo "错误: 压缩 '$name' 失败" >&2
        # 清理失败的输出文件
        [ -f "$out_file" ] && rm -f "$out_file"
        return 1
    fi

    echo "完成压缩: $name"
    return 0
}



# compress_folder() {
#     folder="$1"
#     name=$(basename "$folder")
#     out_dir="$BASE_DIR/compressed"
#     out_file="$out_dir/${OUT_PREFIX}_${name}.tar.zst"

#     echo "Compressing $name -> $out_file"

#     # 使用 tar + zstd 多线程压缩（比 xz 更快）
#     tar -cf - -C "$(dirname "$folder")" "$name" | zstd -T$NPROC -19 -o "$out_file"
# }

# export -f compress_folder

# # 遍历 folder_* 并行压缩
# find "$BASE_DIR" -maxdepth 1 -type d -name "folder_*" | xargs -n1 -P"$NPROC" -I{} bash -c 'compress_folder "$@"' _ {}
