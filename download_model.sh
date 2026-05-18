#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR="$(cd "$(dirname "$0")" && pwd)/models"
mkdir -p "$MODEL_DIR"

# 定义下载模型的函数
download_model() {
    local size=$1
    local HEF="$MODEL_DIR/yolov8${size}.hef"
    local LOCAL="/usr/share/hailo-models/yolov8${size}_h8.hef"
    local URL="https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v2.14.0/hailo8/yolov8${size}.hef"

    # 1. 如果本地 models 目录下已经有该文件，跳过
    if [[ -f "$HEF" ]]; then
        echo "[skip] yolov8${size}.hef already exists ($(du -h "$HEF" | cut -f1))"
        return 0
    fi

    # 2. 如果系统目录有该文件，直接复制
    if [[ -f "$LOCAL" ]]; then
        echo "[copy] Using system model: $LOCAL"
        cp "$LOCAL" "$HEF"
        echo "[done] $(du -h "$HEF" | cut -f1) -> $HEF"
        return 0
    fi

    # 3. 否则从 Hailo Model Zoo 下载
    echo "[download] yolov8${size}.hef from Hailo Model Zoo..."
    if ! curl -L --fail --retry 3 -o "$HEF" "$URL"; then
        rm -f "$HEF"
        echo "!! Download failed for yolov8${size}.hef. Try manually:"
        echo "   cp $LOCAL $HEF"
        return 1
    fi
    echo "[done] $(du -h "$HEF" | cut -f1) -> $HEF"
}

# 依次调用函数，下载 n, s, m 三个尺寸的模型
echo "=== 开始批量下载 YOLOv8 模型 ==="
download_model "n"
download_model "s"
download_model "m"
echo "=== 所有模型处理完毕 ==="