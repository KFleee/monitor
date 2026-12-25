#!/bin/sh
# Mac 原生检测进程: ANE CoreML 检测(640) + ONNX 姿态(416), 供容器经 17321 调用
# 用法: ./run_native_detector.sh  (日志追加到 native_detector.log)
set -eu
cd "$(dirname "$0")"
exec env DETECT_MODEL_COREML="${DETECT_MODEL_COREML:-$PWD/models/yolo26s_person_v2_640.mlpackage}" \
    DETECT_INPUT=640 POSE_INPUT=416 DETECT_CONF=0.10 DET_NATIVE_PORT="${DET_NATIVE_PORT:-17321}" \
    "$PWD/../venv/bin/python" -u native_detector.py \
    >> native_detector.log 2>&1
