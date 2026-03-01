#!/bin/bash
# ============================================================
# build.sh - Stage 6 编译脚本
# 
# 用法:
#   chmod +x scripts/build.sh
#   ./scripts/build.sh          # 普通编译
#   ./scripts/build.sh clean    # 清理后重新编译
#   ./scripts/build.sh run      # 编译并运行
# ============================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
BUILD_DIR="$PROJECT_DIR/build"

echo "=========================================="
echo "  Stage 6: Production Scale (Multi-Channel) - Build"
echo "  Project: $PROJECT_DIR"
echo "=========================================="

# 清理
if [ "$1" = "clean" ]; then
    echo "[BUILD] Cleaning build directory..."
    rm -rf "$BUILD_DIR"
fi

# 创建 build 目录
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

# CMake 配置
echo "[BUILD] Configuring with CMake..."
cmake "$PROJECT_DIR" -DCMAKE_BUILD_TYPE=Debug

# 编译
echo "[BUILD] Building..."
NPROC=$(nproc 2>/dev/null || echo 4)
cmake --build . -j"$NPROC"

echo ""
echo "=========================================="
echo "  Build successful!"
echo "  Binary: $BUILD_DIR/RK3588_RTSP_Stage6"
echo "=========================================="

# 运行
if [ "$1" = "run" ]; then
    echo ""
    echo "[BUILD] Running Stage 6..."
    echo ""
    cd "$PROJECT_DIR"
    "$BUILD_DIR/RK3588_RTSP_Stage6" "$PROJECT_DIR/config/channels.json"
fi
