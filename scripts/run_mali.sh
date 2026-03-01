#!/bin/bash
# run_mali.sh - 强制使用 Mali GPU 运行 Stage 3

cd "$(dirname "$0")/../build"

# 强制使用 Mali GPU 的 EGL/GLES 库
export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/mali:$LD_LIBRARY_PATH

# 强制 Qt 使用 OpenGL ES (而不是桌面 OpenGL)
export QT_OPENGL=es2

# 使用 EGL 而不是 GLX
export QT_XCB_GL_INTEGRATION=xcb_egl

# 设置 EGL 平台为 X11
export EGL_PLATFORM=x11

# 调试信息
echo "========================================"
echo "  Mali GPU 环境配置"
echo "========================================"
echo "LD_LIBRARY_PATH: $LD_LIBRARY_PATH"
echo "QT_OPENGL: $QT_OPENGL"
echo "QT_XCB_GL_INTEGRATION: $QT_XCB_GL_INTEGRATION"
echo ""

# 运行程序
if [ -n "$1" ]; then
    ./RK3588_RTSP_Stage3 "$@"
else
    ./RK3588_RTSP_Stage3
fi
