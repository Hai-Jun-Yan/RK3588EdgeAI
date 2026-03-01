cmake_minimum_required(VERSION 3.15)
project(RK3588_RTSP_Stage6 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Qt MOC/UIC/RCC 自动处理
set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTORCC ON)
set(CMAKE_AUTOUIC ON)

# ============================================================
# Stage 6: 多路并发与配置化 (Production Scale)
# FFmpeg RTSP 解封装 + MPP 硬件解码 + EGL/OpenGL ES 渲染
# + RGA 硬件预处理 + RKNN NPU 推理 + YOLO 后处理
# + 检测框/标签叠加绘制 + RTStreamer 多路管理
# + 动态网格布局 + channels.json 配置化
# ============================================================

# --- Qt5 依赖 ---
find_package(Qt5 REQUIRED COMPONENTS Widgets OpenGL Gui)

# --- FFmpeg 依赖 (用于 RTSP demux) ---
find_package(PkgConfig REQUIRED)
pkg_check_modules(AVFORMAT REQUIRED libavformat)
pkg_check_modules(AVCODEC  REQUIRED libavcodec)
pkg_check_modules(AVUTIL   REQUIRED libavutil)

# --- MPP 依赖 (Rockchip 硬件解码) ---
pkg_check_modules(MPP REQUIRED rockchip_mpp)

# --- EGL / OpenGL ES / DRM ---
pkg_check_modules(EGL    REQUIRED egl)
pkg_check_modules(GLESV2 REQUIRED glesv2)
pkg_check_modules(DRM    REQUIRED libdrm)

# --- RGA 依赖 (Rockchip 硬件图像预处理) ---
pkg_check_modules(RGA REQUIRED librga)

# --- RKNN 依赖 (NPU 推理) ---
# RKNN 没有 pkg-config, 手动指定
find_library(RKNN_LIB rknnrt PATHS /usr/local/lib /usr/lib)
find_path(RKNN_INCLUDE_DIR rknn_api.h PATHS /usr/local/include /usr/local/include/rknn /usr/include)
if(NOT RKNN_LIB)
    message(FATAL_ERROR "RKNN library (librknnrt.so) not found!")
endif()
if(NOT RKNN_INCLUDE_DIR)
    message(FATAL_ERROR "RKNN header (rknn_api.h) not found!")
endif()
message(STATUS "RKNN lib: ${RKNN_LIB}")
message(STATUS "RKNN include: ${RKNN_INCLUDE_DIR}")

# --- 源文件 ---
set(SOURCES
    src/main.cpp
    src/core/VideoSource.cpp
    src/core/NPUThreadPool.cpp
    src/core/RTStreamer.cpp
    src/inference/RKNNWrapper.cpp
    src/inference/PostProcess.cpp
    src/gui/VideoWidget.cpp
    src/gui/MainWindow.cpp
)

set(HEADERS
    src/core/VideoSource.h
    src/core/VideoTypes.h
    src/core/ThreadSafeQueue.h
    src/core/NPUThreadPool.h
    src/core/RTStreamer.h
    src/inference/RKNNWrapper.h
    src/inference/PostProcess.h
    src/gui/VideoWidget.h
    src/gui/MainWindow.h
)

# --- 可执行文件 ---
add_executable(${PROJECT_NAME} ${SOURCES} ${HEADERS})

# --- Include 路径 ---
target_include_directories(${PROJECT_NAME} PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${AVFORMAT_INCLUDE_DIRS}
    ${AVCODEC_INCLUDE_DIRS}
    ${AVUTIL_INCLUDE_DIRS}
    ${MPP_INCLUDE_DIRS}
    ${EGL_INCLUDE_DIRS}
    ${GLESV2_INCLUDE_DIRS}
    ${DRM_INCLUDE_DIRS}
    ${RGA_INCLUDE_DIRS}
    ${RKNN_INCLUDE_DIR}
)

# --- 链接库 ---
target_link_libraries(${PROJECT_NAME} PRIVATE
    Qt5::Widgets
    Qt5::OpenGL
    Qt5::Gui
    ${AVFORMAT_LIBRARIES}
    ${AVCODEC_LIBRARIES}
    ${AVUTIL_LIBRARIES}
    ${MPP_LIBRARIES}
    ${EGL_LIBRARIES}
    ${GLESV2_LIBRARIES}
    ${DRM_LIBRARIES}
    ${RGA_LIBRARIES}
    ${RKNN_LIB}
    pthread
)

# --- 编译选项 ---
target_compile_options(${PROJECT_NAME} PRIVATE
    -Wall -Wextra -Wpedantic
    ${AVFORMAT_CFLAGS_OTHER}
    ${AVCODEC_CFLAGS_OTHER}
    ${AVUTIL_CFLAGS_OTHER}
    ${MPP_CFLAGS_OTHER}
    ${EGL_CFLAGS_OTHER}
    ${GLESV2_CFLAGS_OTHER}
    ${DRM_CFLAGS_OTHER}
    ${RGA_CFLAGS_OTHER}
)

# --- 安装 shader 文件到 build 目录 ---
file(COPY ${CMAKE_SOURCE_DIR}/assets DESTINATION ${CMAKE_BINARY_DIR})

# --- 输出信息 ---
message(STATUS "========================================")
message(STATUS "  Stage 6: Production Scale (Multi-Channel)")
message(STATUS "  Qt5:              ${Qt5_VERSION}")
message(STATUS "  FFmpeg avformat:  ${AVFORMAT_VERSION}")
message(STATUS "  FFmpeg avcodec:   ${AVCODEC_VERSION}")
message(STATUS "  FFmpeg avutil:    ${AVUTIL_VERSION}")
message(STATUS "  Rockchip MPP:     ${MPP_VERSION}")
message(STATUS "  EGL:              ${EGL_VERSION}")
message(STATUS "  GLESv2:           ${GLESV2_VERSION}")
message(STATUS "  DRM:              ${DRM_VERSION}")
message(STATUS "  RGA:              ${RGA_VERSION}")
message(STATUS "  RKNN:             ${RKNN_LIB}")
message(STATUS "========================================")
