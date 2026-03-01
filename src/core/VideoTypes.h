#pragma once
/**
 * VideoTypes.h - 核心数据结构定义
 * 
 * 阶段 2: 增加 MPP 硬件解码相关字段
 * - MppFrame / MppBuffer 句柄 (用于生命周期管理)
 * - MppBufferDeleter 自定义删除器 (shared_ptr 引用归零时自动释放 MPP buffer)
 * - dma_fd / hor_stride / ver_stride 等零拷贝凭证
 */

#include <cstdint>
#include <string>
#include <vector>
#include <mutex>
#include <atomic>
#include <memory>
#include <iostream>

// MPP 头文件
#include <rockchip/rk_mpi.h>
#include <rockchip/mpp_buffer.h>
#include <rockchip/mpp_frame.h>

// 引入标准命名空间，方便直接使用 string, vector 等，适合新手阅读
using namespace std;

/**
 * ObjectBox - 目标检测框定义 (后续阶段推理时使用)
 */
struct ObjectBox
{
    int x, y, w, h;             // 目标在原始图像中的坐标 (左上角 x, y 和 宽高 w, h)
    int class_id;               // 目标的类别 ID (例如：0 代表人)
    float confidence;           // 检测结果的置信度 (0.0 ~ 1.0)
    string label;               // 目标的类别名称 (例如："person")
};

/**
 * VideoFrame - 核心视频帧对象
 * 该结构体贯穿整个流水线，通常以 shared_ptr<VideoFrame> 的形式在队列中传递
 * 
 * 阶段 2 关键变化:
 *   - mpp_frame 和 mpp_buffer 字段保存 MPP 句柄
 *   - 通过 MppBufferDeleter 自定义删除器确保 buffer 被正确归还给 MPP buffer pool
 *   - dma_fd 是零拷贝的核心凭证，后续 EGL 渲染和 RGA 预处理都依赖它
 */
struct VideoFrame
{
    uint64_t frame_id = 0;          // 视频帧的全局序号
    int channel_id = -1;            // 视频所属的通道 ID (0 ~ N-1)
    int width = 0;                  // 视频图像的实际宽度 (如 1920)
    int height = 0;                 // 视频图像的实际高度 (如 1080)
    int64_t timestamp_ms = 0;       // 采集到该帧时的时间戳 (毫秒)
    int64_t capture_time_ms = 0;    // 本地系统采集时间戳 (毫秒)
    
    // --- 阶段 1: 基础包信息 (用于验证网络连通性) ---
    int packet_size = 0;            // FFmpeg 读取到的 AVPacket 原始大小
    bool is_key_frame = false;      // 该帧是否为关键帧 (I 帧)

    // --- 阶段 2: 硬件解码与零拷贝核心凭证 ---
    MppFrame mpp_frame = nullptr;   // MPP 原始帧句柄 (释放时用)
    MppBuffer mpp_buffer = nullptr; // MPP 原始 Buffer 句柄
    int dma_fd = -1;                // 关键: DMA-BUF 文件描述符 (零拷贝核心凭证)
    int hor_stride = 0;             // 水平步长 (通常 width 按 16/64 字节对齐, 如 1920→1920 或 1984)
    int ver_stride = 0;             // 垂直步长 (通常 height 按 16 对齐, 如 1080→1088)
    size_t buf_size = 0;            // Buffer 总大小 (字节)
    int pixel_format = 0;          // 像素格式 (MPP_FMT_YUV420SP 即 NV12)

    // --- 阶段 4+: AI 推理结果 ---
    vector<ObjectBox> detect_results; // 存储该帧的检测目标列表
    mutex result_mutex;               // 用于保护检测结果的互斥锁
    atomic<bool> is_inferred{false};  // 标记该帧是否已经完成了 AI 推理
};

/**
 * MppBufferDeleter - VideoFrame 的自定义删除器
 * 
 * 当 shared_ptr<VideoFrame> 的引用计数归零时，自动释放 MppFrame。
 * MppFrame 内部会自动管理 MppBuffer 的引用计数，
 * 所以只需 deinit MppFrame 即可，不要手动调 mpp_buffer_put()。
 * 
 * 用法:
 *   auto frame = shared_ptr<VideoFrame>(new VideoFrame(), MppBufferDeleter());
 */
struct MppBufferDeleter
{
    void operator()(VideoFrame* frame)
    {
        if (frame)
        {
            if (frame->mpp_frame)
            {
                mpp_frame_deinit(&frame->mpp_frame);
                frame->mpp_frame = nullptr;
                frame->mpp_buffer = nullptr;
            }
            delete frame;
        }
    }
};

/**
 * ChannelConfig - 视频通道的配置信息
 * 从 channels.json 解析得到，用于 RTStreamer 管理多路流水线
 */
struct ChannelConfig
{
    int id = 0;                // 通道 ID (0 ~ N-1)
    string url;                // RTSP 视频流地址
    string name;               // 通道的易读名称 (例如："大门口摄像头")
    bool enabled = true;       // 是否启用该通道
};

