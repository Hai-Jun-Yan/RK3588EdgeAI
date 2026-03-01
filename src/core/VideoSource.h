#pragma once
/**
 * VideoSource.h - 视频采集与硬件解码模块
 * 
 * 阶段 3: RTSP 解封装 (FFmpeg) + MPP 硬件解码 + 渲染队列输出
 * - RTSP 连接与断线重连 (继承自 Stage 1)
 * - SPS/PPS 提取并发送给 MPP
 * - AVPacket → MPP 解码 → MppFrame → dma_fd
 * - 使用 MppBufferDeleter 管理 buffer 生命周期
 * - 解码后的帧 Push 到渲染队列供 VideoWidget 消费
 */

#include <string>
#include <vector>
#include <thread>
#include <atomic>
#include <functional>
#include <memory>
#include <map>

// FFmpeg C 头文件引入
extern "C"
{
#include <libavformat/avformat.h>
#include <libavcodec/avcodec.h>
#include <libavutil/avutil.h>
}

// MPP 头文件
#include <rockchip/rk_mpi.h>
#include <rockchip/mpp_buffer.h>
#include <rockchip/mpp_frame.h>
#include <rockchip/mpp_packet.h>

#include "core/VideoTypes.h"
#include "core/ThreadSafeQueue.h"

// 引入标准命名空间，方便新手阅读
using namespace std;

/**
 * VideoSource 类负责从 RTSP 地址拉取视频流
 */
class VideoSource
{
public:
    /**
     * 构造函数
     * @param channel_id 通道唯一标识 ID
     * @param rtsp_url RTSP 视频流地址
     */
    VideoSource(int channel_id, const string& rtsp_url);

    /**
     * 析构函数
     */
    ~VideoSource();

    // 禁止对象拷贝和赋值
    VideoSource(const VideoSource&) = delete;
    VideoSource& operator=(const VideoSource&) = delete;

    /**
     * 启动视频采集线程
     * @return 成功启动返回 true
     */
    bool start();

    /**
     * 停止视频采集线程 (线程安全)
     * 包含完整清理: 停线程 + 释放 MPP/FFmpeg 资源
     */
    void stop();

    /**
     * 仅停止采集线程 (不释放 MPP/FFmpeg 资源)
     * 用于分步清理: 先 stopThread → 清空外部队列 → 再 releaseResources
     * 这样可以确保队列中的帧在 MPP 销毁前被释放
     */
    void stopThread();

    /**
     * 释放 MPP 解码器和 FFmpeg 流资源
     * 必须在所有引用本解码器输出帧的队列清空后调用
     */
    void releaseResources();

    /**
     * 检查当前视频源是否正在运行
     * @return 运行中返回 true
     */
    bool isRunning() const
    {
        return m_running.load();
    }

    /**
     * 获取当前通道的 ID
     * @return 通道 ID
     */
    int channelId() const
    {
        return m_channel_id;
    }

    /**
     * 获取视频流的分辨率和编码信息
     */
    int width() const
    {
        return m_width;
    }
    int height() const
    {
        return m_height;
    }
    string codecName() const
    {
        return m_codec_name;
    }

    /**
     * 统计信息接口
     */
    uint64_t totalPackets() const
    {
        return m_total_packets.load();
    }
    uint64_t totalBytes() const
    {
        return m_total_bytes.load();
    }
    uint64_t keyFrames() const
    {
        return m_key_frames.load();
    }
    uint64_t decodedFrames() const
    {
        return m_decoded_frames.load();
    }

    /**
     * 设置渲染队列 (Stage 3 新增)
     * 解码后的帧会被 push 到此队列供 VideoWidget 消费
     * @param queue 渲染队列指针，nullptr 表示不输出
     */
    void setRenderQueue(ThreadSafeQueue<std::shared_ptr<VideoFrame>>* queue)
    {
        m_renderQueue = queue;
    }

    /**
     * 设置推理队列 (Stage 4 新增)
     * 解码后的帧会被同时 push 到推理队列供 NPUThreadPool 消费
     * @param queue 推理队列指针，nullptr 表示不推理
     */
    void setInferQueue(ThreadSafeQueue<std::shared_ptr<VideoFrame>>* queue)
    {
        m_inferQueue = queue;
    }

private:
    /**
     * 内部函数：打开 RTSP 流
     * @return 成功打开返回 true
     */
    bool openStream();

    /**
     * 内部函数：关闭当前流连接并释放 FFmpeg 相关资源
     */
    void closeStream();

    /**
     * 内部函数：提取视频流中的 SPS/PPS (MPP 解码必需)
     */
    void extractExtradata();

    /**
     * 内部函数：初始化 MPP 硬件解码器
     * 根据编码格式 (H.264/H.265) 创建 MPP 上下文
     * @return 成功返回 true
     */
    bool initMppDecoder();

    /**
     * 内部函数：销毁 MPP 解码器并释放其占用的资源
     */
    void destroyMppDecoder();

    /**
     * 内部函数：将 SPS/PPS extradata 发送给 MPP 解码器
     * MPP 必须先收到 SPS/PPS 才能正确解码后续帧
     * @return 成功返回 true
     */
    bool sendExtradataToMpp();

    /**
     * 内部函数：将一个 AVPacket 送入 MPP 解码器
     * @param pkt FFmpeg 读取到的 H.264/H.265 压缩数据包
     * @return 成功返回 true
     */
    bool sendPacketToMpp(AVPacket* pkt);

    /**
     * 内部函数：从 MPP 解码器获取解码后的帧
     * 解码成功时构建 VideoFrame 并通过回调或队列输出
     */
    void receiveDecodedFrames();

    /**
     * 内部函数：处理 MPP 的 info change 事件 (分辨率变化)
     * @param frame MPP 报告分辨率变化的帧
     */
    void handleInfoChange(MppFrame frame);

    /**
     * 内部函数：在独立线程中运行的读取与解码循环
     */
    void readLoop();

    /**
     * 内部函数：处理断线重连逻辑 (采用指数退避策略)
     */
    void reconnect();

    /**
     * 内部函数：FFmpeg 的中断回调，用于控制网络阻塞超时
     */
    static int interruptCallback(void* opaque);

private:
    // --- 配置信息 ---
    int m_channel_id;                   // 通道 ID
    string m_rtsp_url;             // RTSP 地址

    // --- FFmpeg 相关的上下文句柄 ---
    AVFormatContext* m_format_ctx = nullptr; // FFmpeg 解封装上下文
    int m_video_stream_idx = -1;             // 视频流在文件中的索引位置
    vector<uint8_t> m_extradata;        // 存储提取的 SPS/PPS 数据
    int m_codec_id = 0;                      // 视频编码格式 ID (如 H264/H265)

    // --- MPP 硬件解码器相关 ---
    MppCtx m_mpp_ctx = nullptr;              // MPP 上下文句柄
    MppApi* m_mpp_api = nullptr;             // MPP API 函数指针集
    MppCodingType m_mpp_coding_type = MPP_VIDEO_CodingUnused; // MPP 编码类型
    bool m_mpp_initialized = false;          // MPP 是否已初始化
    bool m_mpp_info_change_ready = false;    // MPP 是否已完成 info change 握手

    // --- 视频流属性 ---
    int m_width = 0;                         // 视频宽度
    int m_height = 0;                        // 视频高度
    string m_codec_name;                // 编码器名称字符串

    // --- 线程与状态控制 ---
    thread m_thread;                    // 采集线程对象
    atomic<bool> m_running{false};           // 是否正在运行的标志
    atomic<bool> m_should_stop{false};       // 是否需要停止的原子变量

    // --- 断线重连相关变量 ---
    atomic<bool> m_reconnecting{false};      // 是否正在重连中
    int m_reconnect_count = 0;               // 当前重连尝试次数
    static constexpr int MAX_RECONNECT_DELAY = 30; // 最大重连等待间隔 (秒)

    // --- 数据统计变量 ---
    atomic<uint64_t> m_total_packets{0};     // 累计收到的包数
    atomic<uint64_t> m_total_bytes{0};       // 累计收到的字节数
    atomic<uint64_t> m_key_frames{0};        // 累计收到的关键帧数
    atomic<uint64_t> m_decoded_frames{0};    // 累计成功解码的帧数
    uint64_t m_frame_count = 0;              // 当前读取到的帧计数值

    // --- Stage 3: 渲染队列输出 ---
    ThreadSafeQueue<std::shared_ptr<VideoFrame>>* m_renderQueue = nullptr;

    // --- Stage 4: 推理队列输出 ---
    ThreadSafeQueue<std::shared_ptr<VideoFrame>>* m_inferQueue = nullptr;

    // --- 延迟统计相关 ---
    map<int64_t, int64_t> m_pts_map;     // 映射: PTS (源时间戳) -> 接收时间 (本地时间戳)
    mutex m_pts_map_mutex;               // 保护映射表的锁
};

