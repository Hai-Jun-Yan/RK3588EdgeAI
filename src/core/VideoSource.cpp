/**

 * VideoSource.cpp - RTSP 视频采集 + MPP 硬件解码模块实现
 * 
 * Stage 3: FFmpeg RTSP 解封装 + Rockchip MPP 硬件解码 + 渲染队列输出
 * - TCP 传输模式 (生产环境推荐)
 * - 5 秒连接/读取超时
 * - SPS/PPS 提取并送入 MPP
 * - AVPacket → MPP 解码 → MppFrame → dma_fd
 * - MppBufferDeleter 自动管理 buffer 生命周期
 * - 解码帧 Push 到渲染队列供 VideoWidget 消费
 * - 指数退避自动重连 (1s, 2s, 4s, 8s, ... 最大 30s)
 * - 统计信息 (包数/字节数/关键帧数/解码帧数)
 */

#include "core/VideoSource.h"
#include <cstdio>
#include <cstring>
#include <chrono>
#include <algorithm>
#include <iostream>

using namespace std;
using namespace std::chrono;
using namespace std::this_thread;

// ============================================================
// 构造函数 / 析构函数
// ============================================================

/**
 * 构造函数
 * @param channel_id 通道 ID
 * @param rtsp_url RTSP 地址
 */
VideoSource::VideoSource(int channel_id, const string& rtsp_url)
    : m_channel_id(channel_id)
    , m_rtsp_url(rtsp_url)
{
}

/**
 * 析构函数，确保停止线程
 */
VideoSource::~VideoSource()
{
    stop();
}

// ============================================================
// 公共接口
// ============================================================

/**
 * 启动视频采集
 * @return 成功返回 true，否则返回 false
 */
bool VideoSource::start()
{
    if (m_running.load())
    {
        cerr << "[CH" << m_channel_id << "] 已经在运行中" << endl;
        return false;
    }

    m_should_stop.store(false);
    m_running.store(true);
    m_reconnect_count = 0;

    // 创建后台线程执行读取循环
    m_thread = thread(&VideoSource::readLoop, this);
    cout << "[CH" << m_channel_id << "] 视频源已启动: " << m_rtsp_url << endl;
    return true;
}

/**
 * 停止视频采集 (完整清理: 停线程 + 释放资源)
 */
void VideoSource::stop()
{
    stopThread();
    releaseResources();
    cout << "[CH" << m_channel_id << "] 视频源已停止。累计包数: " << m_total_packets.load() 
         << ", 字节数: " << m_total_bytes.load() << ", 关键帧数: " << m_key_frames.load() 
         << ", 解码帧数: " << m_decoded_frames.load() << endl;
}

/**
 * 仅停止采集线程 (不释放 MPP/FFmpeg 资源)
 */
void VideoSource::stopThread()
{
    m_should_stop.store(true);
    m_running.store(false);

    if (m_thread.joinable())
    {
        m_thread.join();
    }
}

/**
 * 释放 MPP 解码器和 FFmpeg 流资源
 * 必须在所有队列帧释放后调用
 */
void VideoSource::releaseResources()
{
    closeStream();
    destroyMppDecoder();
}

// ============================================================
// RTSP 连接管理
// ============================================================

/**
 * 打开 RTSP 流连接
 * @return 成功返回 true
 */
bool VideoSource::openStream()
{
    AVDictionary* options = nullptr;

    // 1. 设置传输协议为 TCP (比 UDP 更稳定，适合生产环境)
    av_dict_set(&options, "rtsp_transport", "tcp", 0);

    // 2. 超时设置 (单位：微秒)
    av_dict_set(&options, "stimeout", "5000000", 0);    // 连接超时 5 秒
    av_dict_set(&options, "timeout",  "5000000", 0);    // 读取超时 5 秒

    // 3. 缓冲区设置，用于减少直播延迟
    av_dict_set(&options, "buffer_size", "1024000", 0); // 1MB 缓冲区
    av_dict_set(&options, "max_delay",   "500000", 0);  // 最大延迟 500ms

    // 4. 分配 FFmpeg 的 FormatContext，并设置中断回调，防止网络卡死
    m_format_ctx = avformat_alloc_context();
    if (!m_format_ctx)
    {
        cerr << "[CH" << m_channel_id << "][RTSP] 无法分配 AVFormatContext" << endl;
        av_dict_free(&options);
        return false;
    }
    m_format_ctx->interrupt_callback.callback = interruptCallback;
    m_format_ctx->interrupt_callback.opaque = this;

    // 5. 尝试打开输入流
    cout << "[CH" << m_channel_id << "][RTSP] 正在连接: " << m_rtsp_url << endl;

    int ret = avformat_open_input(&m_format_ctx, m_rtsp_url.c_str(), nullptr, &options);
    av_dict_free(&options);

    if (ret < 0)
    {
        char errbuf[256];
        av_strerror(ret, errbuf, sizeof(errbuf));
        cerr << "[CH" << m_channel_id << "][RTSP] 打开失败: " << errbuf << " (错误码: " << ret << ")" << endl;
        m_format_ctx = nullptr;  // 失败时 FFmpeg 内部会释放 context
        return false;
    }

    // 6. 探测流信息 (如分辨率、编码格式等)
    ret = avformat_find_stream_info(m_format_ctx, nullptr);
    if (ret < 0)
    {
        char errbuf[256];
        av_strerror(ret, errbuf, sizeof(errbuf));
        cerr << "[CH" << m_channel_id << "][RTSP] 获取流信息失败: " << errbuf << endl;
        closeStream();
        return false;
    }

    // 7. 查找最佳的视频流索引
    m_video_stream_idx = av_find_best_stream(m_format_ctx, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (m_video_stream_idx < 0)
    {
        cerr << "[CH" << m_channel_id << "][RTSP] 未找到视频流" << endl;
        closeStream();
        return false;
    }

    // 8. 提取视频流的宽高和编码 ID
    AVCodecParameters* codecpar = m_format_ctx->streams[m_video_stream_idx]->codecpar;
    m_width = codecpar->width;
    m_height = codecpar->height;
    m_codec_id = codecpar->codec_id;

    const AVCodecDescriptor* desc = avcodec_descriptor_get(static_cast<AVCodecID>(m_codec_id));
    m_codec_name = desc ? desc->name : "unknown";

    // 9. 提取 SPS/PPS 数据 (MPP 硬件解码必需)
    extractExtradata();

    // 10. 确定 MPP 编码类型
    if (m_codec_id == AV_CODEC_ID_H264)
    {
        m_mpp_coding_type = MPP_VIDEO_CodingAVC;
    }
    else if (m_codec_id == AV_CODEC_ID_HEVC)
    {
        m_mpp_coding_type = MPP_VIDEO_CodingHEVC;
    }
    else
    {
        cerr << "[CH" << m_channel_id << "][RTSP] 不支持的编码格式: " << m_codec_name << endl;
        closeStream();
        return false;
    }

    cout << "[CH" << m_channel_id << "][RTSP] 连接成功! 分辨率: " << m_width << "x" << m_height 
         << ", 编码: " << m_codec_name << ", 额外数据: " << m_extradata.size() << " 字节" << endl;

    return true;
}

/**
 * 关闭输入流并释放资源
 */
void VideoSource::closeStream()
{
    if (m_format_ctx)
    {
        avformat_close_input(&m_format_ctx);
        m_format_ctx = nullptr;
    }
    m_video_stream_idx = -1;
}

/**
 * 从视频流中提取 SPS/PPS 等额外数据
 */
void VideoSource::extractExtradata()
{
    if (!m_format_ctx || m_video_stream_idx < 0)
    {
        return;
    }

    AVCodecParameters* codecpar = m_format_ctx->streams[m_video_stream_idx]->codecpar;

    if (codecpar->extradata && codecpar->extradata_size > 0)
    {
        m_extradata.assign(codecpar->extradata,
                           codecpar->extradata + codecpar->extradata_size);

        const char* codec_str = (codecpar->codec_id == AV_CODEC_ID_H264) ? "H.264" : "H.265";
        cout << "[CH" << m_channel_id << "][RTSP] 提取到 SPS/PPS: " << codecpar->extradata_size 
             << " 字节 (编码: " << codec_str << ")" << endl;
    }
    else
    {
        cerr << "[CH" << m_channel_id << "][RTSP] 警告: 未找到 SPS/PPS 数据！" << endl;
    }
}

// ============================================================
// MPP 硬件解码器管理
// ============================================================

/**
 * 初始化 MPP 硬件解码器
 * @return 成功返回 true
 */
bool VideoSource::initMppDecoder()
{
    if (m_mpp_initialized)
    {
        return true;
    }

    // 1. 创建 MPP 上下文
    MPP_RET ret = mpp_create(&m_mpp_ctx, &m_mpp_api);
    if (ret != MPP_OK)
    {
        cerr << "[CH" << m_channel_id << "][MPP] mpp_create 失败: " << ret << endl;
        return false;
    }

    // 2. 设置解码器为分帧输入模式 (need_split = 1)
    // 这对于 RTSP 流很重要，因为一个 AVPacket 可能包含多个 NAL 单元
    RK_U32 need_split = 1;
    ret = m_mpp_api->control(m_mpp_ctx, MPP_DEC_SET_PARSER_SPLIT_MODE, &need_split);
    if (ret != MPP_OK)
    {
        cerr << "[CH" << m_channel_id << "][MPP] 设置分帧模式失败: " << ret << endl;
    }

    // 3. 初始化解码器
    ret = mpp_init(m_mpp_ctx, MPP_CTX_DEC, m_mpp_coding_type);
    if (ret != MPP_OK)
    {
        cerr << "[CH" << m_channel_id << "][MPP] mpp_init 失败: " << ret << endl;
        mpp_destroy(m_mpp_ctx);
        m_mpp_ctx = nullptr;
        m_mpp_api = nullptr;
        return false;
    }

    m_mpp_initialized = true;
    m_mpp_info_change_ready = false;

    cout << "[CH" << m_channel_id << "][MPP] 解码器初始化成功 (编码类型: " 
         << (m_mpp_coding_type == MPP_VIDEO_CodingAVC ? "H.264" : "H.265") << ")" << endl;

    return true;
}

/**
 * 销毁 MPP 解码器
 */
void VideoSource::destroyMppDecoder()
{
    if (m_mpp_ctx)
    {
        // 发送 EOS 并 reset
        m_mpp_api->reset(m_mpp_ctx);
        mpp_destroy(m_mpp_ctx);
        m_mpp_ctx = nullptr;
        m_mpp_api = nullptr;
    }
    m_mpp_initialized = false;
    m_mpp_info_change_ready = false;
    cout << "[CH" << m_channel_id << "][MPP] 解码器已销毁" << endl;
}

/**
 * 将 SPS/PPS extradata 发送给 MPP
 * @return 成功返回 true
 */
bool VideoSource::sendExtradataToMpp()
{
    if (m_extradata.empty())
    {
        cerr << "[CH" << m_channel_id << "][MPP] 无 extradata 可发送" << endl;
        return false;
    }

    MppPacket packet = nullptr;
    MPP_RET ret = mpp_packet_init(&packet, m_extradata.data(), m_extradata.size());
    if (ret != MPP_OK)
    {
        cerr << "[CH" << m_channel_id << "][MPP] 创建 extradata packet 失败" << endl;
        return false;
    }

    mpp_packet_set_pts(packet, 0);
    mpp_packet_set_dts(packet, 0);
    // 标记为 extradata 包 (SPS/PPS)
    mpp_packet_set_extra_data(packet);

    // 循环尝试送入，直到成功或超时
    int retry = 0;
    do
    {
        ret = m_mpp_api->decode_put_packet(m_mpp_ctx, packet);
        if (ret == MPP_OK)
        {
            break;
        }
        sleep_for(milliseconds(2));
        retry++;
    } while (ret != MPP_OK && retry < 50 && !m_should_stop.load());

    mpp_packet_deinit(&packet);

    if (ret != MPP_OK)
    {
        cerr << "[CH" << m_channel_id << "][MPP] 发送 extradata 失败: " << ret << endl;
        return false;
    }

    cout << "[CH" << m_channel_id << "][MPP] extradata 已发送 (" << m_extradata.size() << " 字节)" << endl;
    return true;
}

/**
 * 将一个 AVPacket 送入 MPP 解码器
 * @param pkt FFmpeg 读取到的压缩数据包
 * @return 成功返回 true
 */
bool VideoSource::sendPacketToMpp(AVPacket* pkt)
{
    if (!pkt || !m_mpp_ctx)
    {
        return false;
    }

    MppPacket packet = nullptr;
    MPP_RET ret = mpp_packet_init(&packet, pkt->data, pkt->size);
    if (ret != MPP_OK)
    {
        return false;
    }

    mpp_packet_set_pts(packet, pkt->pts);
    mpp_packet_set_dts(packet, pkt->dts);

    // 非阻塞方式尝试送入
    int retry = 0;
    do
    {
        ret = m_mpp_api->decode_put_packet(m_mpp_ctx, packet);
        if (ret == MPP_OK)
        {
            break;
        }
        // 队列满时稍等一下
        sleep_for(milliseconds(1));
        retry++;
    } while (ret != MPP_OK && retry < 20 && !m_should_stop.load());

    mpp_packet_deinit(&packet);

    return (ret == MPP_OK);
}

/**
 * 从 MPP 解码器获取解码后的帧
 */
void VideoSource::receiveDecodedFrames()
{
    if (!m_mpp_ctx)
    {
        return;
    }

    MppFrame mpp_frame = nullptr;

    while (!m_should_stop.load())
    {
        MPP_RET ret = m_mpp_api->decode_get_frame(m_mpp_ctx, &mpp_frame);

        if (ret != MPP_OK || !mpp_frame)
        {
            // 当前没有可用帧
            break;
        }

        // 检查 info change (分辨率变化)
        if (mpp_frame_get_info_change(mpp_frame))
        {
            handleInfoChange(mpp_frame);
            mpp_frame_deinit(&mpp_frame);
            continue;
        }

        // 检查 EOS 或 discard 帧
        if (mpp_frame_get_eos(mpp_frame) || mpp_frame_get_discard(mpp_frame))
        {
            mpp_frame_deinit(&mpp_frame);
            continue;
        }

        // 检查错误帧
        if (mpp_frame_get_errinfo(mpp_frame))
        {
            cerr << "[CH" << m_channel_id << "][MPP] 解码错误帧，跳过" << endl;
            mpp_frame_deinit(&mpp_frame);
            continue;
        }

        // 获取 MppBuffer
        MppBuffer buffer = mpp_frame_get_buffer(mpp_frame);
        if (!buffer)
        {
            cerr << "[CH" << m_channel_id << "][MPP] 帧没有 buffer!" << endl;
            mpp_frame_deinit(&mpp_frame);
            continue;
        }

        // ===== 核心: 提取 dma_fd =====
        int dma_fd = mpp_buffer_get_fd(buffer);
        int width = mpp_frame_get_width(mpp_frame);
        int height = mpp_frame_get_height(mpp_frame);
        int hor_stride = mpp_frame_get_hor_stride(mpp_frame);
        int ver_stride = mpp_frame_get_ver_stride(mpp_frame);
        int fmt = mpp_frame_get_fmt(mpp_frame);
        int64_t pts = mpp_frame_get_pts(mpp_frame);
        size_t buf_size = mpp_buffer_get_size(buffer);

        // 构建 VideoFrame (使用自定义删除器)
        auto frame = shared_ptr<VideoFrame>(new VideoFrame(), MppBufferDeleter());
        frame->frame_id = m_decoded_frames.fetch_add(1);
        frame->channel_id = m_channel_id;
        frame->width = width;
        frame->height = height;
        frame->hor_stride = hor_stride;
        frame->ver_stride = ver_stride;
        frame->dma_fd = dma_fd;
        frame->pixel_format = fmt;
        frame->timestamp_ms = pts;
        frame->buf_size = buf_size;
        frame->mpp_frame = mpp_frame;
        frame->mpp_buffer = buffer;

        // 查找并填充本地采集时间
        {
            lock_guard<mutex> lock(m_pts_map_mutex);
            auto it = m_pts_map.find(pts);
            if (it != m_pts_map.end())
            {
                frame->capture_time_ms = it->second;
                // 注意: 这里不立即删除，因为可能存在 B 帧重排序或同一帧被多次引用(极少见)
                // 但为了防止 map 无限增长，通常可以删除比当前 pts 小很多的旧记录
                // 简单起见，找到就删除 (假设无 B 帧重排序问题，RTSP 直播通常为 IPP 或 IBP)
                m_pts_map.erase(it);
            }
            else
            {
                // 如果找不到(比如丢包或启动时)，就用当前时间兜底，避免后续计算出错
                frame->capture_time_ms = duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
            }

            // 清理过期的记录 (防止内存泄漏)
            if (m_pts_map.size() > 100)
            {
                auto it = m_pts_map.begin();
                m_pts_map.erase(it);
            }
        }

        // Stage 3: Push 到渲染队列供 VideoWidget 消费
        if (m_renderQueue)
        {
            m_renderQueue->push(frame);
        }

        // Stage 4: Push 到推理队列供 NPUThreadPool 消费
        // 每 3 帧推送 1 帧，避免推理队列积压 (NPU 吞吐 < 解码帧率)
        if (m_inferQueue && (frame->frame_id % 3 == 0))
        {
            m_inferQueue->push(frame);
        }

        // 每隔 300 帧打印一次解码信息 (减少日志量)
        if ((frame->frame_id + 1) % 300 == 0)
        {
            cout << "[CH" << m_channel_id << "][MPP] 解码帧 #" << frame->frame_id 
                 << ": " << width << "x" << height 
                 << ", stride: " << hor_stride << "x" << ver_stride
                 << ", fmt: " << fmt
                 << ", dma_fd: " << dma_fd 
                 << ", size: " << buf_size << " bytes" << endl;
        }

        // 每隔 300 帧输出一次统计摘要
        if ((frame->frame_id + 1) % 300 == 0)
        {
            cout << "[CH" << m_channel_id << "][STAT] 累计包数: " << m_total_packets.load()
                 << ", 解码帧数: " << m_decoded_frames.load()
                 << ", 流量: " << (m_total_bytes.load() / 1024) << " KB" << endl;
        }

        // frame 离开作用域后引用计数减 1
        // 如果已 push 到队列，则队列持有引用，不会立即释放
    }
}

/**
 * 处理 MPP info change 事件
 * @param frame MPP 报告分辨率变化的帧
 */
void VideoSource::handleInfoChange(MppFrame frame)
{
    RK_U32 width = mpp_frame_get_width(frame);
    RK_U32 height = mpp_frame_get_height(frame);
    RK_U32 hor_stride = mpp_frame_get_hor_stride(frame);
    RK_U32 ver_stride = mpp_frame_get_ver_stride(frame);

    cout << "[CH" << m_channel_id << "][MPP] Info Change: " 
         << width << "x" << height 
         << " (stride: " << hor_stride << "x" << ver_stride << ")" << endl;

    // 通知 MPP 已收到 info change
    m_mpp_api->control(m_mpp_ctx, MPP_DEC_SET_INFO_CHANGE_READY, nullptr);
    m_mpp_info_change_ready = true;
}

// ============================================================
// 核心读取与解码循环
// ============================================================

/**
 * 后台读取线程的主循环
 * Stage 2: RTSP demux + MPP decode
 */
void VideoSource::readLoop()
{
    // 1. 尝试首次连接 RTSP
    if (!openStream())
    {
        cerr << "[CH" << m_channel_id << "][RTSP] 初始连接失败，进入重连循环..." << endl;
        reconnect();
        if (m_should_stop.load())
        {
            m_running.store(false);
            return;
        }
    }

    // 2. 初始化 MPP 解码器
    if (!initMppDecoder())
    {
        cerr << "[CH" << m_channel_id << "][MPP] 初始化失败，退出" << endl;
        m_running.store(false);
        return;
    }

    // 3. 发送 SPS/PPS extradata
    if (!sendExtradataToMpp())
    {
        cerr << "[CH" << m_channel_id << "][MPP] 发送 extradata 失败，退出" << endl;
        m_running.store(false);
        return;
    }

    // 4. 分配 AVPacket 内存
    AVPacket* pkt = av_packet_alloc();
    if (!pkt)
    {
        cerr << "[CH" << m_channel_id << "][RTSP] 无法分配 AVPacket" << endl;
        m_running.store(false);
        return;
    }

    cout << "[CH" << m_channel_id << "] 进入 RTSP 读取 + MPP 解码循环..." << endl;

    // 5. 主循环: 读取 → 解码 → 输出
    while (!m_should_stop.load())
    {
        // 5.1 读取 FFmpeg packet
        int ret = av_read_frame(m_format_ctx, pkt);

        // 记录本地接收时间 (毫秒)
        auto now = steady_clock::now();
        int64_t capture_time = duration_cast<milliseconds>(now.time_since_epoch()).count();

        if (ret < 0)
        {
            if (ret == AVERROR_EOF)
            {
                cout << "[CH" << m_channel_id << "][RTSP] 视频流结束 (EOF)" << endl;
            }
            else if (ret == AVERROR(EAGAIN))
            {
                sleep_for(milliseconds(1));
                // 即使没有新包，也尝试取出已解码的帧
                receiveDecodedFrames();
                continue;
            }
            else
            {
                char errbuf[256];
                av_strerror(ret, errbuf, sizeof(errbuf));
                cerr << "[CH" << m_channel_id << "][RTSP] 读取错误: " << errbuf << endl;
            }

            // 发生错误或流结束，尝试重连
            av_packet_unref(pkt);
            destroyMppDecoder();
            reconnect();
            if (m_should_stop.load())
            {
                break;
            }
            // 重连后需要重新初始化 MPP
            if (!initMppDecoder() || !sendExtradataToMpp())
            {
                cerr << "[CH" << m_channel_id << "][MPP] 重连后初始化失败" << endl;
                break;
            }
            continue;
        }

        // 5.2 过滤非视频流
        if (pkt->stream_index != m_video_stream_idx)
        {
            av_packet_unref(pkt);
            continue;
        }

        // 5.3 统计
        bool is_key = (pkt->flags & AV_PKT_FLAG_KEY) != 0;
        m_total_packets.fetch_add(1);
        m_total_bytes.fetch_add(pkt->size);
        if (is_key)
        {
            m_key_frames.fetch_add(1);
        }
        m_frame_count++;

        // 5.4 送入 MPP 解码
        {
            // 记录 PTS -> 本地时间的映射
            lock_guard<mutex> lock(m_pts_map_mutex);
            m_pts_map[pkt->pts] = capture_time;
        }

        if (!sendPacketToMpp(pkt))
        {
            // 送入失败时打印警告，但继续运行
            if (m_frame_count % 100 == 0)
            {
                cerr << "[CH" << m_channel_id << "][MPP] 送入数据失败，可能队列满" << endl;
            }
        }

        // 5.5 尝试获取解码后的帧
        receiveDecodedFrames();

        // 释放 packet
        av_packet_unref(pkt);
    }

    // 6. 清理 (仅释放 AVPacket，MPP/FFmpeg 资源由 stop() -> releaseResources() 在队列清空后释放)
    av_packet_free(&pkt);
    m_running.store(false);

    cout << "[CH" << m_channel_id << "] 读取与解码循环已退出" << endl;
}

// ============================================================
// 重连机制 (指数退避策略)
// ============================================================

/**
 * 自动重连逻辑
 */
void VideoSource::reconnect()
{
    if (m_reconnecting.load())
    {
        return;
    }
    m_reconnecting.store(true);

    closeStream();

    while (!m_should_stop.load())
    {
        // 计算等待时间 (指数增长): 1s, 2s, 4s, 8s, ... 最大 30s
        int delay = min(MAX_RECONNECT_DELAY, (1 << m_reconnect_count));
        cout << "[CH" << m_channel_id << "][RTSP] 将在 " << delay << " 秒后尝试重连... (第 " << (m_reconnect_count + 1) << " 次)" << endl;

        // 分段休眠，以便能够快速响应停止命令
        for (int i = 0; i < delay * 10 && !m_should_stop.load(); ++i)
        {
            sleep_for(milliseconds(100));
        }

        if (m_should_stop.load())
        {
            break;
        }

        if (openStream())
        {
            m_reconnect_count = 0;
            m_reconnecting.store(false);
            cout << "[CH" << m_channel_id << "][RTSP] 重连成功！" << endl;
            return;
        }

        m_reconnect_count++;
    }

    m_reconnecting.store(false);
}

// ============================================================
// FFmpeg 中断回调
// ============================================================

/**
 * FFmpeg 内部阻塞操作的回调，用于超时退出
 */
int VideoSource::interruptCallback(void* opaque)
{
    auto* self = static_cast<VideoSource*>(opaque);
    // 返回 1 表示立即中断当前的 FFmpeg 阻塞调用
    return self->m_should_stop.load() ? 1 : 0;
}

