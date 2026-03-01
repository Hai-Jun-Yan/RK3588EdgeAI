#pragma once
/**
 * RTStreamer.h - 核心管理类 (主控)
 * 
 * Stage 6: 多路并发与配置化 (Production Scale)
 * 
 * 职责:
 *   1. 解析 channels.json 配置文件，管理全局 Channel Config
 *   2. 动态创建 N 个 VideoSource (采集+解码) 实例
 *   3. 管理每路独立的渲染队列 + 共享推理队列
 *   4. 管理 NPUThreadPool 生命周期
 *   5. 提供统一的 start/stop 接口，控制所有流水线
 * 
 * 架构:
 *   RTStreamer 将 Pipeline 管理从 UI (MainWindow) 中解耦出来
 *   MainWindow 只负责 VideoWidget 创建和网格布局
 *   RTStreamer 负责 VideoSource + Queue + NPU 生命周期
 * 
 * 数据流:
 *   [Camera 0] --> [VideoSource 0] --+---> [RenderQueue 0] --> [VideoWidget 0]
 *   [Camera 1] --> [VideoSource 1] --+---> [RenderQueue 1] --> [VideoWidget 1]
 *   ...                              |
 *   [Camera N] --> [VideoSource N] --+---> [RenderQueue N] --> [VideoWidget N]
 *                                    |
 *                                    +--> [Shared InferQueue] --> [NPUThreadPool]
 *                                                                      |
 *                                                         frame->detect_results
 */

#include <string>
#include <vector>
#include <memory>
#include <functional>

#include "core/VideoSource.h"
#include "core/VideoTypes.h"
#include "core/ThreadSafeQueue.h"
#include "core/NPUThreadPool.h"

using namespace std;

/**
 * RTStreamer - 核心管理类
 * 
 * 管理 N 路并行视频采集、解码、推理的完整流水线。
 * 与 UI 层 (MainWindow) 解耦，通过渲染队列传递数据。
 */
class RTStreamer
{
public:
    /**
     * 构造函数
     */
    RTStreamer();

    /**
     * 析构函数 - 自动停止所有流水线
     */
    ~RTStreamer();

    // 禁止拷贝
    RTStreamer(const RTStreamer&) = delete;
    RTStreamer& operator=(const RTStreamer&) = delete;

    // ============================================================
    // 配置加载
    // ============================================================

    /**
     * 从 channels.json 加载通道配置
     * @param configPath 配置文件路径
     * @return 成功解析的通道数量
     */
    int loadConfig(const string& configPath);

    /**
     * 添加单个通道配置 (手动模式)
     * @param config 通道配置
     */
    void addChannelConfig(const ChannelConfig& config);

    /**
     * 获取已加载的通道配置列表
     */
    const vector<ChannelConfig>& channelConfigs() const { return m_configs; }

    /**
     * 获取通道数量
     */
    int channelCount() const { return static_cast<int>(m_configs.size()); }

    // ============================================================
    // 流水线管理
    // ============================================================

    /**
     * 初始化所有流水线 (创建 VideoSource、队列、NPU)
     * 必须在 loadConfig 之后调用
     * @param modelPath RKNN 模型文件路径 (空字符串则不启用推理)
     * @return 成功初始化的通道数
     */
    int init(const string& modelPath = "");

    /**
     * 启动所有流水线 (开始采集、解码、推理)
     * @return 成功启动的通道数
     */
    int start();

    /**
     * 停止所有流水线
     */
    void stop();

    /**
     * 检查是否正在运行
     */
    bool isRunning() const { return m_running; }

    // ============================================================
    // UI 层访问接口
    // ============================================================

    /**
     * 获取指定通道的渲染队列 (供 VideoWidget 绑定)
     * @param index 通道索引 (0-based)
     * @return 渲染队列指针，无效索引返回 nullptr
     */
    ThreadSafeQueue<shared_ptr<VideoFrame>>* getRenderQueue(int index) const;

    /**
     * 获取指定通道的 VideoSource (用于查询统计信息)
     * @param index 通道索引 (0-based)
     * @return VideoSource 指针，无效索引返回 nullptr
     */
    VideoSource* getVideoSource(int index) const;

    // ============================================================
    // 统计信息
    // ============================================================

    /**
     * 获取所有通道的总解码帧数
     */
    uint64_t totalDecodedFrames() const;

    /**
     * 获取总推理帧数
     */
    uint64_t totalInferredFrames() const;

    /**
     * 返回系统状态的摘要字符串 (用于状态栏显示)
     */
    string statusSummary() const;

private:
    /**
     * 解析 channels.json 文件
     * @param filepath 文件路径
     * @return 解析到的通道配置列表
     */
    vector<ChannelConfig> parseChannelsJson(const string& filepath);

    /**
     * 初始化 NPU 推理链路
     * @param modelPath 模型路径
     * @return 成功返回 true
     */
    bool initNPU(const string& modelPath);

private:
    // --- 通道配置 ---
    vector<ChannelConfig> m_configs;

    // --- 每路流水线实例 ---
    struct ChannelPipeline
    {
        unique_ptr<VideoSource> source;                                         // 采集+解码
        unique_ptr<ThreadSafeQueue<shared_ptr<VideoFrame>>> renderQueue;        // 渲染队列
    };
    vector<ChannelPipeline> m_pipelines;

    // --- 共享推理链路 ---
    unique_ptr<ThreadSafeQueue<shared_ptr<VideoFrame>>> m_inferQueue;           // 推理队列 (所有通道共享)
    unique_ptr<NPUThreadPool> m_npuPool;                                        // NPU 线程池

    // --- 状态 ---
    bool m_initialized = false;
    bool m_running = false;
    string m_modelPath;
};

