#pragma once
/**
 * NPUThreadPool.h - NPU 推理线程池
 * 
 * Stage 4: NPU 推理链路
 * 
 * 架构:
 *   - 3 个 Worker 线程 (对应 RK3588 的 3 个 NPU 核心)
 *   - 竞争式消费: 所有 Worker 监听同一个 InferQueue
 *   - 每个 Worker 拥有独立的 rknn_context (严禁共享)
 *   - RGA 硬件预处理: dma_fd → resize → RGB 640x640
 *   - 推理结果写回 VideoFrame::detect_results
 * 
 * 数据流:
 *   InferQueue → Worker(RGA预处理 + NPU推理 + 后处理) → frame->detect_results
 */

#include <string>
#include <vector>
#include <thread>
#include <atomic>
#include <memory>
#include <functional>

#include "core/VideoTypes.h"
#include "core/ThreadSafeQueue.h"
#include "inference/RKNNWrapper.h"
#include "inference/PostProcess.h"

using namespace std;

/**
 * NPUThreadPool - NPU 推理线程池
 */
class NPUThreadPool
{
public:
    /**
     * 构造函数
     * @param numWorkers Worker 数量 (建议 3，对应 3 个 NPU 核心)
     */
    explicit NPUThreadPool(int numWorkers = 3);

    /**
     * 析构函数
     */
    ~NPUThreadPool();

    // 禁止拷贝
    NPUThreadPool(const NPUThreadPool&) = delete;
    NPUThreadPool& operator=(const NPUThreadPool&) = delete;

    /**
     * 初始化线程池: 加载模型，创建 Worker 线程
     * @param modelPath RKNN 模型文件路径
     * @param inferQueue 推理任务队列 (与 VideoSource 共享)
     * @return 成功返回 true
     */
    bool init(const string& modelPath,
              ThreadSafeQueue<shared_ptr<VideoFrame>>* inferQueue);

    /**
     * 启动所有 Worker 线程
     * @return 成功返回 true
     */
    bool start();

    /**
     * 停止所有 Worker 线程 (阻塞等待线程退出)
     */
    void stop();

    /**
     * 设置推理完成回调 (可选，用于通知 UI 更新)
     * 回调在 Worker 线程中调用，注意线程安全
     */
    using InferenceCallback = function<void(shared_ptr<VideoFrame>)>;
    void setInferenceCallback(InferenceCallback callback);

    /**
     * 查询是否正在运行
     */
    bool isRunning() const { return m_running.load(); }

    /**
     * 获取累计推理帧数
     */
    uint64_t totalInferred() const { return m_totalInferred.load(); }

private:
    /**
     * Worker 线程主循环
     * @param workerId Worker 编号 (0, 1, 2)
     * @param coreMask 绑定的 NPU 核心
     */
    void workerLoop(int workerId, int coreMask);

    /**
     * 使用 RGA 硬件将 dma_fd 缩放到模型输入尺寸
     * @param frame      输入帧 (包含 dma_fd)
     * @param outputBuf  输出缓冲区 (RGB, 640x640)
     * @param modelW     模型输入宽度
     * @param modelH     模型输入高度
     * @return 成功返回 true
     */
    bool rgaPreprocess(const shared_ptr<VideoFrame>& frame,
                       void* outputBuf, int modelW, int modelH);

private:
    int m_numWorkers;
    string m_modelPath;
    
    // 推理任务队列 (外部拥有，此处仅引用)
    ThreadSafeQueue<shared_ptr<VideoFrame>>* m_inferQueue = nullptr;

    // Worker 线程
    vector<thread> m_workers;
    atomic<bool> m_running{false};
    atomic<bool> m_shouldStop{false};

    // 后处理器 (线程安全: 各 Worker 使用独立副本或 const 方法)
    PostProcessor m_postProcessor;

    // 推理完成回调
    InferenceCallback m_callback;
    mutex m_callbackMutex;

    // 统计
    atomic<uint64_t> m_totalInferred{0};
};
