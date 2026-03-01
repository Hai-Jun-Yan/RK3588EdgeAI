/**
 * NPUThreadPool.cpp - NPU 推理线程池实现
 * 
 * Stage 4: NPU 推理链路
 * 
 * 架构:
 *   - 3 个 Worker 线程竞争消费 InferQueue
 *   - 每个 Worker: RGA 硬件预处理 → RKNN 推理 → 后处理 → 结果回填
 *   - 结果写入 frame->detect_results，设置 is_inferred = true
 * 
 * RGA 预处理:
 *   由于 RGA im2d API 的 wrapbuffer_fd 需要已知的 width/height，
 *   而且 dma_fd 指向 NV12 格式，RGA 可以同时完成:
 *     1. NV12 → RGB 颜色空间转换
 *     2. 1920x1080 → 640x640 缩放
 *   整个过程在 RGA 硬件上执行，CPU 不参与像素搬运
 */

#include "core/NPUThreadPool.h"
#include <iomanip>

#include <cstring>
#include <chrono>
#include <iostream>

// RGA headers
#include <rga/im2d.h>
#include <rga/rga.h>

using namespace std;
using namespace std::chrono;

// NPU 核心映射表 (Worker ID → rknn_core_mask)
static const rknn_core_mask NPU_CORE_MAP[] = {
    RKNN_NPU_CORE_0,
    RKNN_NPU_CORE_1,
    RKNN_NPU_CORE_2
};

// ============================================================
// 构造 / 析构
// ============================================================

NPUThreadPool::NPUThreadPool(int numWorkers)
    : m_numWorkers(numWorkers)
    , m_postProcessor(0.25f, 0.45f, 80)  // COCO 80 类
{
}

NPUThreadPool::~NPUThreadPool()
{
    stop();
}

// ============================================================
// 初始化
// ============================================================

bool NPUThreadPool::init(const string& modelPath,
                          ThreadSafeQueue<shared_ptr<VideoFrame>>* inferQueue)
{
    if (!inferQueue)
    {
        cerr << "[NPUPool] inferQueue 不能为空" << endl;
        return false;
    }

    m_modelPath = modelPath;
    m_inferQueue = inferQueue;

    // 验证模型文件是否可以加载 (用临时 wrapper 测试)
    RKNNWrapper testWrapper;
    if (!testWrapper.loadModel(modelPath, RKNN_NPU_CORE_AUTO))
    {
        cerr << "[NPUPool] 模型加载测试失败: " << modelPath << endl;
        return false;
    }

    cout << "[NPUPool] 模型验证通过: " << modelPath << endl;
    cout << "[NPUPool] 输入尺寸: " << testWrapper.inputWidth() << "x"
         << testWrapper.inputHeight() << "x" << testWrapper.inputChannels() << endl;
    cout << "[NPUPool] 输出数量: " << testWrapper.outputCount() << endl;

    return true;
}

// ============================================================
// 启动 / 停止
// ============================================================

bool NPUThreadPool::start()
{
    if (m_running.load())
    {
        cerr << "[NPUPool] 已在运行中" << endl;
        return false;
    }

    m_shouldStop.store(false);
    m_running.store(true);

    // 创建 Worker 线程
    m_workers.clear();
    for (int i = 0; i < m_numWorkers; i++)
    {
        int coreIdx = i % 3;  // 循环分配到 3 个核心
        rknn_core_mask coreMask = NPU_CORE_MAP[coreIdx];

        m_workers.emplace_back(&NPUThreadPool::workerLoop, this, i, static_cast<int>(coreMask));
    }

    cout << "[NPUPool] 启动 " << m_numWorkers << " 个 Worker 线程" << endl;
    return true;
}

void NPUThreadPool::stop()
{
    if (!m_running.load())
    {
        return;
    }

    m_shouldStop.store(true);
    m_running.store(false);

    // 唤醒可能阻塞在 wait_and_pop 的 Worker
    if (m_inferQueue)
    {
        m_inferQueue->stop();
    }

    // 等待所有 Worker 退出
    for (auto& worker : m_workers)
    {
        if (worker.joinable())
        {
            worker.join();
        }
    }
    m_workers.clear();

    cout << "[NPUPool] 所有 Worker 已停止, 累计推理: " << m_totalInferred.load() << " 帧" << endl;
}

void NPUThreadPool::setInferenceCallback(InferenceCallback callback)
{
    lock_guard<mutex> lock(m_callbackMutex);
    m_callback = callback;
}

// ============================================================
// Worker 线程主循环
// ============================================================

void NPUThreadPool::workerLoop(int workerId, int coreMask)
{
    cout << "[NPUPool][W" << workerId << "] Worker 启动, NPU Core: " << coreMask << endl;

    // 1. 每个 Worker 加载独立的 RKNN 模型实例
    RKNNWrapper rknn;
    if (!rknn.loadModel(m_modelPath, static_cast<rknn_core_mask>(coreMask)))
    {
        cerr << "[NPUPool][W" << workerId << "] 模型加载失败, Worker 退出" << endl;
        return;
    }

    int modelW = rknn.inputWidth();
    int modelH = rknn.inputHeight();
    int modelC = rknn.inputChannels();
    uint32_t inputSize = modelW * modelH * modelC;

    // 2. 分配 RGA 输出缓冲区 (RGB, 640x640x3)
    //    使用 malloc 分配连续内存供 RGA 输出
    vector<uint8_t> rgaOutputBuf(inputSize);

    cout << "[NPUPool][W" << workerId << "] 就绪, 输入尺寸: "
         << modelW << "x" << modelH << "x" << modelC << endl;

    // 3. 统计变量
    uint64_t localCount = 0;

    // 4. 主循环: 从 InferQueue 获取帧 → 预处理 → 推理 → 后处理
    double inferTimeAccMs = 0.0;  // 累计纯推理耗时 (ms), 不含队列等待
    double e2eLatencyAccMs = 0.0; // 累计端到端处理延时 (ms)

    while (!m_shouldStop.load())
    {
        // 4.1 从队列取帧 (阻塞等待)
        shared_ptr<VideoFrame> frame = m_inferQueue->wait_and_pop();

        if (!frame || m_shouldStop.load())
        {
            break;
        }

        // ---- 开始计时: 仅计算 预处理+推理+后处理 ----
        auto inferStart = steady_clock::now();

        // 4.2 RGA 硬件预处理: dma_fd (NV12) → RGB 640x640
        if (!rgaPreprocess(frame, rgaOutputBuf.data(), modelW, modelH))
        {
            cerr << "[NPUPool][W" << workerId << "] RGA 预处理失败, 跳过帧 #"
                 << frame->frame_id << endl;
            continue;
        }

        // 4.3 NPU 推理
        if (!rknn.runInference(rgaOutputBuf.data(), inputSize))
        {
            cerr << "[NPUPool][W" << workerId << "] 推理失败, 跳过帧 #"
                 << frame->frame_id << endl;
            continue;
        }

        // 4.4 后处理 (NMS)
        rknn_output* outputs = rknn.getOutputs();
        if (outputs)
        {
            vector<ObjectBox> detections = m_postProcessor.process(
                outputs,
                rknn.outputAttrs(),
                rknn.outputCount(),
                modelW, modelH,
                frame->width, frame->height);

            rknn.releaseOutputs();

            // 4.5 结果回填到帧对象
            {
                lock_guard<mutex> lock(frame->result_mutex);
                frame->detect_results = move(detections);
            }
            frame->is_inferred.store(true);

            // 4.6 触发回调 (通知 UI)
            {
                lock_guard<mutex> lock(m_callbackMutex);
                if (m_callback)
                {
                    m_callback(frame);
                }
            }
        }

        // ---- 结束计时 ----
        auto inferEnd = steady_clock::now();
        int64_t now_ms = duration_cast<milliseconds>(inferEnd.time_since_epoch()).count();
        double currentInferMs = duration_cast<microseconds>(inferEnd - inferStart).count() / 1000.0;
        inferTimeAccMs += currentInferMs;
        
        // 计算端到端延时 (当前时间 - 采集时间)
        if (frame->capture_time_ms > 0)
        {
            e2eLatencyAccMs += (now_ms - frame->capture_time_ms);
        }

        // 4.7 统计
        localCount++;
        m_totalInferred.fetch_add(1);

        // 每 10 帧打印一次统计 (首帧也打印)
        if (localCount == 1 || localCount % 10 == 0)
        {
            double interval = (localCount == 1) ? 1.0 : 10.0;
            // 纯推理 FPS = 帧数 / 纯推理累计耗时 (不含队列等待)
            double fps = (inferTimeAccMs > 0) ? (interval / (inferTimeAccMs / 1000.0)) : 0;
            double avgMs = (interval > 0) ? (inferTimeAccMs / interval) : 0;
            double avgE2E = (interval > 0) ? (e2eLatencyAccMs / interval) : 0;

            // 获取检测结果数量
            int detCount = 0;
            {
                lock_guard<mutex> lock(frame->result_mutex);
                detCount = frame->detect_results.size();
            }

            cout << "[NPUPool][W" << workerId << "] 帧 #" << frame->frame_id
                 << " CH" << frame->channel_id
                 << " | 检测: " << detCount << " 个目标"
                 << " | 推理FPS: " << fps
                 << " | 单帧推理: " << fixed << setprecision(1) << avgMs << "ms"
                 << " | 端到端延时: " << avgE2E << "ms"
                 << " | 累计: " << localCount << endl;

            inferTimeAccMs = 0.0;  // 重置累计耗时
            e2eLatencyAccMs = 0.0; // 重置累计延时

            // 打印检测详情 (仅前 5 个)
            {
                lock_guard<mutex> lock(frame->result_mutex);
                int printCount = min(5, static_cast<int>(frame->detect_results.size()));
                for (int i = 0; i < printCount; i++)
                {
                    const auto& det = frame->detect_results[i];
                    cout << "  [NPU] Detected: " << det.label
                         << " (" << det.confidence << ")"
                         << " at [" << det.x << ", " << det.y
                         << ", " << det.w << ", " << det.h << "]" << endl;
                }
            }

        }
    }

    cout << "[NPUPool][W" << workerId << "] Worker 退出, 累计推理: " << localCount << " 帧" << endl;
}

// ============================================================
// RGA 硬件预处理
// ============================================================

bool NPUThreadPool::rgaPreprocess(const shared_ptr<VideoFrame>& frame,
                                   void* outputBuf, int modelW, int modelH)
{
    if (!frame || frame->dma_fd < 0)
    {
        return false;
    }

    // 源: 使用 wrapbuffer_fd_t 直接包装 dma_fd (不导入 handle)
    // 注意: RGA 要求 src/dst 的寻址模式一致 —— 都用 handle 或都不用 handle
    //   dst 用 virtualaddr (handle=0)，所以 src 也必须用 fd 模式 (handle=0)
    //   不能用 importbuffer_fd + wrapbuffer_handle_t，否则 src 有 handle、dst 没有会报错
    rga_buffer_t src = wrapbuffer_fd_t(frame->dma_fd,
                                        frame->width, frame->height,
                                        frame->hor_stride, frame->ver_stride,
                                        RK_FORMAT_YCbCr_420_SP);

    // 目标: RGB 缓冲区 (虚拟地址, handle=0)
    rga_buffer_t dst = wrapbuffer_virtualaddr_t(outputBuf,
                                                 modelW, modelH,
                                                 modelW, modelH,
                                                 RK_FORMAT_RGB_888);

    // 执行 RGA 硬件缩放 + 颜色空间转换 (NV12 → RGB)
    IM_STATUS status = imresize(src, dst);

    if (status != IM_STATUS_SUCCESS)
    {
        cerr << "[RGA] imresize 失败, status=" << status
             << ", " << imStrError(status) << endl;
        return false;
    }

    return true;
}
