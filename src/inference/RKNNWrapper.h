#pragma once
/**
 * RKNNWrapper.h - RKNN API 封装
 * 
 * Stage 4: NPU 推理链路
 * 
 * 功能:
 *   1. 加载 .rknn 模型文件，初始化 NPU 上下文
 *   2. 查询输入/输出 Tensor 属性 (尺寸、量化参数等)
 *   3. 运行推理并获取原始输出
 *   4. 支持指定 NPU 核心绑定 (Core0/1/2)
 * 
 * 注意:
 *   - 每个 Worker 线程必须拥有独立的 RKNNWrapper 实例
 *   - 严禁多线程共享同一个 rknn_context
 */

#include <string>
#include <vector>
#include <cstdint>

#include "rknn_api.h"

using namespace std;

/**
 * RKNNWrapper - RKNPU2 推理引擎封装
 */
class RKNNWrapper
{
public:
    RKNNWrapper();
    ~RKNNWrapper();

    // 禁止拷贝
    RKNNWrapper(const RKNNWrapper&) = delete;
    RKNNWrapper& operator=(const RKNNWrapper&) = delete;

    /**
     * 加载 RKNN 模型
     * @param modelPath 模型文件路径
     * @param coreMask  NPU 核心绑定 (RKNN_NPU_CORE_0/1/2 或 RKNN_NPU_CORE_AUTO)
     * @return 成功返回 true
     */
    bool loadModel(const string& modelPath, rknn_core_mask coreMask = RKNN_NPU_CORE_AUTO);

    /**
     * 运行一次推理
     * @param inputData  输入数据指针 (RGB, NHWC 格式)
     * @param inputSize  输入数据大小 (字节)
     * @return 成功返回 true
     */
    bool runInference(const void* inputData, uint32_t inputSize);

    /**
     * 获取推理输出 (调用 runInference 后有效)
     * 外部使用完毕后必须调用 releaseOutputs()
     * @return 输出数组指针，失败返回 nullptr
     */
    rknn_output* getOutputs();

    /**
     * 释放推理输出
     */
    void releaseOutputs();

    /**
     * 获取模型输入宽度
     */
    int inputWidth() const { return m_inputWidth; }

    /**
     * 获取模型输入高度
     */
    int inputHeight() const { return m_inputHeight; }

    /**
     * 获取模型输入通道数
     */
    int inputChannels() const { return m_inputChannels; }

    /**
     * 获取输出 Tensor 数量
     */
    int outputCount() const { return m_ioNum.n_output; }

    /**
     * 获取输出属性数组
     */
    const rknn_tensor_attr* outputAttrs() const { return m_outputAttrs.data(); }

    /**
     * 是否已初始化
     */
    bool isInitialized() const { return m_initialized; }

private:
    rknn_context m_ctx = 0;
    rknn_input_output_num m_ioNum = {};
    vector<rknn_tensor_attr> m_outputAttrs;
    rknn_tensor_attr m_inputAttr = {};

    int m_inputWidth = 0;
    int m_inputHeight = 0;
    int m_inputChannels = 0;

    // 输出缓冲区
    vector<rknn_output> m_outputs;
    bool m_outputsValid = false;

    bool m_initialized = false;
};
