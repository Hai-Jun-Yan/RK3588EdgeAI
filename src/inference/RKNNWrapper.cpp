/**
 * RKNNWrapper.cpp - RKNPU2 推理引擎封装实现
 * 
 * Stage 4: NPU 推理链路
 * 
 * 每个 NPU Worker 线程拥有独立的 RKNNWrapper 实例和 rknn_context
 */

#include "inference/RKNNWrapper.h"

#include <fstream>
#include <cstring>
#include <iostream>

using namespace std;

// ============================================================
// 构造 / 析构
// ============================================================

RKNNWrapper::RKNNWrapper()
{
}

RKNNWrapper::~RKNNWrapper()
{
    if (m_outputsValid)
    {
        releaseOutputs();
    }

    if (m_ctx != 0)
    {
        rknn_destroy(m_ctx);
        m_ctx = 0;
    }

    cout << "[RKNN] Wrapper 已销毁" << endl;
}

// ============================================================
// 模型加载
// ============================================================

bool RKNNWrapper::loadModel(const string& modelPath, rknn_core_mask coreMask)
{
    // 1. 读取模型文件
    ifstream file(modelPath, ios::binary | ios::ate);
    if (!file.is_open())
    {
        cerr << "[RKNN] 无法打开模型文件: " << modelPath << endl;
        return false;
    }

    size_t modelSize = file.tellg();
    file.seekg(0, ios::beg);

    vector<uint8_t> modelData(modelSize);
    if (!file.read(reinterpret_cast<char*>(modelData.data()), modelSize))
    {
        cerr << "[RKNN] 读取模型文件失败" << endl;
        return false;
    }
    file.close();

    cout << "[RKNN] 模型文件大小: " << modelSize << " 字节" << endl;

    // 2. 初始化 RKNN 上下文
    int ret = rknn_init(&m_ctx, modelData.data(), modelSize, 0, nullptr);
    if (ret < 0)
    {
        cerr << "[RKNN] rknn_init 失败, 错误码: " << ret << endl;
        return false;
    }

    // 3. 设置 NPU 核心绑定
    if (coreMask != RKNN_NPU_CORE_AUTO)
    {
        ret = rknn_set_core_mask(m_ctx, coreMask);
        if (ret < 0)
        {
            cerr << "[RKNN] 设置核心绑定失败, 错误码: " << ret << endl;
            // 非致命错误，继续运行
        }
        else
        {
            cout << "[RKNN] 核心绑定成功: mask=" << static_cast<int>(coreMask) << endl;
        }
    }

    // 4. 查询输入/输出数量
    ret = rknn_query(m_ctx, RKNN_QUERY_IN_OUT_NUM, &m_ioNum, sizeof(m_ioNum));
    if (ret < 0)
    {
        cerr << "[RKNN] 查询 IO 数量失败, 错误码: " << ret << endl;
        rknn_destroy(m_ctx);
        m_ctx = 0;
        return false;
    }

    cout << "[RKNN] 模型输入数: " << m_ioNum.n_input
         << ", 输出数: " << m_ioNum.n_output << endl;

    // 5. 查询输入属性
    memset(&m_inputAttr, 0, sizeof(m_inputAttr));
    m_inputAttr.index = 0;
    ret = rknn_query(m_ctx, RKNN_QUERY_INPUT_ATTR, &m_inputAttr, sizeof(m_inputAttr));
    if (ret < 0)
    {
        cerr << "[RKNN] 查询输入属性失败, 错误码: " << ret << endl;
        rknn_destroy(m_ctx);
        m_ctx = 0;
        return false;
    }

    // 解析输入尺寸 (NHWC 格式)
    if (m_inputAttr.fmt == RKNN_TENSOR_NHWC)
    {
        m_inputHeight = m_inputAttr.dims[1];
        m_inputWidth = m_inputAttr.dims[2];
        m_inputChannels = m_inputAttr.dims[3];
    }
    else // NCHW
    {
        m_inputChannels = m_inputAttr.dims[1];
        m_inputHeight = m_inputAttr.dims[2];
        m_inputWidth = m_inputAttr.dims[3];
    }

    cout << "[RKNN] 输入尺寸: " << m_inputWidth << "x" << m_inputHeight
         << "x" << m_inputChannels
         << ", type=" << m_inputAttr.type
         << ", fmt=" << m_inputAttr.fmt << endl;

    // 6. 查询输出属性
    m_outputAttrs.resize(m_ioNum.n_output);
    for (uint32_t i = 0; i < m_ioNum.n_output; i++)
    {
        memset(&m_outputAttrs[i], 0, sizeof(rknn_tensor_attr));
        m_outputAttrs[i].index = i;
        ret = rknn_query(m_ctx, RKNN_QUERY_OUTPUT_ATTR, &m_outputAttrs[i], sizeof(rknn_tensor_attr));
        if (ret < 0)
        {
            cerr << "[RKNN] 查询输出属性失败 (index=" << i << "), 错误码: " << ret << endl;
            rknn_destroy(m_ctx);
            m_ctx = 0;
            return false;
        }

        cout << "[RKNN] 输出[" << i << "]: n_dims=" << m_outputAttrs[i].n_dims
             << ", dims=[" << m_outputAttrs[i].dims[0]
             << "," << m_outputAttrs[i].dims[1]
             << "," << m_outputAttrs[i].dims[2]
             << "," << m_outputAttrs[i].dims[3] << "]"
             << ", type=" << m_outputAttrs[i].type
             << ", zp=" << m_outputAttrs[i].zp
             << ", scale=" << m_outputAttrs[i].scale << endl;
    }

    // 7. 预分配输出缓冲区描述符
    m_outputs.resize(m_ioNum.n_output);

    m_initialized = true;
    cout << "[RKNN] 模型加载完成!" << endl;
    return true;
}

// ============================================================
// 推理执行
// ============================================================

bool RKNNWrapper::runInference(const void* inputData, uint32_t inputSize)
{
    if (!m_initialized)
    {
        cerr << "[RKNN] 未初始化，无法推理" << endl;
        return false;
    }

    // 释放上次的输出 (如果有)
    if (m_outputsValid)
    {
        releaseOutputs();
    }

    // 1. 设置输入
    rknn_input inputs[1];
    memset(inputs, 0, sizeof(inputs));
    inputs[0].index = 0;
    inputs[0].type = RKNN_TENSOR_UINT8;
    inputs[0].size = inputSize;
    inputs[0].fmt = RKNN_TENSOR_NHWC;
    inputs[0].buf = const_cast<void*>(inputData);
    inputs[0].pass_through = 0;  // 让 RKNN 自动做量化转换

    int ret = rknn_inputs_set(m_ctx, 1, inputs);
    if (ret < 0)
    {
        cerr << "[RKNN] rknn_inputs_set 失败, 错误码: " << ret << endl;
        return false;
    }

    // 2. 执行推理
    ret = rknn_run(m_ctx, nullptr);
    if (ret < 0)
    {
        cerr << "[RKNN] rknn_run 失败, 错误码: " << ret << endl;
        return false;
    }

    // 3. 获取输出 (INT8 量化数据，不转 float)
    memset(m_outputs.data(), 0, sizeof(rknn_output) * m_ioNum.n_output);
    for (uint32_t i = 0; i < m_ioNum.n_output; i++)
    {
        m_outputs[i].index = i;
        m_outputs[i].want_float = 0;  // 保持 INT8，后处理中手动反量化
    }

    ret = rknn_outputs_get(m_ctx, m_ioNum.n_output, m_outputs.data(), nullptr);
    if (ret < 0)
    {
        cerr << "[RKNN] rknn_outputs_get 失败, 错误码: " << ret << endl;
        return false;
    }

    m_outputsValid = true;
    return true;
}

rknn_output* RKNNWrapper::getOutputs()
{
    if (!m_outputsValid)
    {
        return nullptr;
    }
    return m_outputs.data();
}

void RKNNWrapper::releaseOutputs()
{
    if (m_outputsValid && m_ctx != 0)
    {
        rknn_outputs_release(m_ctx, m_ioNum.n_output, m_outputs.data());
        m_outputsValid = false;
    }
}
