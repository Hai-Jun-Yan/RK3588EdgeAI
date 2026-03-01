/**
 * RTStreamer.cpp - 核心管理类实现
 * 
 * Stage 6: 多路并发与配置化 (Production Scale)
 * 
 * 职责:
 *   1. 解析 channels.json 配置
 *   2. 动态创建 N 路 VideoSource + 渲染队列
 *   3. 管理共享 InferQueue + NPUThreadPool
 *   4. 统一 start/stop 控制
 * 
 * 这个类将 Pipeline 管理从 MainWindow 中分离出来，
 * 使得 MainWindow 只需要关心 UI 布局和渲染，
 * RTStreamer 负责所有后端数据流。
 */

#include "core/RTStreamer.h"

#include <fstream>
#include <sstream>
#include <iostream>
#include <algorithm>

using namespace std;

// ============================================================
// 构造 / 析构
// ============================================================

RTStreamer::RTStreamer()
{
    cout << "[RTStreamer] 核心管理类已创建" << endl;
}

RTStreamer::~RTStreamer()
{
    stop();
    cout << "[RTStreamer] 核心管理类已销毁" << endl;
}

// ============================================================
// 配置加载
// ============================================================

int RTStreamer::loadConfig(const string& configPath)
{
    cout << "[RTStreamer] 加载配置文件: " << configPath << endl;

    vector<ChannelConfig> configs = parseChannelsJson(configPath);

    if (configs.empty())
    {
        cerr << "[RTStreamer] 配置文件为空或解析失败: " << configPath << endl;
        return 0;
    }

    // 只添加启用的通道
    for (const auto& cfg : configs)
    {
        if (cfg.enabled)
        {
            m_configs.push_back(cfg);
        }
        else
        {
            cout << "[RTStreamer] 通道 " << cfg.id << " (" << cfg.name << ") 已禁用, 跳过" << endl;
        }
    }

    cout << "[RTStreamer] 已加载 " << m_configs.size() << " 个通道配置:" << endl;
    for (const auto& cfg : m_configs)
    {
        cout << "  CH" << cfg.id << ": " << cfg.name << " -> " << cfg.url << endl;
    }

    return static_cast<int>(m_configs.size());
}

void RTStreamer::addChannelConfig(const ChannelConfig& config)
{
    m_configs.push_back(config);
    cout << "[RTStreamer] 添加通道 CH" << config.id << ": " << config.name
         << " -> " << config.url << endl;
}

// ============================================================
// 流水线管理
// ============================================================

int RTStreamer::init(const string& modelPath)
{
    if (m_configs.empty())
    {
        cerr << "[RTStreamer] 无通道配置, 请先调用 loadConfig() 或 addChannelConfig()" << endl;
        return 0;
    }

    if (m_initialized)
    {
        cerr << "[RTStreamer] 已经初始化过, 请先调用 stop()" << endl;
        return 0;
    }

    m_modelPath = modelPath;
    int successCount = 0;

    cout << "[RTStreamer] 正在初始化 " << m_configs.size() << " 路流水线..." << endl;

    // 1. 创建共享推理队列
    m_inferQueue = make_unique<ThreadSafeQueue<shared_ptr<VideoFrame>>>();
    m_inferQueue->set_max_size(m_configs.size() * 2);  // 队列大小随通道数动态调整
    cout << "[RTStreamer] 共享推理队列创建完成, 最大容量: " << (m_configs.size() * 2) << endl;

    // 2. 为每个通道创建 VideoSource + 渲染队列
    m_pipelines.resize(m_configs.size());

    for (size_t i = 0; i < m_configs.size(); ++i)
    {
        const auto& cfg = m_configs[i];

        // 2.1 创建渲染队列
        m_pipelines[i].renderQueue = make_unique<ThreadSafeQueue<shared_ptr<VideoFrame>>>();
        m_pipelines[i].renderQueue->set_max_size(5);  // 保持低延迟

        // 2.2 创建 VideoSource
        m_pipelines[i].source = make_unique<VideoSource>(cfg.id, cfg.url);

        // 2.3 绑定渲染队列和推理队列
        m_pipelines[i].source->setRenderQueue(m_pipelines[i].renderQueue.get());
        m_pipelines[i].source->setInferQueue(m_inferQueue.get());

        successCount++;
        cout << "[RTStreamer] CH" << cfg.id << " 流水线初始化完成" << endl;
    }

    // 3. 初始化 NPU (如果提供了模型路径)
    if (!modelPath.empty())
    {
        if (!initNPU(modelPath))
        {
            cerr << "[RTStreamer] NPU 初始化失败, 将仅进行视频渲染" << endl;
            // NPU 失败不影响视频渲染
        }
    }
    else
    {
        cout << "[RTStreamer] 未指定模型文件, 跳过 NPU 初始化" << endl;
    }

    m_initialized = true;
    cout << "[RTStreamer] 初始化完成: " << successCount << "/" << m_configs.size() << " 路" << endl;

    return successCount;
}

int RTStreamer::start()
{
    if (!m_initialized)
    {
        cerr << "[RTStreamer] 未初始化, 请先调用 init()" << endl;
        return 0;
    }

    if (m_running)
    {
        cerr << "[RTStreamer] 已经在运行中" << endl;
        return 0;
    }

    int successCount = 0;

    cout << "[RTStreamer] 正在启动 " << m_pipelines.size() << " 路流水线..." << endl;

    // 1. 启动 NPU 线程池 (如果已初始化)
    if (m_npuPool)
    {
        if (!m_npuPool->start())
        {
            cerr << "[RTStreamer] NPU 线程池启动失败" << endl;
        }
        else
        {
            cout << "[RTStreamer] NPU 线程池已启动" << endl;
        }
    }

    // 2. 依次启动每路 VideoSource
    for (size_t i = 0; i < m_pipelines.size(); ++i)
    {
        if (m_pipelines[i].source->start())
        {
            successCount++;
            cout << "[RTStreamer] CH" << m_configs[i].id << " 已启动" << endl;
        }
        else
        {
            cerr << "[RTStreamer] CH" << m_configs[i].id << " 启动失败" << endl;
        }
    }

    m_running = true;
    cout << "[RTStreamer] 已启动 " << successCount << "/" << m_pipelines.size() << " 路流水线" << endl;

    return successCount;
}

void RTStreamer::stop()
{
    if (!m_initialized)
    {
        return;
    }

    cout << "[RTStreamer] 正在停止所有流水线..." << endl;

    m_running = false;

    // ============================================================
    // 关键: 清理顺序必须保证所有引用 MppFrame 的 shared_ptr 在
    //       MPP 解码器销毁之前被释放, 否则 DMA/CMA 内存泄漏!
    //
    // 正确顺序:
    //   1. 停止 NPU 消费线程 (不再从推理队列取帧)
    //   2. 停止 VideoSource 采集线程 (不再往队列推帧, 但不销毁 MPP)
    //   3. 清空所有队列 (释放队列中残留的 shared_ptr<VideoFrame>,
    //      MppBufferDeleter 在此时执行, MPP 仍存活, 可正确归还 buffer)
    //   4. 销毁 VideoSource 的 MPP 解码器和 FFmpeg 资源
    //   5. 释放管理对象
    // ============================================================

    // 1. 停止 NPU 线程池 (Worker 线程退出, 释放持有的帧)
    if (m_npuPool)
    {
        m_npuPool->stop();
        cout << "[RTStreamer] NPU 线程池已停止" << endl;
    }

    // 2. 停止所有 VideoSource 采集线程 (仅停线程, 不销毁 MPP)
    for (size_t i = 0; i < m_pipelines.size(); ++i)
    {
        if (m_pipelines[i].source)
        {
            m_pipelines[i].source->stopThread();
        }
    }
    cout << "[RTStreamer] 所有采集线程已停止" << endl;

    // 3. 清空所有队列 (释放帧引用, MppBufferDeleter 在此执行)
    for (auto& p : m_pipelines)
    {
        if (p.renderQueue)
        {
            p.renderQueue->stop();
            p.renderQueue->clear();
        }
    }
    if (m_inferQueue)
    {
        m_inferQueue->stop();
        m_inferQueue->clear();
    }
    cout << "[RTStreamer] 所有队列已清空, 帧引用已释放" << endl;

    // 4. 销毁 MPP 解码器和 FFmpeg 资源 (此时所有帧已归还)
    for (size_t i = 0; i < m_pipelines.size(); ++i)
    {
        if (m_pipelines[i].source)
        {
            m_pipelines[i].source->releaseResources();
        }
    }
    cout << "[RTStreamer] MPP/FFmpeg 资源已释放" << endl;

    // 5. 释放管理对象
    m_npuPool.reset();
    m_pipelines.clear();
    m_inferQueue.reset();

    m_initialized = false;
    cout << "[RTStreamer] 所有流水线已停止" << endl;
}

// ============================================================
// UI 层访问接口
// ============================================================

ThreadSafeQueue<shared_ptr<VideoFrame>>* RTStreamer::getRenderQueue(int index) const
{
    if (index < 0 || index >= static_cast<int>(m_pipelines.size()))
    {
        return nullptr;
    }
    return m_pipelines[index].renderQueue.get();
}

VideoSource* RTStreamer::getVideoSource(int index) const
{
    if (index < 0 || index >= static_cast<int>(m_pipelines.size()))
    {
        return nullptr;
    }
    return m_pipelines[index].source.get();
}

// ============================================================
// 统计信息
// ============================================================

uint64_t RTStreamer::totalDecodedFrames() const
{
    uint64_t total = 0;
    for (const auto& p : m_pipelines)
    {
        if (p.source)
        {
            total += p.source->decodedFrames();
        }
    }
    return total;
}

uint64_t RTStreamer::totalInferredFrames() const
{
    if (m_npuPool)
    {
        return m_npuPool->totalInferred();
    }
    return 0;
}

string RTStreamer::statusSummary() const
{
    string status;
    for (size_t i = 0; i < m_pipelines.size(); ++i)
    {
        if (m_pipelines[i].source && m_pipelines[i].source->isRunning())
        {
            status += "CH" + to_string(m_configs[i].id) + ": "
                    + to_string(m_pipelines[i].source->decodedFrames()) + "帧";

            // 添加渲染队列深度
            if (m_pipelines[i].renderQueue)
            {
                status += " (Q:" + to_string(m_pipelines[i].renderQueue->size()) + ")";
            }

            status += " | ";
        }
    }

    // 添加推理统计
    if (m_npuPool && m_npuPool->isRunning())
    {
        status += "NPU: " + to_string(m_npuPool->totalInferred()) + "帧";
    }

    return status;
}

// ============================================================
// 私有方法: 配置文件解析
// ============================================================

vector<ChannelConfig> RTStreamer::parseChannelsJson(const string& filepath)
{
    vector<ChannelConfig> channels;

    ifstream file(filepath);
    if (!file.is_open())
    {
        cerr << "[RTStreamer] 无法打开配置文件: " << filepath << endl;
        return channels;
    }

    // 读取整个文件
    stringstream buffer;
    buffer << file.rdbuf();
    string content = buffer.str();
    file.close();

    // 简易 JSON 解析
    // 解析 channels 数组中的每个对象
    size_t pos = 0;

    while ((pos = content.find("\"url\"", pos)) != string::npos)
    {
        ChannelConfig cfg;

        // 提取 URL
        size_t colon = content.find(':', pos);
        size_t quote1 = content.find('"', colon + 1);
        size_t quote2 = content.find('"', quote1 + 1);
        if (quote1 != string::npos && quote2 != string::npos)
        {
            cfg.url = content.substr(quote1 + 1, quote2 - quote1 - 1);
        }

        // 查找当前对象的起始位置 '{'
        size_t blockStart = content.rfind('{', pos);
        size_t blockEnd = content.find('}', pos);

        if (blockStart != string::npos)
        {
            // 解析 id 字段
            size_t idPos = content.find("\"id\"", blockStart);
            if (idPos != string::npos && idPos < pos)
            {
                size_t idColon = content.find(':', idPos);
                if (idColon != string::npos)
                {
                    cfg.id = atoi(content.c_str() + idColon + 1);
                }
            }

            // 解析 name 字段
            size_t namePos = content.find("\"name\"", blockStart);
            if (namePos != string::npos && namePos < blockEnd)
            {
                size_t nc = content.find(':', namePos);
                size_t nq1 = content.find('"', nc + 1);
                size_t nq2 = content.find('"', nq1 + 1);
                if (nq1 != string::npos && nq2 != string::npos)
                {
                    cfg.name = content.substr(nq1 + 1, nq2 - nq1 - 1);
                }
            }

            // 解析 enabled 字段 (可选，默认 true)
            size_t enabledPos = content.find("\"enabled\"", blockStart);
            if (enabledPos != string::npos && enabledPos < blockEnd)
            {
                size_t ec = content.find(':', enabledPos);
                if (ec != string::npos)
                {
                    // 查找 false 关键字
                    string rest = content.substr(ec + 1, 20);
                    if (rest.find("false") != string::npos)
                    {
                        cfg.enabled = false;
                    }
                }
            }
        }

        if (!cfg.url.empty())
        {
            channels.push_back(cfg);
            cout << "[RTStreamer] 解析通道 CH" << cfg.id << ": "
                 << cfg.name << " -> " << cfg.url
                 << (cfg.enabled ? "" : " [已禁用]") << endl;
        }

        pos = quote2 + 1;
    }

    return channels;
}

// ============================================================
// 私有方法: NPU 初始化
// ============================================================

bool RTStreamer::initNPU(const string& modelPath)
{
    cout << "[RTStreamer] 初始化 NPU 推理链路, 模型: " << modelPath << endl;

    // 创建 NPU 线程池 (3 个 Worker, 对应 3 个 NPU 核心)
    m_npuPool = make_unique<NPUThreadPool>(3);

    if (!m_npuPool->init(modelPath, m_inferQueue.get()))
    {
        cerr << "[RTStreamer] NPU 模型加载失败: " << modelPath << endl;
        m_npuPool.reset();
        return false;
    }

    cout << "[RTStreamer] NPU 推理链路初始化完成 (3 Worker)" << endl;
    return true;
}
