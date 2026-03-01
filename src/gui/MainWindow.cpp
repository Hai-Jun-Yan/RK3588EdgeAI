/**
 * MainWindow.cpp - Qt 主窗口实现
 * 
 * Stage 6: 多路并发与配置化 (Production Scale)
 * 
 * 架构:
 *   MainWindow 通过 RTStreamer 管理后端 Pipeline，
 *   自身只负责:
 *     1. 创建 VideoWidget 并绑定渲染队列
 *     2. 动态网格布局 (2x2, 3x3 等)
 *     3. 状态栏定时刷新
 */

#include "gui/MainWindow.h"

#include <QCloseEvent>
#include <QStatusBar>
#include <QDebug>
#include <cmath>

using namespace std;

// ============================================================
// 构造函数 / 析构函数
// ============================================================

MainWindow::MainWindow(QWidget* parent)
    : QMainWindow(parent)
{
    setupUI();

    // 创建 RTStreamer 核心管理实例
    m_streamer = make_unique<RTStreamer>();

    // 创建状态更新定时器
    m_statusTimer = new QTimer(this);
    connect(m_statusTimer, &QTimer::timeout, this, &MainWindow::updateStatusBar);
    m_statusTimer->start(1000);  // 每秒更新一次
}

MainWindow::~MainWindow()
{
    stopAll();
}

// ============================================================
// 公共接口
// ============================================================

int MainWindow::loadAndStart(const QString& configPath, const QString& modelPath)
{
    // 1. 加载通道配置
    int configCount = m_streamer->loadConfig(configPath.toStdString());
    if (configCount <= 0)
    {
        qWarning() << "[MainWindow] 配置加载失败:" << configPath;
        return 0;
    }

    // 2. 初始化流水线 (创建 VideoSource + 队列 + NPU)
    int initCount = m_streamer->init(modelPath.toStdString());
    if (initCount <= 0)
    {
        qWarning() << "[MainWindow] 流水线初始化失败";
        return 0;
    }

    // 3. 创建 VideoWidget 并绑定渲染队列
    createVideoWidgets();

    // 4. 更新网格布局
    updateGridLayout();

    // 5. 启动所有流水线
    int startCount = m_streamer->start();

    // 6. 启动所有 VideoWidget 渲染
    for (auto* widget : m_videoWidgets)
    {
        widget->startRendering(33);  // ~30fps
    }

    // 7. 更新窗口标题
    setWindowTitle(QString("RK3588 RTSP Stage 6 - %1 路监控").arg(startCount));

    qDebug() << "[MainWindow] 成功启动" << startCount << "路视频流";
    return startCount;
}

bool MainWindow::startSingleChannel(const QString& rtspUrl, const QString& modelPath)
{
    // 构建单通道配置
    ChannelConfig cfg;
    cfg.id = 0;
    cfg.url = rtspUrl.toStdString();
    cfg.name = "Single_Channel";
    cfg.enabled = true;

    m_streamer->addChannelConfig(cfg);

    // 初始化
    int initCount = m_streamer->init(modelPath.toStdString());
    if (initCount <= 0)
    {
        qWarning() << "[MainWindow] 单通道初始化失败";
        return false;
    }

    // 创建 UI
    createVideoWidgets();
    updateGridLayout();

    // 启动
    int startCount = m_streamer->start();

    // 启动渲染
    for (auto* widget : m_videoWidgets)
    {
        widget->startRendering(33);
    }

    setWindowTitle("RK3588 RTSP Stage 6 - 单通道监控");

    return (startCount > 0);
}

void MainWindow::stopAll()
{
    qDebug() << "[MainWindow] 正在停止所有通道...";

    // 1. 停止所有 VideoWidget 渲染
    for (auto* widget : m_videoWidgets)
    {
        if (widget)
        {
            widget->stopRendering();
        }
    }

    // 2. 释放 VideoWidget 持有的帧引用
    //    必须在 RTStreamer::stop() 之前执行,
    //    否则 MPP 解码器销毁时仍有帧未归还, 导致 DMA 内存泄漏
    for (auto* widget : m_videoWidgets)
    {
        if (widget)
        {
            widget->releaseFrame();
        }
    }

    // 3. 停止 RTStreamer (会按正确顺序: 停线程 → 清队列 → 销毁 MPP)
    if (m_streamer)
    {
        m_streamer->stop();
    }

    qDebug() << "[MainWindow] 所有通道已停止";
}

// ============================================================
// 事件处理
// ============================================================

void MainWindow::closeEvent(QCloseEvent* event)
{
    stopAll();
    event->accept();
}

// ============================================================
// 私有方法: UI 初始化
// ============================================================

void MainWindow::setupUI()
{
    setWindowTitle("RK3588 RTSP Stage 6 - 多路并发与配置化");
    resize(1280, 720);

    // 创建中央控件和网格布局
    m_centralWidget = new QWidget(this);
    m_gridLayout = new QGridLayout(m_centralWidget);
    m_gridLayout->setSpacing(2);
    m_gridLayout->setContentsMargins(2, 2, 2, 2);

    setCentralWidget(m_centralWidget);

    // 创建状态栏
    statusBar()->showMessage("就绪 - 等待配置加载");
}

// ============================================================
// 私有方法: 创建 VideoWidget
// ============================================================

void MainWindow::createVideoWidgets()
{
    int channelCount = m_streamer->channelCount();
    const auto& configs = m_streamer->channelConfigs();

    qDebug() << "[MainWindow] 创建" << channelCount << "个 VideoWidget";

    for (int i = 0; i < channelCount; ++i)
    {
        // 获取该通道的渲染队列
        auto* renderQueue = m_streamer->getRenderQueue(i);
        if (!renderQueue)
        {
            qWarning() << "[MainWindow] CH" << configs[i].id << " 渲染队列无效, 跳过";
            continue;
        }

        // 创建 VideoWidget，绑定通道 ID 和渲染队列
        auto* widget = new VideoWidget(configs[i].id, *renderQueue, m_centralWidget);
        widget->setObjectName(QString("VideoWidget_%1").arg(configs[i].id));

        m_videoWidgets.push_back(widget);
        qDebug() << "[MainWindow] VideoWidget CH" << configs[i].id << " 创建完成";
    }
}

// ============================================================
// 私有方法: 网格布局
// ============================================================

pair<int, int> MainWindow::calculateGridSize(int channelCount)
{
    if (channelCount <= 0) return {0, 0};
    if (channelCount == 1) return {1, 1};
    if (channelCount == 2) return {1, 2};
    if (channelCount <= 4) return {2, 2};
    if (channelCount <= 6) return {2, 3};
    if (channelCount <= 9) return {3, 3};
    if (channelCount <= 12) return {3, 4};
    if (channelCount <= 16) return {4, 4};

    // 超过 16 路，动态计算
    int cols = static_cast<int>(ceil(sqrt(channelCount)));
    int rows = static_cast<int>(ceil(static_cast<double>(channelCount) / cols));
    return {rows, cols};
}

void MainWindow::updateGridLayout()
{
    if (m_videoWidgets.empty())
    {
        return;
    }

    int count = static_cast<int>(m_videoWidgets.size());
    auto [rows, cols] = calculateGridSize(count);

    qDebug() << "[MainWindow] 更新网格布局:" << rows << "x" << cols
             << "(" << count << "路)";

    // 清空现有布局
    while (QLayoutItem* item = m_gridLayout->takeAt(0))
    {
        delete item;  // 只删除 LayoutItem，不删除 Widget
    }

    // 重新添加到网格
    int idx = 0;
    for (int r = 0; r < rows && idx < count; ++r)
    {
        for (int c = 0; c < cols && idx < count; ++c)
        {
            m_gridLayout->addWidget(m_videoWidgets[idx], r, c);
            idx++;
        }
    }
}

// ============================================================
// 私有方法: 状态栏更新
// ============================================================

void MainWindow::updateStatusBar()
{
    if (!m_streamer || !m_streamer->isRunning())
    {
        return;
    }

    QString status = QString::fromStdString(m_streamer->statusSummary());
    if (!status.isEmpty())
    {
        statusBar()->showMessage(status);
    }
}
