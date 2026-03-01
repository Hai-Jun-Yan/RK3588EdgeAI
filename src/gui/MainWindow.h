#pragma once
/**
 * MainWindow.h - Qt 主窗口
 * 
 * Stage 6: 多路并发与配置化 (Production Scale)
 * 
 * 功能:
 *   1. 使用 RTStreamer 管理 N 路视频流水线 (解耦)
 *   2. 动态创建 N 个 VideoWidget，绑定到 RTStreamer 的渲染队列
 *   3. 使用 QGridLayout 自动计算并布局网格视图
 *   4. 状态栏实时显示各通道统计信息
 * 
 * 架构变化 (相比 Stage 5):
 *   Stage 5: MainWindow 直接管理 VideoSource + Queue + NPU
 *   Stage 6: MainWindow 只负责 UI，RTStreamer 管理数据流
 */

#include <QMainWindow>
#include <QGridLayout>
#include <QTimer>
#include <QLabel>
#include <vector>
#include <memory>

#include "core/RTStreamer.h"
#include "gui/VideoWidget.h"

/**
 * MainWindow - 主窗口类
 * 
 * 通过 RTStreamer 管理后端流水线，
 * 自身只负责 VideoWidget 创建、网格布局、状态显示
 */
class MainWindow : public QMainWindow
{
    Q_OBJECT

public:
    /**
     * 构造函数
     * @param parent 父控件
     */
    explicit MainWindow(QWidget* parent = nullptr);

    /**
     * 析构函数
     */
    ~MainWindow() override;

    /**
     * 从配置文件启动多路流水线
     * @param configPath channels.json 配置文件路径
     * @param modelPath  RKNN 模型文件路径 (可选)
     * @return 成功启动的通道数
     */
    int loadAndStart(const QString& configPath, const QString& modelPath = "");

    /**
     * 从 RTSP URL 直接启动单通道
     * @param rtspUrl RTSP 地址
     * @param modelPath RKNN 模型文件路径 (可选)
     * @return 成功返回 true
     */
    bool startSingleChannel(const QString& rtspUrl, const QString& modelPath = "");

    /**
     * 停止所有通道
     */
    void stopAll();

protected:
    /**
     * 窗口关闭事件处理
     */
    void closeEvent(QCloseEvent* event) override;

private:
    /**
     * 初始化 UI 组件
     */
    void setupUI();

    /**
     * 创建 VideoWidget 并绑定到 RTStreamer 的渲染队列
     * 必须在 RTStreamer::init() 之后调用
     */
    void createVideoWidgets();

    /**
     * 根据通道数计算网格的行列数
     * @param channelCount 通道数量
     * @return pair<rows, cols>
     */
    std::pair<int, int> calculateGridSize(int channelCount);

    /**
     * 根据 Widget 数量更新网格布局
     */
    void updateGridLayout();

    /**
     * 更新状态栏信息 (定时器回调)
     */
    void updateStatusBar();

private:
    // --- UI 组件 ---
    QWidget* m_centralWidget = nullptr;
    QGridLayout* m_gridLayout = nullptr;

    // --- 核心管理 (Stage 6 新增) ---
    std::unique_ptr<RTStreamer> m_streamer;

    // --- VideoWidget 列表 (由 Qt 父子关系管理生命周期) ---
    std::vector<VideoWidget*> m_videoWidgets;

    // --- 状态定时器 ---
    QTimer* m_statusTimer = nullptr;
};
