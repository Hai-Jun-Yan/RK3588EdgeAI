/**
 * main.cpp - Stage 6: 多路并发与配置化 (Production Scale)
 * 
 * Qt 图形应用入口程序
 * 功能:
 *   1. 从 channels.json 读取 N 路 RTSP 配置
 *   2. 使用 RTStreamer 管理 N 路流水线 (解码 + 推理)
 *   3. 动态网格布局显示 N 路视频画面
 *   4. 每路画面支持推理结果叠加 (检测框 + 标签)
 * 
 * 用法:
 *   ./RK3588_RTSP_Stage6 config/channels.json
 *   ./RK3588_RTSP_Stage6 config/channels.json model/yolo11n_int8_rk3588.rknn
 *   ./RK3588_RTSP_Stage6 rtsp://127.0.0.1:8554/live/cam0
 *   ./RK3588_RTSP_Stage6   (默认加载 config/channels.json)
 * 
 * 验收效果:
 *   修改 json 配置为 4 路，启动程序后，
 *   界面自动显示 2x2 的 4 路视频监控画面，且均有检测功能。
 */

#include <QApplication>
#include <QDebug>
#include <QString>
#include <QFile>
#include <QDir>

#include <iostream>

#include "gui/MainWindow.h"

using namespace std;

// ============================================================
// 查找模型文件
// ============================================================
static QString findModelFile()
{
    // 按优先级查找模型文件
    QStringList searchPaths = {
        QCoreApplication::applicationDirPath() + "/../model/yolo11n_int8_rk3588.rknn",
        QCoreApplication::applicationDirPath() + "/model/yolo11n_int8_rk3588.rknn",
        "model/yolo11n_int8_rk3588.rknn",
        "../model/yolo11n_int8_rk3588.rknn",
    };

    for (const auto& path : searchPaths)
    {
        if (QFile::exists(path))
        {
            return QDir(path).absolutePath();
        }
    }

    return "";
}

// ============================================================
// 查找默认配置文件
// ============================================================
static QString findConfigFile()
{
    QStringList searchPaths = {
        QCoreApplication::applicationDirPath() + "/../config/channels.json",
        QCoreApplication::applicationDirPath() + "/config/channels.json",
        "config/channels.json",
        "../config/channels.json",
    };

    for (const auto& path : searchPaths)
    {
        if (QFile::exists(path))
        {
            return QDir(path).absolutePath();
        }
    }

    return "";
}

// ============================================================
// 主函数入口
// ============================================================
int main(int argc, char* argv[])
{
    // 设置 Qt 属性 (在创建 QApplication 之前)
    QCoreApplication::setAttribute(Qt::AA_UseOpenGLES);

    // 创建 Qt 应用程序
    QApplication app(argc, argv);

    cout << "==============================================" << endl;
    cout << "  RK3588 RTSP 阶段 6 - 多路并发与配置化" << endl;
    cout << "  (Production Scale)" << endl;
    cout << "  编译时间: " << __DATE__ << " " << __TIME__ << endl;
    cout << "==============================================" << endl << endl;

    // 查找模型文件
    QString modelPath = findModelFile();
    if (modelPath.isEmpty())
    {
        qWarning() << "[MAIN] 未找到 RKNN 模型文件! 将仅进行视频渲染, 不进行推理.";
        qWarning() << "[MAIN] 请将模型放置在 model/yolo11n_int8_rk3588.rknn";
    }
    else
    {
        qDebug() << "[MAIN] 模型文件:" << modelPath;
    }

    // 创建主窗口
    MainWindow mainWindow;

    // 解析命令行参数
    QString configPath;
    QString rtspUrl;

    if (argc > 1)
    {
        QString arg = QString::fromLocal8Bit(argv[1]);

        if (arg.endsWith(".json"))
        {
            configPath = arg;
        }
        else
        {
            rtspUrl = arg;
        }
    }

    // 如果命令行指定了模型路径 (第二个参数)
    if (argc > 2)
    {
        QString arg2 = QString::fromLocal8Bit(argv[2]);
        if (arg2.endsWith(".rknn"))
        {
            modelPath = arg2;
            qDebug() << "[MAIN] 使用命令行指定的模型:" << modelPath;
        }
    }

    // 启动视频通道
    int startedChannels = 0;

    if (!configPath.isEmpty())
    {
        // 模式 1: 从指定的配置文件启动 N 路
        qDebug() << "[MAIN] 使用配置文件:" << configPath;
        startedChannels = mainWindow.loadAndStart(configPath, modelPath);
    }
    else if (!rtspUrl.isEmpty())
    {
        // 模式 2: 从 RTSP URL 启动单路
        qDebug() << "[MAIN] 使用单路 RTSP:" << rtspUrl;
        if (mainWindow.startSingleChannel(rtspUrl, modelPath))
        {
            startedChannels = 1;
        }
    }
    else
    {
        // 模式 3: 自动查找默认配置文件
        QString defaultConfig = findConfigFile();
        if (!defaultConfig.isEmpty())
        {
            qDebug() << "[MAIN] 使用默认配置文件:" << defaultConfig;
            startedChannels = mainWindow.loadAndStart(defaultConfig, modelPath);
        }

        // 如果配置文件也没找到，使用默认 URL
        if (startedChannels == 0)
        {
            QString defaultUrl = "rtsp://127.0.0.1:8554/live/cam0";
            qDebug() << "[MAIN] 使用默认 RTSP URL:" << defaultUrl;
            if (mainWindow.startSingleChannel(defaultUrl, modelPath))
            {
                startedChannels = 1;
            }
        }
    }

    if (startedChannels == 0)
    {
        qCritical() << "[MAIN] 没有成功启动任何通道!";
        qDebug() << "用法:";
        qDebug() << "  ./RK3588_RTSP_Stage6 config/channels.json";
        qDebug() << "  ./RK3588_RTSP_Stage6 config/channels.json model/yolo11n_int8_rk3588.rknn";
        qDebug() << "  ./RK3588_RTSP_Stage6 rtsp://127.0.0.1:8554/live/cam0";
        qDebug() << "  ./RK3588_RTSP_Stage6   (默认加载 config/channels.json)";
        return 1;
    }

    cout << endl;
    cout << "[MAIN] 成功启动 " << startedChannels << " 个通道" << endl;
    cout << "[MAIN] N 路并发流水线运行中..." << endl;
    cout << endl;

    // 显示主窗口
    mainWindow.show();

    // 进入 Qt 事件循环
    return app.exec();
}
