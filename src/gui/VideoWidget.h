#pragma once
/**
 * VideoWidget.h - EGL 零拷贝视频渲染控件 + 检测框叠加绘制
 * 
 * Stage 5: 在视频画面上叠加绘制推理结果 (检测框 + 类别标签 + 置信度)
 * 
 * 核心流程:
 *   1. 从渲染队列获取 VideoFrame (包含 dma_fd)
 *   2. 调用 eglCreateImageKHR 将 dma_fd 导入为 EGLImage
 *   3. 通过 glEGLImageTargetTexture2DOES 绑定为 OES 纹理
 *   4. Fragment Shader (samplerExternalOES) 自动完成 NV12 → RGB 转换
 *   5. GPU 渲染全屏四边形 (Fullscreen Quad) 上屏
 *   6. 使用 QPainter 叠加绘制检测框和标签 (Stage 5 新增)
 * 
 * 整个过程零拷贝，CPU 不参与任何像素搬运
 * 检测框叠加延迟策略: 渲染线程不阻塞等待推理结果，
 * 如果当前帧未推理完成则复用上一帧的检测结果
 */

// Qt headers 必须在 EGL/X11 headers 之前包含
// 因为 X11 定义的 None, Bool 等宏会与 Qt 类冲突
#include <QOpenGLWidget>
#include <QOpenGLFunctions>
#include <QOpenGLShaderProgram>
#include <QTimer>
#include <QPainter>
#include <QFont>
#include <QColor>
#include <memory>
#include <atomic>
#include <cstdint>

#include "core/VideoTypes.h"
#include "core/ThreadSafeQueue.h"

/**
 * VideoWidget - 基于 QOpenGLWidget 的 EGL 零拷贝渲染控件
 * 
 * 每个实例对应一路视频通道，从对应的渲染队列中获取帧并渲染
 */
class VideoWidget : public QOpenGLWidget, protected QOpenGLFunctions
{
    Q_OBJECT

public:
    /**
     * 构造函数
     * @param channelId  该控件绑定的通道 ID
     * @param renderQueue 该通道对应的渲染队列引用
     * @param parent      父控件
     */
    explicit VideoWidget(int channelId,
                         ThreadSafeQueue<std::shared_ptr<VideoFrame>>& renderQueue,
                         QWidget* parent = nullptr);

    /**
     * 析构函数，释放 OpenGL 和 EGL 资源
     */
    ~VideoWidget() override;

    /**
     * 获取该控件绑定的通道 ID
     */
    int channelId() const { return m_channelId; }

    /**
     * 启动渲染定时器 (默认 33ms ≈ 30fps)
     */
    void startRendering(int intervalMs = 33);

    /**
     * 停止渲染定时器
     */
    void stopRendering();

    /**
     * 释放当前持有的帧引用
     * 必须在 MPP 解码器销毁之前调用,
     * 否则 MppBufferDeleter 会在 MPP 已销毁后执行导致内存泄漏
     */
    void releaseFrame();

protected:
    /**
     * OpenGL 初始化回调
     * 加载 EGL 扩展函数指针、编译 Shader、创建 VBO
     */
    void initializeGL() override;

    /**
     * OpenGL 窗口大小变化回调
     * 更新 viewport
     */
    void resizeGL(int w, int h) override;

    /**
     * OpenGL 绑制回调
     * 从队列取帧 → 创建 EGLImage → 绑定 OES 纹理 → 绘制全屏 Quad → 叠加检测框
     */
    void paintGL() override;

private:
    /**
     * 加载并编译 Shader 文件
     * @return 成功返回 true
     */
    bool loadShaders();

    /**
     * 初始化全屏四边形 (Fullscreen Quad) 的 VBO
     */
    void initQuadVBO();

    /**
     * 加载 EGL 扩展函数指针
     * - eglCreateImageKHR
     * - eglDestroyImageKHR
     * - glEGLImageTargetTexture2DOES
     * @return 成功返回 true
     */
    bool loadEGLExtensions();

    /**
     * 从 dma_fd 创建 EGLImage (NV12 双平面)
     * @param frame 包含 dma_fd 的视频帧
     * @return 创建的 EGLImage (void*)，失败返回 nullptr
     */
    void* createEGLImage(const std::shared_ptr<VideoFrame>& frame);

    /**
     * 销毁 EGLImage
     * @param image 要销毁的 EGLImage
     */
    void destroyEGLImage(void* image);

    /**
     * OES 模式渲染 (零拷贝)
     */
    void renderOESMode();

    /**
     * 备用模式渲染 (需要 CPU 拷贝)
     */
    void renderFallbackMode();

    /**
     * 叠加绘制检测框和标签 (Stage 5 新增)
     * 在 OpenGL 渲染结束后，使用 QPainter 在视频画面之上绘制:
     *   - 检测框 (矩形边框)
     *   - 类别标签 + 置信度
     *   - 通道信息 (可选)
     */
    void drawDetectResults();

    /**
     * 更新缓存的检测结果 (Stage 5 新增)
     * 策略: 如果当前帧已推理完成，使用其结果；
     *       否则复用上一帧的检测结果 (保证画面不闪烁)
     */
    void updateCachedResults();

    /**
     * 根据类别 ID 获取绘制颜色 (Stage 5 新增)
     * 不同类别使用不同的颜色，提高视觉区分度
     */
    static QColor getColorForClass(int classId);

private:
    // --- 通道配置 ---
    int m_channelId;                    // 绑定的通道 ID

    // --- 渲染队列 ---
    ThreadSafeQueue<std::shared_ptr<VideoFrame>>& m_renderQueue;

    // --- 定时器驱动渲染 ---
    QTimer* m_renderTimer = nullptr;

    // --- OpenGL Shader ---
    QOpenGLShaderProgram* m_shaderProgram = nullptr;
    uint32_t m_vbo = 0;                 // 顶点缓冲对象 (GLuint)

    // --- OES 纹理 (Mali GPU 零拷贝模式) ---
    uint32_t m_textureOES = 0;          // OES 纹理 ID (GLuint)

    // --- 备用纹理 (桌面 OpenGL 模式) ---
    uint32_t m_textureY = 0;            // Y 平面纹理 (GLuint)
    uint32_t m_textureUV = 0;           // UV 平面纹理 (GLuint)
    bool m_useFallbackMode = false;     // 是否使用备用模式

    // --- Shader attribute/uniform locations ---
    int32_t m_attrPosition = -1;        // a_Position (GLint)
    int32_t m_attrTexCoord = -1;        // a_TexCoord (GLint)
    int32_t m_uniformTexture = -1;      // u_Texture (OES 模式)
    int32_t m_uniformTextureY = -1;     // u_TextureY (备用模式)
    int32_t m_uniformTextureUV = -1;    // u_TextureUV (备用模式)

    // --- EGL 扩展函数指针 (使用 void* 避免头文件依赖) ---
    void* m_eglCreateImageKHR = nullptr;
    void* m_eglDestroyImageKHR = nullptr;
    void* m_glEGLImageTargetTexture2DOES = nullptr;

    // --- 状态 ---
    bool m_glInitialized = false;       // OpenGL 是否已初始化
    bool m_eglExtLoaded = false;        // EGL 扩展是否已加载
    std::shared_ptr<VideoFrame> m_currentFrame; // 当前正在渲染的帧

    // --- Stage 5: 检测框叠加相关 ---
    std::vector<ObjectBox> m_cachedResults;     // 缓存的检测结果 (用于复用)
    int m_cachedFrameWidth = 0;                 // 缓存结果对应的帧宽度
    int m_cachedFrameHeight = 0;                // 缓存结果对应的帧高度
    bool m_overlayEnabled = true;               // 是否启用叠加绘制

    // --- 统计 ---
    std::atomic<uint64_t> m_renderedFrames{0};  // 累计渲染帧数
    std::atomic<uint64_t> m_overlayFrames{0};   // 累计叠加绘制帧数 (有检测结果的帧)
};
