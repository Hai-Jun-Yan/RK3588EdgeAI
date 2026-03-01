/**
 * VideoWidget.cpp - EGL 零拷贝视频渲染控件实现 + 检测框叠加绘制
 * 
 * Stage 5: 视觉融合 (Overlay)
 * 
 * 零拷贝渲染流程:
 *   dma_fd → eglCreateImageKHR → glEGLImageTargetTexture2DOES → GPU 渲染
 *   整个过程 CPU 不参与任何像素搬运
 * 
 * 叠加绘制流程 (Stage 5 新增):
 *   OpenGL 渲染完成后 → QPainter 叠加检测框/标签/置信度
 *   采用"延迟复用"策略: 如果当前帧未推理完成，复用上一帧的检测结果
 */

// EGL/GL headers 必须首先包含
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES2/gl2.h>
#include <GLES2/gl2ext.h>

// 取消 X11 定义的与 Qt 冲突的宏
#ifdef None
#undef None
#endif
#ifdef Bool
#undef Bool
#endif
#ifdef Status
#undef Status
#endif
#ifdef CursorShape
#undef CursorShape
#endif
#ifdef KeyPress
#undef KeyPress
#endif
#ifdef KeyRelease
#undef KeyRelease
#endif
#ifdef FocusIn
#undef FocusIn
#endif
#ifdef FocusOut
#undef FocusOut
#endif
#ifdef FontChange
#undef FontChange
#endif
#ifdef Expose
#undef Expose
#endif
#ifdef GrayScale
#undef GrayScale
#endif
#ifdef Unsorted
#undef Unsorted
#endif

// 现在可以安全地包含 Qt headers
#include "gui/VideoWidget.h"

#include <QFile>
#include <QDebug>
#include <QCoreApplication>
#include <QPainter>
#include <QPen>
#include <QBrush>
#include <QFont>
#include <QFontMetrics>

#include <drm_fourcc.h>     // DRM_FORMAT_NV12
#include <sys/mman.h>       // mmap for fallback mode

using namespace std;

// ============================================================
// 构造函数 / 析构函数
// ============================================================

VideoWidget::VideoWidget(int channelId,
                         ThreadSafeQueue<shared_ptr<VideoFrame>>& renderQueue,
                         QWidget* parent)
    : QOpenGLWidget(parent)
    , m_channelId(channelId)
    , m_renderQueue(renderQueue)
{
    // 设置控件属性
    setMinimumSize(320, 240);
    
    // 创建渲染定时器 (不启动)
    m_renderTimer = new QTimer(this);
    connect(m_renderTimer, &QTimer::timeout, this, QOverload<>::of(&VideoWidget::update));
}

VideoWidget::~VideoWidget()
{
    stopRendering();
    
    // 清理 OpenGL 资源需要在 GL 上下文中进行
    makeCurrent();
    
    if (m_textureOES != 0)
    {
        glDeleteTextures(1, &m_textureOES);
        m_textureOES = 0;
    }
    
    if (m_textureY != 0)
    {
        glDeleteTextures(1, &m_textureY);
        m_textureY = 0;
    }
    
    if (m_textureUV != 0)
    {
        glDeleteTextures(1, &m_textureUV);
        m_textureUV = 0;
    }
    
    if (m_vbo != 0)
    {
        glDeleteBuffers(1, &m_vbo);
        m_vbo = 0;
    }
    
    delete m_shaderProgram;
    m_shaderProgram = nullptr;
    
    doneCurrent();
    
    qDebug() << "[VideoWidget" << m_channelId << "] 已销毁，累计渲染帧数:" << m_renderedFrames.load();
}

// ============================================================
// 公共接口
// ============================================================

void VideoWidget::startRendering(int intervalMs)
{
    if (!m_renderTimer->isActive())
    {
        m_renderTimer->start(intervalMs);
        qDebug() << "[VideoWidget" << m_channelId << "] 开始渲染，间隔:" << intervalMs << "ms";
    }
}

void VideoWidget::stopRendering()
{
    if (m_renderTimer->isActive())
    {
        m_renderTimer->stop();
        qDebug() << "[VideoWidget" << m_channelId << "] 停止渲染";
    }
}

void VideoWidget::releaseFrame()
{
    m_currentFrame.reset();
    m_cachedResults.clear();
    qDebug() << "[VideoWidget" << m_channelId << "] 帧引用已释放";
}

// ============================================================
// OpenGL 回调函数
// ============================================================

void VideoWidget::initializeGL()
{
    // 初始化 OpenGL 函数
    initializeOpenGLFunctions();
    
    qDebug() << "[VideoWidget" << m_channelId << "] OpenGL 版本:" << reinterpret_cast<const char*>(glGetString(GL_VERSION));
    qDebug() << "[VideoWidget" << m_channelId << "] GLSL 版本:" << reinterpret_cast<const char*>(glGetString(GL_SHADING_LANGUAGE_VERSION));
    qDebug() << "[VideoWidget" << m_channelId << "] 厂商:" << reinterpret_cast<const char*>(glGetString(GL_VENDOR));
    qDebug() << "[VideoWidget" << m_channelId << "] 渲染器:" << reinterpret_cast<const char*>(glGetString(GL_RENDERER));
    
    // 加载 EGL 扩展函数
    if (!loadEGLExtensions())
    {
        qWarning() << "[VideoWidget" << m_channelId << "] EGL 扩展加载失败，将尝试备用模式";
    }
    
    // 加载并编译 Shader (优先 OES，失败则使用备用)
    if (!loadShaders())
    {
        qCritical() << "[VideoWidget" << m_channelId << "] 加载 Shader 失败！";
        return;
    }
    
    // 初始化全屏四边形 VBO
    initQuadVBO();
    
    // 根据模式创建纹理
    if (m_useFallbackMode)
    {
        // 备用模式: 创建 Y 和 UV 两个普通纹理
        glGenTextures(1, &m_textureY);
        glBindTexture(GL_TEXTURE_2D, m_textureY);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        
        glGenTextures(1, &m_textureUV);
        glBindTexture(GL_TEXTURE_2D, m_textureUV);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glBindTexture(GL_TEXTURE_2D, 0);
        
        qDebug() << "[VideoWidget" << m_channelId << "] 备用模式纹理创建完成";
    }
    else
    {
        // OES 模式: 创建 OES 纹理
        glGenTextures(1, &m_textureOES);
        glBindTexture(GL_TEXTURE_EXTERNAL_OES, m_textureOES);
        glTexParameteri(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glBindTexture(GL_TEXTURE_EXTERNAL_OES, 0);
    }
    
    // 设置清屏颜色 (深灰色背景)
    glClearColor(0.2f, 0.2f, 0.2f, 1.0f);
    
    m_glInitialized = true;
    qDebug() << "[VideoWidget" << m_channelId << "] OpenGL 初始化完成";
}

void VideoWidget::resizeGL(int w, int h)
{
    glViewport(0, 0, w, h);
}

void VideoWidget::paintGL()
{
    glClear(GL_COLOR_BUFFER_BIT);
    
    if (!m_glInitialized)
    {
        return;
    }
    
    // 尝试从渲染队列获取新帧
    shared_ptr<VideoFrame> newFrame;
    if (m_renderQueue.try_pop(newFrame) && newFrame)
    {
        m_currentFrame = newFrame;
    }
    
    // 如果没有可渲染的帧，直接返回
    if (!m_currentFrame || m_currentFrame->dma_fd < 0)
    {
        return;
    }
    
    if (m_useFallbackMode)
    {
        // ===== 备用模式: 手动上传 Y/UV 纹理 =====
        renderFallbackMode();
    }
    else
    {
        // ===== OES 模式: EGLImage 零拷贝 =====
        renderOESMode();
    }
    
    m_renderedFrames.fetch_add(1);
    
    // ===== Stage 5: 叠加绘制检测框和标签 =====
    if (m_overlayEnabled)
    {
        updateCachedResults();
        drawDetectResults();
    }
    
    // 每 100 帧打印一次统计信息
    if (m_renderedFrames.load() % 100 == 0)
    {
        qDebug() << "[VideoWidget" << m_channelId << "] 累计渲染帧数:" << m_renderedFrames.load()
                 << "叠加帧数:" << m_overlayFrames.load()
                 << (m_useFallbackMode ? "(备用模式)" : "(OES零拷贝)");
    }
}

void VideoWidget::renderOESMode()
{
    if (!m_eglExtLoaded)
    {
        return;
    }
    
    // 创建 EGLImage 并绑定为 OES 纹理
    void* eglImage = createEGLImage(m_currentFrame);
    if (!eglImage)
    {
        qWarning() << "[VideoWidget" << m_channelId << "] 创建 EGLImage 失败";
        return;
    }
    
    // 绑定 EGLImage 到 OES 纹理
    glBindTexture(GL_TEXTURE_EXTERNAL_OES, m_textureOES);
    auto imageTargetFunc = reinterpret_cast<PFNGLEGLIMAGETARGETTEXTURE2DOESPROC>(m_glEGLImageTargetTexture2DOES);
    imageTargetFunc(GL_TEXTURE_EXTERNAL_OES, reinterpret_cast<GLeglImageOES>(eglImage));
    
    // 使用 Shader 程序
    m_shaderProgram->bind();
    
    // 绑定 VBO
    glBindBuffer(GL_ARRAY_BUFFER, m_vbo);
    
    // 设置顶点属性
    glEnableVertexAttribArray(m_attrPosition);
    glVertexAttribPointer(m_attrPosition, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(GLfloat), (void*)0);
    
    glEnableVertexAttribArray(m_attrTexCoord);
    glVertexAttribPointer(m_attrTexCoord, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(GLfloat), (void*)(2 * sizeof(GLfloat)));
    
    // 绑定纹理到纹理单元 0
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_EXTERNAL_OES, m_textureOES);
    glUniform1i(m_uniformTexture, 0);
    
    // 绘制全屏四边形
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    
    // 清理
    glDisableVertexAttribArray(m_attrPosition);
    glDisableVertexAttribArray(m_attrTexCoord);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glBindTexture(GL_TEXTURE_EXTERNAL_OES, 0);
    m_shaderProgram->release();
    
    // 销毁 EGLImage
    destroyEGLImage(eglImage);

    // 计算并打印显示延迟 (System Latency)
    // 仅在每 30 帧打印一次，避免刷屏
    m_renderedFrames.fetch_add(1);
    if (m_currentFrame->capture_time_ms > 0 && m_renderedFrames.load() % 30 == 0)
    {
        auto now = std::chrono::steady_clock::now();
        int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
        int64_t latency = now_ms - m_currentFrame->capture_time_ms;
        qDebug() << "[VideoWidget" << m_channelId << "] 显示延迟:" << latency << "ms";
    }
}

void VideoWidget::renderFallbackMode()
{
    // 备用模式: 从 DMA buffer 读取数据并上传到纹理
    // 注意: 这不是真正的零拷贝，需要 CPU 参与数据拷贝
    
    const auto& frame = m_currentFrame;
    int ySize = frame->hor_stride * frame->ver_stride;
    int uvSize = ySize / 2;  // NV12: UV 平面大小是 Y 平面的一半
    int totalSize = ySize + uvSize;
    
    // mmap DMA buffer
    void* mappedData = mmap(nullptr, totalSize, PROT_READ, MAP_SHARED, frame->dma_fd, 0);
    if (mappedData == MAP_FAILED)
    {
        qWarning() << "[VideoWidget" << m_channelId << "] mmap 失败";
        return;
    }
    
    uint8_t* yPlane = static_cast<uint8_t*>(mappedData);
    uint8_t* uvPlane = yPlane + ySize;
    
    // 上传 Y 纹理 (单通道)
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, m_textureY);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RED, frame->hor_stride, frame->ver_stride,
                 0, GL_RED, GL_UNSIGNED_BYTE, yPlane);
    
    // 上传 UV 纹理 (双通道交织)
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, m_textureUV);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RG, frame->hor_stride / 2, frame->ver_stride / 2,
                 0, GL_RG, GL_UNSIGNED_BYTE, uvPlane);
    
    // 解除映射
    munmap(mappedData, totalSize);
    
    // 使用 Shader 程序
    m_shaderProgram->bind();
    
    // 绑定 VBO
    glBindBuffer(GL_ARRAY_BUFFER, m_vbo);
    
    // 设置顶点属性
    glEnableVertexAttribArray(m_attrPosition);
    glVertexAttribPointer(m_attrPosition, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(GLfloat), (void*)0);
    
    glEnableVertexAttribArray(m_attrTexCoord);
    glVertexAttribPointer(m_attrTexCoord, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(GLfloat), (void*)(2 * sizeof(GLfloat)));
    
    // 绑定纹理
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, m_textureY);
    glUniform1i(m_uniformTextureY, 0);
    
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, m_textureUV);
    glUniform1i(m_uniformTextureUV, 1);
    
    // 绘制全屏四边形
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    
    // 清理
    glDisableVertexAttribArray(m_attrPosition);
    glDisableVertexAttribArray(m_attrTexCoord);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glBindTexture(GL_TEXTURE_2D, 0);
    m_shaderProgram->release();

    // 备用模式也要统计延迟
    m_renderedFrames.fetch_add(1);
    if (m_currentFrame->capture_time_ms > 0 && m_renderedFrames.load() % 30 == 0)
    {
        auto now = std::chrono::steady_clock::now();
        int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
        int64_t latency = now_ms - m_currentFrame->capture_time_ms;
        qDebug() << "[VideoWidget" << m_channelId << "] 显示延迟 (Fallback):" << latency << "ms";
    }
}

// ============================================================
// 私有辅助函数
// ============================================================

bool VideoWidget::loadShaders()
{
    // 尝试多个可能的 shader 路径
    QStringList shaderPaths = {
        QCoreApplication::applicationDirPath() + "/assets/shaders/",
        QCoreApplication::applicationDirPath() + "/../assets/shaders/",
        "./assets/shaders/",
        "../assets/shaders/"
    };
    
    QString basePath;
    for (const auto& path : shaderPaths)
    {
        if (QFile::exists(path + "nv12_to_rgb.vert"))
        {
            basePath = path;
            break;
        }
    }
    
    if (basePath.isEmpty())
    {
        qCritical() << "[VideoWidget" << m_channelId << "] 找不到 shader 目录!";
        return false;
    }
    
    m_shaderProgram = new QOpenGLShaderProgram(this);
    
    // ===== 首先尝试 OES shader (Mali GPU 零拷贝模式) =====
    QString oesVert = basePath + "nv12_to_rgb.vert";
    QString oesFrag = basePath + "nv12_to_rgb.frag";
    
    qDebug() << "[VideoWidget" << m_channelId << "] 尝试加载 OES Shader:" << oesVert;
    
    bool oesSuccess = false;
    if (QFile::exists(oesVert) && QFile::exists(oesFrag))
    {
        if (m_shaderProgram->addShaderFromSourceFile(QOpenGLShader::Vertex, oesVert) &&
            m_shaderProgram->addShaderFromSourceFile(QOpenGLShader::Fragment, oesFrag) &&
            m_shaderProgram->link())
        {
            oesSuccess = true;
            m_useFallbackMode = false;
            qDebug() << "[VideoWidget" << m_channelId << "] OES Shader 加载成功 (零拷贝模式)";
        }
        else
        {
            qWarning() << "[VideoWidget" << m_channelId << "] OES Shader 编译/链接失败:" 
                       << m_shaderProgram->log();
            // 清理失败的 shader
            delete m_shaderProgram;
            m_shaderProgram = new QOpenGLShaderProgram(this);
        }
    }
    
    // ===== 如果 OES 失败，尝试备用 shader (桌面 OpenGL) =====
    if (!oesSuccess)
    {
        QString fallbackVert = basePath + "nv12_to_rgb_fallback.vert";
        QString fallbackFrag = basePath + "nv12_to_rgb_fallback.frag";
        
        qDebug() << "[VideoWidget" << m_channelId << "] 尝试备用 Shader:" << fallbackVert;
        
        if (!QFile::exists(fallbackVert) || !QFile::exists(fallbackFrag))
        {
            qCritical() << "[VideoWidget" << m_channelId << "] 找不到备用 shader 文件!";
            return false;
        }
        
        if (!m_shaderProgram->addShaderFromSourceFile(QOpenGLShader::Vertex, fallbackVert))
        {
            qCritical() << "[VideoWidget" << m_channelId << "] 备用顶点着色器编译失败:" 
                        << m_shaderProgram->log();
            return false;
        }
        
        if (!m_shaderProgram->addShaderFromSourceFile(QOpenGLShader::Fragment, fallbackFrag))
        {
            qCritical() << "[VideoWidget" << m_channelId << "] 备用片段着色器编译失败:" 
                        << m_shaderProgram->log();
            return false;
        }
        
        if (!m_shaderProgram->link())
        {
            qCritical() << "[VideoWidget" << m_channelId << "] 备用 Shader 链接失败:" 
                        << m_shaderProgram->log();
            return false;
        }
        
        m_useFallbackMode = true;
        qDebug() << "[VideoWidget" << m_channelId << "] 备用 Shader 加载成功 (桌面OpenGL模式)";
    }
    
    // 获取 attribute 位置 (两种模式通用)
    m_attrPosition = m_shaderProgram->attributeLocation("a_Position");
    m_attrTexCoord = m_shaderProgram->attributeLocation("a_TexCoord");
    
    // 获取 uniform 位置 (根据模式不同)
    if (m_useFallbackMode)
    {
        m_uniformTextureY = m_shaderProgram->uniformLocation("u_TextureY");
        m_uniformTextureUV = m_shaderProgram->uniformLocation("u_TextureUV");
        qDebug() << "[VideoWidget" << m_channelId << "] 备用 Shader 位置"
                 << "| a_Position:" << m_attrPosition
                 << "| a_TexCoord:" << m_attrTexCoord
                 << "| u_TextureY:" << m_uniformTextureY
                 << "| u_TextureUV:" << m_uniformTextureUV;
    }
    else
    {
        m_uniformTexture = m_shaderProgram->uniformLocation("u_Texture");
        qDebug() << "[VideoWidget" << m_channelId << "] OES Shader 位置"
                 << "| a_Position:" << m_attrPosition
                 << "| a_TexCoord:" << m_attrTexCoord
                 << "| u_Texture:" << m_uniformTexture;
    }
    
    return true;
}

void VideoWidget::initQuadVBO()
{
    // 全屏四边形顶点数据
    // 格式: [x, y, u, v] × 4 个顶点
    // 使用 TRIANGLE_STRIP 绘制顺序: 左下 → 右下 → 左上 → 右上
    // 注意: Y 轴翻转 (v 坐标从 1.0 到 0.0) 以匹配 OpenGL 纹理坐标系
    GLfloat quadVertices[] = {
        // Position (x, y)    // TexCoord (u, v)
        -1.0f, -1.0f,         0.0f, 1.0f,    // 左下
         1.0f, -1.0f,         1.0f, 1.0f,    // 右下
        -1.0f,  1.0f,         0.0f, 0.0f,    // 左上
         1.0f,  1.0f,         1.0f, 0.0f,    // 右上
    };
    
    glGenBuffers(1, &m_vbo);
    glBindBuffer(GL_ARRAY_BUFFER, m_vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(quadVertices), quadVertices, GL_STATIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    
    qDebug() << "[VideoWidget" << m_channelId << "] VBO 初始化完成";
}

bool VideoWidget::loadEGLExtensions()
{
    // 获取 eglCreateImageKHR 函数指针
    m_eglCreateImageKHR = reinterpret_cast<void*>(
        eglGetProcAddress("eglCreateImageKHR"));
    
    // 获取 eglDestroyImageKHR 函数指针
    m_eglDestroyImageKHR = reinterpret_cast<void*>(
        eglGetProcAddress("eglDestroyImageKHR"));
    
    // 获取 glEGLImageTargetTexture2DOES 函数指针
    m_glEGLImageTargetTexture2DOES = reinterpret_cast<void*>(
        eglGetProcAddress("glEGLImageTargetTexture2DOES"));
    
    if (!m_eglCreateImageKHR || !m_eglDestroyImageKHR || !m_glEGLImageTargetTexture2DOES)
    {
        qCritical() << "[VideoWidget" << m_channelId << "] EGL 扩展函数加载失败!"
                    << "eglCreateImageKHR:" << (m_eglCreateImageKHR ? "OK" : "FAIL")
                    << "eglDestroyImageKHR:" << (m_eglDestroyImageKHR ? "OK" : "FAIL")
                    << "glEGLImageTargetTexture2DOES:" << (m_glEGLImageTargetTexture2DOES ? "OK" : "FAIL");
        return false;
    }
    
    m_eglExtLoaded = true;
    qDebug() << "[VideoWidget" << m_channelId << "] EGL 扩展函数加载成功";
    return true;
}

void* VideoWidget::createEGLImage(const shared_ptr<VideoFrame>& frame)
{
    if (!frame || frame->dma_fd < 0)
    {
        return nullptr;
    }
    
    EGLDisplay display = eglGetCurrentDisplay();
    if (display == EGL_NO_DISPLAY)
    {
        qWarning() << "[VideoWidget" << m_channelId << "] 无法获取 EGL Display";
        return nullptr;
    }
    
    // ===== NV12 双平面 EGLImage 创建 =====
    // NV12 格式: Y 平面 (亮度) + UV 平面 (色度交织)
    // Y 平面大小 = hor_stride × ver_stride
    // UV 平面偏移 = Y 平面大小
    
    int yPlaneSize = frame->hor_stride * frame->ver_stride;
    
    EGLint attribs[] = {
        EGL_WIDTH,  frame->width,                       // 实际图像宽度
        EGL_HEIGHT, frame->height,                      // 实际图像高度
        EGL_LINUX_DRM_FOURCC_EXT, DRM_FORMAT_NV12,      // 像素格式: NV12
        
        // ===== PLANE 0: Y 平面 (亮度) =====
        EGL_DMA_BUF_PLANE0_FD_EXT,     frame->dma_fd,           // DMA-BUF fd
        EGL_DMA_BUF_PLANE0_OFFSET_EXT, 0,                       // Y 平面偏移 = 0
        EGL_DMA_BUF_PLANE0_PITCH_EXT,  frame->hor_stride,       // Y 平面行步长
        
        // ===== PLANE 1: UV 平面 (色度交织) =====
        EGL_DMA_BUF_PLANE1_FD_EXT,     frame->dma_fd,           // 同一个 fd
        EGL_DMA_BUF_PLANE1_OFFSET_EXT, yPlaneSize,              // UV 偏移 = Y 大小
        EGL_DMA_BUF_PLANE1_PITCH_EXT,  frame->hor_stride,       // UV 行步长
        
        EGL_NONE
    };
    
    auto createFunc = reinterpret_cast<PFNEGLCREATEIMAGEKHRPROC>(m_eglCreateImageKHR);
    EGLImageKHR image = createFunc(
        display,
        EGL_NO_CONTEXT,             // 不绑定特定上下文
        EGL_LINUX_DMA_BUF_EXT,      // 导入类型: DMA-BUF
        nullptr,                    // client buffer 必须为 NULL
        attribs
    );
    
    if (image == EGL_NO_IMAGE_KHR)
    {
        EGLint error = eglGetError();
        qWarning() << "[VideoWidget" << m_channelId << "] eglCreateImageKHR 失败:"
                   << QString("0x%1").arg(error, 0, 16)
                   << "fd:" << frame->dma_fd
                   << "size:" << frame->width << "x" << frame->height
                   << "stride:" << frame->hor_stride << "x" << frame->ver_stride;
        return nullptr;
    }
    
    return reinterpret_cast<void*>(image);
}

void VideoWidget::destroyEGLImage(void* image)
{
    if (image && m_eglDestroyImageKHR)
    {
        EGLDisplay display = eglGetCurrentDisplay();
        auto destroyFunc = reinterpret_cast<PFNEGLDESTROYIMAGEKHRPROC>(m_eglDestroyImageKHR);
        destroyFunc(display, reinterpret_cast<EGLImageKHR>(image));
    }
}

// ============================================================
// Stage 5: 检测框叠加绘制
// ============================================================

void VideoWidget::updateCachedResults()
{
    if (!m_currentFrame)
    {
        return;
    }

    // 检查当前帧是否已完成推理
    if (m_currentFrame->is_inferred.load())
    {
        // 当前帧有推理结果 → 更新缓存
        lock_guard<mutex> lock(m_currentFrame->result_mutex);
        m_cachedResults = m_currentFrame->detect_results;
        m_cachedFrameWidth = m_currentFrame->width;
        m_cachedFrameHeight = m_currentFrame->height;
    }
    // 否则: 保持上一帧的 m_cachedResults 不变 (延迟复用策略)
    // 这样即使推理速度跟不上渲染速度，画面上仍然会显示上一次的检测框
}

void VideoWidget::drawDetectResults()
{
    // 如果没有缓存的检测结果，无需绘制
    if (m_cachedResults.empty() || m_cachedFrameWidth <= 0 || m_cachedFrameHeight <= 0)
    {
        return;
    }

    // 获取控件的实际尺寸
    int widgetW = width();
    int widgetH = height();

    // 计算视频帧到控件的缩放比
    // 视频帧按等比缩放填满控件 (此处简化为拉伸填满)
    float scaleX = static_cast<float>(widgetW) / m_cachedFrameWidth;
    float scaleY = static_cast<float>(widgetH) / m_cachedFrameHeight;

    // ===== 使用 QPainter 在 QOpenGLWidget 上叠加绘制 =====
    // 注意: 在 paintGL 中使用 QPainter 时，必须先结束 OpenGL 绘制
    //       QPainter 会自动保存和恢复 OpenGL 状态
    QPainter painter(this);
    painter.setRenderHint(QPainter::Antialiasing, true);
    painter.setRenderHint(QPainter::TextAntialiasing, true);

    // 设置字体
    QFont font("Arial", 12, QFont::Bold);
    painter.setFont(font);
    QFontMetrics fm(font);

    for (const auto& det : m_cachedResults)
    {
        // 坐标映射: 原始分辨率 → 控件坐标
        int rx = static_cast<int>(det.x * scaleX);
        int ry = static_cast<int>(det.y * scaleY);
        int rw = static_cast<int>(det.w * scaleX);
        int rh = static_cast<int>(det.h * scaleY);

        // 根据类别选择颜色
        QColor boxColor = getColorForClass(det.class_id);

        // --- Layer 2a: 绘制检测框 ---
        QPen pen(boxColor, 2);  // 2 像素宽的边框
        painter.setPen(pen);
        painter.setBrush(Qt::NoBrush);
        painter.drawRect(rx, ry, rw, rh);

        // --- Layer 2b: 绘制标签背景 + 文字 ---
        QString labelText = QString("%1 %2%")
            .arg(QString::fromStdString(det.label))
            .arg(static_cast<int>(det.confidence * 100));

        // 计算文本尺寸
        QRect textRect = fm.boundingRect(labelText);
        int textW = textRect.width() + 8;   // 左右各 4px 内边距
        int textH = textRect.height() + 4;  // 上下各 2px 内边距

        // 标签位置: 检测框上方 (如果超出画面则移到框内)
        int labelX = rx;
        int labelY = ry - textH;
        if (labelY < 0)
        {
            labelY = ry;   // 移到框内顶部
        }

        // 绘制半透明背景矩形
        QColor bgColor = boxColor;
        bgColor.setAlpha(160);
        painter.setPen(Qt::NoPen);
        painter.setBrush(bgColor);
        painter.drawRect(labelX, labelY, textW, textH);

        // 绘制白色文字
        painter.setPen(Qt::white);
        painter.drawText(labelX + 4, labelY + textH - 4, labelText);
    }

    // 绘制左上角统计信息 (可选)
    {
        QString infoText = QString("CH%1 | Detect: %2")
            .arg(m_channelId)
            .arg(m_cachedResults.size());
        
        // 半透明背景
        QRect infoRect = fm.boundingRect(infoText);
        int infoW = infoRect.width() + 12;
        int infoH = infoRect.height() + 8;
        
        painter.setPen(Qt::NoPen);
        painter.setBrush(QColor(0, 0, 0, 128));
        painter.drawRect(4, 4, infoW, infoH);
        
        painter.setPen(QColor(0, 255, 0));  // 绿色文字
        painter.drawText(10, 4 + infoH - 6, infoText);
    }

    painter.end();
    
    m_overlayFrames.fetch_add(1);
}

QColor VideoWidget::getColorForClass(int classId)
{
    // 预定义一组高对比度颜色 (循环使用)
    static const QColor colors[] = {
        QColor(255,  50,  50),   // 红色 (person 等)
        QColor( 50, 255,  50),   // 绿色
        QColor( 50,  50, 255),   // 蓝色
        QColor(255, 255,  50),   // 黄色
        QColor(255,  50, 255),   // 紫色
        QColor( 50, 255, 255),   // 青色
        QColor(255, 165,   0),   // 橙色
        QColor(255, 192, 203),   // 粉色
        QColor(  0, 128, 128),   // 蓝绿色
        QColor(128,   0, 128),   // 深紫色
    };
    static const int numColors = sizeof(colors) / sizeof(colors[0]);
    
    return colors[classId % numColors];
}
