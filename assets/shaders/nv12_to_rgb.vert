/**
 * nv12_to_rgb.vert - 顶点着色器
 * 
 * Stage 3: EGL 零拷贝渲染
 * 用于将全屏四边形 (Fullscreen Quad) 的顶点和纹理坐标传递给片段着色器
 * 
 * 输入:
 *   a_Position  - 顶点坐标 (NDC 空间, -1.0 ~ 1.0)
 *   a_TexCoord  - 纹理坐标 (0.0 ~ 1.0)
 * 输出:
 *   v_TexCoord  - 传递给片段着色器的纹理坐标
 */

attribute vec4 a_Position;      // 顶点位置
attribute vec2 a_TexCoord;      // 纹理坐标

varying vec2 v_TexCoord;        // 传递给片段着色器

void main()
{
    gl_Position = a_Position;
    v_TexCoord = a_TexCoord;
}
