/**
 * nv12_to_rgb.frag - 片段着色器 (OES External 纹理)
 * 
 * Stage 3: EGL 零拷贝渲染
 * 使用 GL_OES_EGL_image_external 扩展直接采样 EGLImage (NV12 格式)
 * GPU 硬件会自动完成 YUV → RGB 的颜色空间转换，CPU 不参与任何像素搬运
 * 
 * 关键点:
 *   - 必须声明 #extension GL_OES_EGL_image_external : require
 *   - 使用 samplerExternalOES 而不是 sampler2D
 *   - 纹理目标为 GL_TEXTURE_EXTERNAL_OES 而不是 GL_TEXTURE_2D
 */

#extension GL_OES_EGL_image_external : require

precision mediump float;

uniform samplerExternalOES u_Texture;   // OES 外部纹理 (由 EGLImage 导入)

varying vec2 v_TexCoord;                // 从顶点着色器传入的纹理坐标

void main()
{
    // GPU 硬件自动将 NV12 (YUV420SP) 转换为 RGB
    gl_FragColor = texture2D(u_Texture, v_TexCoord);
}
