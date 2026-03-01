/**
 * nv12_to_rgb_fallback.frag - 桌面 OpenGL 备用片段着色器
 *
 * 当 GL_OES_EGL_image_external 不可用时使用此着色器
 * 手动实现 NV12 (YUV420SP) 到 RGB 的转换
 *
 * 注意: 此方法需要将 Y 和 UV 平面分别绑定到两个纹理
 * 不是真正的零拷贝，但可以在桌面 OpenGL 上工作
 */

#version 140

uniform sampler2D u_TextureY;    // Y 平面 (亮度)
uniform sampler2D u_TextureUV;   // UV 平面 (交错的色度)
uniform vec2 u_Resolution;       // 视频分辨率

in vec2 v_TexCoord;
out vec4 fragColor;

void main()
{
    // 采样 Y 分量 (范围 0-1，对应 16-235 需要缩放)
    float y = texture(u_TextureY, v_TexCoord).r;
    
    // 采样 UV 分量 (NV12 格式: UV 交错存储)
    vec2 uv = texture(u_TextureUV, v_TexCoord).rg;
    
    // 转换到 -0.5 ~ 0.5 范围
    float u = uv.r - 0.5;
    float v = uv.g - 0.5;
    
    // BT.601 YUV 到 RGB 转换矩阵
    // R = Y + 1.402 * V
    // G = Y - 0.344 * U - 0.714 * V
    // B = Y + 1.772 * U
    float r = y + 1.402 * v;
    float g = y - 0.344 * u - 0.714 * v;
    float b = y + 1.772 * u;
    
    fragColor = vec4(clamp(r, 0.0, 1.0), 
                     clamp(g, 0.0, 1.0), 
                     clamp(b, 0.0, 1.0), 
                     1.0);
}
