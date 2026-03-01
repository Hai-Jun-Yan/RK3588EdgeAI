/**
 * nv12_to_rgb_fallback.vert - 桌面 OpenGL 备用顶点着色器
 *
 * GLSL 1.40 (OpenGL 3.1) 版本
 */

#version 140

in vec2 a_Position;
in vec2 a_TexCoord;

out vec2 v_TexCoord;

void main()
{
    gl_Position = vec4(a_Position, 0.0, 1.0);
    v_TexCoord = a_TexCoord;
}
