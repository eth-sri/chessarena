layout(location=0) in vec3 point;
layout(location=1) in vec3 normal;
layout(location=2) in vec2 uv;
layout(location=3) in float index;
uniform sampler2D poses;
uniform mat4 matrix;
out vec3 world;
out vec3 N;
out vec2 st;
flat out vec3 paint;
flat out vec4 material;

void main() {
    int i = int(index);
    mat3x4 pose = mat3x4(texelFetch(poses, ivec2(0,i), 0),
                         texelFetch(poses, ivec2(1,i), 0),
                         texelFetch(poses, ivec2(2,i), 0));
    vec4 colour = texelFetch(poses, ivec2(3,i), 0);
    material = texelFetch(poses, ivec2(4,i), 0);
    world = vec4(point, 1.0) * pose;
    N = vec4(normal, 0.0) * pose;
    st = uv;
    paint = colour.rgb;
    gl_Position = colour.a > 0.0 ? matrix * vec4(world, 1.0) : vec4(2,2,2,1);
}
