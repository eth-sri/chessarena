in vec2 uv;
uniform sampler2D colour, surface;
out vec4 result;

void main() {
    vec2 pixel = 2.0/vec2(textureSize(colour,0));
    vec4 here = texture(surface,uv);
    vec3 c = texture(colour,uv).rgb;
    if (here.a == 0.0) {
        result = vec4(mix(vec3(0.06,0.07,0.12),vec3(0.44,0.49,0.6),uv.y),1);
        return;
    }
#ifdef INK
    const vec2 offsets[4] = vec2[4](vec2(1,0),vec2(-1,0),vec2(0,1),vec2(0,-1));
    // Silhouettes and creases come solely from visible normals and depth.
    float line = 0.0;
    for (int j=0; j<4; ++j) {
        vec2 center = uv + (vec2(j&1,j>>1)-0.5)*0.5*pixel;
        vec4 sampleN = texture(surface,center);
        float outline = 0.0;
        for (int i=0; i<4; ++i) {
            vec4 other = texture(surface,center + pixel*offsets[i]*0.5);
            float delta = (sampleN.a-other.a)/max(sampleN.a,0.001);
            float crease = 1.0 - smoothstep(0.10,0.58,dot(sampleN.rgb,other.rgb));
            outline = max(outline,max(0.58*crease, smoothstep(0.005,0.024,delta)));
        }
        line += outline*0.25;
    }
    c = mix(c,vec3(0.054,0.042,0.110),0.95*line);
    c = mix(vec3(dot(c,vec3(0.24,0.66,0.10))),c,1.16);
    c = c*0.975 + vec3(0.039,0.021,0.015);
#else
    // Local occlusion with a depth cutoff to avoid halos around raised arms.
    float occlusion = 0.0;
    vec3 bloom = vec3(0);
    for (int i=0; i<12; ++i) {
        float a = float(i) * 2.39996;
        float distancePx = (1.0+float(i)*0.8) * clamp(0.001/pixel.y,0.65,1.6);
        vec2 nearUV = uv + pixel * vec2(cos(a),sin(a)) * distancePx;
        float dz = (here.a-texture(surface,nearUV).a)/here.a;
        occlusion += smoothstep(0.001,0.006,dz) * (1.0-smoothstep(0.02,0.09,dz));
        bloom += max(texture(colour,nearUV).rgb-0.78,0.0);
    }
    c *= 1.0 - 0.46 * occlusion/12.0;
    c += 0.19 * bloom/12.0;
    c *= 1.03 - 0.26 * dot(uv-0.5,uv-0.5);
#endif
    result = vec4(c,1);
}
