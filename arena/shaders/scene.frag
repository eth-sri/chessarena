in vec3 world, N;
in vec2 st;
flat in vec3 paint;
flat in vec4 material;
uniform sampler2D interior, wood, fabric;
uniform sampler2DShadow shadows;
uniform mat4 lightMatrix;
uniform vec3 camera, keyDir, key, rimDir, rim, ambient;
uniform float radius;
uniform bool sunset;
layout(location=0) out vec4 colour;
layout(location=1) out vec4 surface;

float shadow(vec3 normal) {
    vec3 p = (lightMatrix * vec4(world + normal * (0.0011 * radius), 1)).xyz * 0.5 + 0.5;
    if (max(abs(p.x-0.5), abs(p.y-0.5)) >= 0.495) return 1.0;
    p.z -= 0.00024;
    // The two rigs cover different physical areas. Keep the filter in
    // world units so a finer depth map still gives a soft edge.
#ifdef INK
    const int taps = 12;
    const float spread = 0.0026;
#else
    const int taps = 24;
    const float spread = 0.004;
#endif
    float light = texture(shadows, p);
    for (int i=0; i<taps; ++i) {
        float a = float(i) * 2.39996;
        vec2 offset = vec2(cos(a),sin(a)) * sqrt((float(i)+0.5)/float(taps));
        light += texture(shadows, p + vec3((spread/(2.0*radius))*offset, 0));
    }
    return light / float(taps+1);

}

float sheen(vec3 n, vec3 v, vec3 l, float roughness) {
    float h = max(dot(n,normalize(v+l)),0.0);
    float r2 = roughness*roughness;
    float spec = r2 / (1.0 - h*h*(1.0-r2));
    return spec * spec;
}

void main() {
    // The squares sit just 50 micrometres above the wood. The wrist's short
    // near plane makes those depths indistinguishable from the high cameras.
    // Store d / (d + 1 metre) using 1/d from the projection, keeping both
    // the original clipping planes and the linear depth used for outlines.
    gl_FragDepth = 1.0 / (1.0 + gl_FragCoord.w);
    vec3 n = normalize(N);
    vec3 v = normalize(camera-world);
    surface = vec4(n, 1.0/gl_FragCoord.w);
    int finish = int(material.x);
    // The interior atlas already contains indirect lighting baked for each venue.
    if (finish == 1) {
        vec3 room = texture(interior, st).rgb * (paint/0.73);
#ifdef INK
        room = floor(room * 10.0 + 0.5) * 0.1 + vec3(0.045,0.035,0.060);
#endif
        colour = vec4(room,1);
        return;
    }
    vec3 base = paint;
    vec2 coord = (world.xy + world.z * vec2(0.87, 0.74)) / radius;
    if (finish == 2) base *= texture(wood, coord*vec2(0.8,1.6)).rgb;
    if (finish == 3) base *= texture(fabric, coord*material.zw).rgb;
    if (finish == 4) {
        colour = vec4(base*1.35 + 0.1,1);
        return;
    }
    float lit = shadow(n);
    if (sunset) {
        // Broad bands cast by the window, projected along the key direction.
        vec2 ground = (world.xy-world.z*keyDir.xy/keyDir.z)/radius;
        float rail = abs(fract(dot(ground,vec2(1.8,-1.1))+0.5)-0.5);
        lit *= mix(0.53,1.0,smoothstep(0.015,0.115,rail));
    }
    float k = dot(n,keyDir);
    float r = max(dot(n,rimDir),0.0);
    float edge = 1.0 - clamp(dot(n,v),0.0,1.0);
    float spec = material.y;
#ifdef INK
    float band = 0.4 + 0.6*k;
    vec3 tint = 0.52 + ambient + key*0.28;
    vec3 shade = base * tint * vec3(0.54,0.54,0.72) + vec3(0.026,0.014,0.046);
    vec3 c = mix(shade, base*tint*0.81, smoothstep(0.30,0.34,band));
    c = mix(c, base*tint, smoothstep(0.70,0.74,band));
    c = mix(shade, c, lit);
    c += rim * step(0.5,r) * smoothstep(0.70,0.83,edge) * 0.45;
    c += key * spec * 0.92 * step(0.30,sheen(n,v,keyDir,0.18)) * lit;
    // Screen print dots stay faint and confined to the shaded band.
    vec2 q = mat2(0.866,-0.5,0.5,0.866)*gl_FragCoord.xy;
    c *= 1.0 - 0.10 * step(band*lit,0.32) * smoothstep(0.7,1.7,cos(q.x*1.45)+cos(q.y*1.45));
    colour = vec4(c,1);
#else
    vec3 albedo = pow(base,vec3(2.2));
    vec3 sky = ambient * (0.65 + 0.32*n.z);
    vec3 bounce = vec3(0.11,0.065,0.041) * (1.0-n.z);
    vec3 sun = key * lit * max(k,0.0);
    vec3 c = albedo * (sky + bounce + sun*1.26 + rim*r + 0.12*max(dot(n,v),0.0));
    float rough = mix(0.26,0.095,smoothstep(0.04,0.58,spec));
    vec3 reflection = sun * sheen(n,v,keyDir,rough) + rim * r * sheen(n,v,rimDir,rough*1.6);
    vec3 f0 = finish == 5 ? base : vec3(1.0);
    c += f0 * spec * (reflection*1.65 + rim * pow(edge,3.0) * (r+0.11));
    // Soft shoulder leaves headroom for warm highlights on ivory and metal.
    vec3 excess = max(c-0.68,0.0);
    c = min(c,0.68) + 0.32 * (1.0-exp(-excess/0.32));
    colour = vec4(pow(c,vec3(1.0/2.2)),1);
#endif
}
