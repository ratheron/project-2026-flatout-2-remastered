// Relief for the two pictures all cars share: interior.dds (pro_default_dynamic.sha) and common.dds (pro_dynamic_specular.sha, compiled with SPEC).
// Many other things of the game are drawn with the same two files (cones, signs, barrels, lamp posts, tyres, damaged windows). For them every value is computed
// as before; only a picture whose smallest mip level is magenta carries a height. Then the paint colour alone is multiplied by "light on the bent normal /
// light on the plain normal"; the highlight and the gloss never see the bent normal.
// interior.dds: height in the alpha of all levels (the picture had no alpha before), the drawn alpha is 1 as before.
// common.dds: the alpha is the gloss. The height lies in the level of 1024 only, the gloss is read past it from the others. A lower texture quality of
// the game skips the largest levels of the file: the place of the smallest level tells how many are gone. Without the level of 1024 there is no relief.
float4 wvp[4] : register(c0); float4 world[3] : register(c4); float4 eye : register(c8); float4 sh[3] : register(c17); float4 toSun : register(c20); float4 spec : register(c22);
struct V { float4 pos : POSITION; float2 uv : TEXCOORD0; float3 n : TEXCOORD1; float3 amb : TEXCOORD2; float3 p : TEXCOORD3; float3 s0 : TEXCOORD4; float3 s1 : TEXCOORD5; float3 s2 : TEXCOORD6;
#ifdef SPEC
    float3 hi : TEXCOORD7;
#endif
};
V vs_main(float4 p : POSITION, float3 n : NORMAL, float2 uv : TEXCOORD0) {
    V o; o.pos = float4(dot(p, wvp[0]), dot(p, wvp[1]), dot(p, wvp[2]), dot(p, wvp[3])); o.uv = uv;
    float3 N = float3(dot(n, world[0].xyz), dot(n, world[1].xyz), dot(n, world[2].xyz)), w = float3(dot(p, world[0]), dot(p, world[1]), dot(p, world[2]));
    float4 q = float4(N, 1); o.amb = saturate(sqrt(abs(float3(dot(q, sh[0]), dot(q, sh[1]), dot(q, sh[2]))))); o.n = N; o.p = w - eye.xyz; o.s0 = sh[0].xyz; o.s1 = sh[1].xyz; o.s2 = sh[2].xyz;
#ifdef SPEC
    float d = dot(N, normalize(normalize(eye.xyz - w) + toSun.xyz)); d *= d >= 0 && dot(N, toSun.xyz) >= 0; d *= d; d *= d; d *= d; o.hi = saturate(spec.xyz * d);
#endif
    return o; }
sampler sTex : register(s0); samplerCUBE sSun : register(s1); float4 c1 : register(c1); float4 sun : register(c2);
static const float3 LUM = float3(.3, .59, .11); static const float RANGE = .012;                      // metres over the whole alpha
float marked(float level) { float4 m = tex2Dlod(sTex, float4(.5, .5, 0, level)); return m.r + m.b - 2 * m.g > 1.4; }
float4 ps_main(V i) : COLOR {
    float2 uv = i.uv; float4 t = tex2D(sTex, uv); float k = texCUBE(sSun, i.n).a, f = 1; float4 b1 = clamp(c1, -1, 1);       // version 1.1 holds its constants within -1 to 1: the 1.227 of the game counts as 1
    float3 amb = saturate(i.amb), L = saturate(saturate((k * clamp(sun.rgb, -1, 1) + amb) * .5 * b1.rgb) * b1.a);
    float2 ux = ddx(uv), uy = ddy(uv); float3 px = ddx(i.p), py = ddy(i.p);
    if (marked(15) > 0) {
        float lx = length(ux), ly = length(uy), fp = max(max(lx, ly), 1e-7), lod = log2(fp * 2048), gone = marked(10) + marked(9);      // lod: levels of the whole picture of 2048, gone: how many of them the game left out
        if (lod > 8) t.rgb = tex2Dlod(sTex, float4(uv, 0, min(lod, 9) - gone)).rgb;                             // far away the mark itself must not be seen
#ifdef SPEC
        float s = max(1. / 1024, .5 * fp); float4 z = float4(uv, 0, max(1 - gone, 0)), sx = float4(s, 0, 0, 0), sy = float4(0, s, 0, 0);
        float2 g = float2(tex2Dlod(sTex, z + sx).a - tex2Dlod(sTex, z - sx).a, tex2Dlod(sTex, z + sy).a - tex2Dlod(sTex, z - sy).a) * (gone < 2);
        if (gone < 2) {                                                                                  // gloss: the level of 2048 through four places of the pixel, from the level of 512 on as it is
            float l = max(log2(max(min(lx, ly), fp * .25) * 2048), 0); float2 a = ux * .125 + uy * .375, b = ux * .375 - uy * .125;
            float4 u = float4(uv + a, uv - a), v = float4(uv + b, uv - b); float c = max(l, 2) - gone;
            float low = (tex2Dlod(sTex, float4(u.xy, 0, c)).a + tex2Dlod(sTex, float4(u.zw, 0, c)).a + tex2Dlod(sTex, float4(v.xy, 0, c)).a + tex2Dlod(sTex, float4(v.zw, 0, c)).a) * .25;
            float high = (tex2Dlod(sTex, float4(u.xy, 0, 0)).a + tex2Dlod(sTex, float4(u.zw, 0, 0)).a + tex2Dlod(sTex, float4(v.xy, 0, 0)).a + tex2Dlod(sTex, float4(v.zw, 0, 0)).a) * .25;
            t.a = gone > 0 ? low : lerp(high, low, saturate(l - 1)); }
#else
        float s = max(1. / 2048, .5 * fp); float2 sx = float2(s, 0), sy = float2(0, s);
        float2 g = float2(tex2Dgrad(sTex, uv + sx, ux, uy).a - tex2Dgrad(sTex, uv - sx, ux, uy).a, tex2Dgrad(sTex, uv + sy, ux, uy).a - tex2Dgrad(sTex, uv - sy, ux, uy).a); t.a = 1;
#endif
        g *= RANGE / (2 * s) * saturate(3 - lod);                                                        // slope of the height on the surface, from the screen derivatives of place and picture coordinate, as in car.hlsl
        float3 n = normalize(i.n), r1 = cross(py, n), r2 = cross(n, px); float det = dot(px, r1);
        float3 up = (r1 * dot(g, ux) + r2 * dot(g, uy)) * (det < 0 ? -1 : 1) / max(abs(det), 1e-12); up *= STEEP / sqrt(STEEP * STEEP + dot(up, up));
        float3 nb = normalize(n - up), amb2 = sqrt(max(amb * amb - float3(dot(up, i.s0), dot(up, i.s1), dot(up, i.s2)), .01));
        float kb = texCUBElod(sSun, float4(nb, 0)).a, k0 = texCUBElod(sSun, float4(n, 0)).a;
        if (dot(up, up) > 0) f = 1 + clamp(dot((kb - k0) * sun.rgb + amb2 - amb, LUM) / max(dot(k0 * sun.rgb + amb, LUM), .01) * FORCE, -.6, .7); }
    float3 c = saturate(2 * t.rgb * L * f);
#ifdef SPEC
    c = saturate(t.a * i.hi + c);
#endif
    return float4(c, t.a);
}
