#include "relief.hlsli"
// Relief on the lightmapped ground. The lightmap already holds colour x light, with the sun's shadows as a mask in its alpha (1 = sun,
// 0 = shade). So the relief only scales it: (ambient + sun N'.L) / (ambient + sun N.L); in the shade the sun part is gone
// and only the sky is left, brightest halfway between the sun and straight up.
float4 wvp[4] : register(c0); float4 eye : register(c8); float4 sun : register(c20); float4 spec : register(c22);
struct V { float4 pos : POSITION; float2 lm : TEXCOORD0; float2 uv : TEXCOORD1; float3 p : TEXCOORD2; float3 n : TEXCOORD3; float3 l : TEXCOORD4; float3 s : TEXCOORD5; float k : TEXCOORD6; float3 q : TEXCOORD7; };
#if HAS_NORMAL
float4 look : register(c9);
#define SHIFT - 5 * look.xyz
V vs_main(float4 p : POSITION, float3 n : NORMAL, float2 lm : TEXCOORD0, float2 uv : TEXCOORD1) {
#else
#define SHIFT
V vs_main(float4 p : POSITION, float2 lm : TEXCOORD0, float2 uv : TEXCOORD1) { float3 n = float3(0, 1, 0);
#endif
    V o; o.pos = float4(dot(p, wvp[0]), dot(p, wvp[1]), dot(p, wvp[2]), dot(p, wvp[3])); o.lm = lm; o.uv = uv; o.p = p.xyz - eye.xyz; o.n = n; o.l = sun.xyz; o.s = spec.xyz;
    o.q = -o.p SHIFT; float3 h = normalize(normalize(o.q) + sun.xyz); float k = saturate(dot(n, h)) * (dot(n, sun.xyz) >= 0); k *= k; k *= k; o.k = k * k; return o; }        // highlight per vertex as the original has it, every point moved 5 m along the view (c9): on large triangles and near the camera it lies elsewhere than the exact one
sampler sLight : register(s0); sampler sDetail : register(s1);
static const float AMBIENT = 0.40;
#ifndef ROCKL
#define ROCKL .99
#endif
#ifndef MOST
#define GRAIN 0.6
#define LUMP 1.1
#ifndef EVEN
#define EVEN 1.01
#endif
#ifndef EVENH
#define EVENH 1.015
#endif
#define MOST 1.0
#define GLINT 0.85
#ifndef KEEP
#define KEEP 0.80
#endif
#define CRACK 2.0
#define DARK 0.07
#endif
float4 ps_main(V i) : COLOR {
    float4 l = tex2D(sLight, i.lm), d = tex2D(sDetail, i.uv);
#if HAS_NORMAL
    float3 n = normalize(i.n);
#else
    float3 n = normalize(cross(ddx(i.p), ddy(i.p))); n *= n.y < 0 ? -1 : 1;
#endif
    Surf s = surf(i.p, i.uv, n); float code = tex2Dlod(sDetail, float4(0, 0, 0, 14)).a, old = abs(code - .5) < .045; float3 nb, L = i.l; float2 g;
#if HAS_NORMAL
    float own = code > .75;                                      // the alpha is the gloss: relief from the brightness, steps as wide as the pixel, so the slope does not depend on the distance
    float e = exp2(max(s.lod, 0)) / BASE, E = 4 * e, m = lum(tex2Dbias(sDetail, float4(i.uv, 0, 3)).rgb), calm = own * (code < .83), k3 = calm ? 10 : (15 - 15 * code) * CRACK;        // m: brightness around; what is clearly darker is a crack and counts more
#define UP(x) (lum(x) - m + k3 * min(lum(x) - m + DARK, 0))
    float2 a1 = float2(UP(tex2D(sDetail, i.uv + float2(e, 0)).rgb) - UP(tex2D(sDetail, i.uv - float2(e, 0)).rgb), UP(tex2D(sDetail, i.uv + float2(0, e)).rgb) - UP(tex2D(sDetail, i.uv - float2(0, e)).rgb));
    float2 a2 = float2(UP(tex2Dbias(sDetail, float4(i.uv + float2(E, 0), 0, 2)).rgb) - UP(tex2Dbias(sDetail, float4(i.uv - float2(E, 0), 0, 2)).rgb), UP(tex2Dbias(sDetail, float4(i.uv + float2(0, E), 0, 2)).rgb) - UP(tex2Dbias(sDetail, float4(i.uv - float2(0, E), 0, 2)).rgb));
    g = own ? (GRAIN * a1 + LUMP * a2) * (calm ? .45 : 1) * s.m : grad(sDetail, i.uv, d.a, 1.0 / BASE) * RANGE; nb = bend(n, slope(s, g), own ? MOST : 1.3);
    // earth or asphalt: only the lightmap knows, the detail pictures are grey (measured (r-b)/r: earth .39-.55, asphalt 0-.16). Asphalt gets half the relief and little shine
    float earth = saturate(((l.r - l.b) / max(l.r, .02) - .18) * 5); if (!own) nb = normalize(lerp(n, nb, lerp(.5, 1, earth)));
#else
    float own = !old; float2 rl = own_range(code); float R = own ? rl.x : RANGE;
    g = grad(sDetail, i.uv, d.a, 1.0 / BASE) * R * (own ? saturate(3.5 - s.lod) : 1) + own * broad(sDetail, i.uv, s.lod) * R * 8;
    if (code > .97) { g = from_light(sDetail, i.uv, s); rl.y = ROCKL; } nb = bend(n, slope(s, g), 1.3);
#endif
#if HAS_NORMAL
    float even = own ? EVEN : 1.07;
#else
    float even = own ? EVENH * rl.y : 1.07;
#endif
    float3 S = normalize(L + float3(0, 1, 0)); float sky = (1.0 + dot(nb, S)) / (1.0 + dot(n, S)), steep = own * (1 - HAS_NORMAL) * saturate(5 * (.92 - n.y)), wr = .25 * steep;       // mountain sides: softer, as on prelit rock; flat ground as it was
    float ratio = (AMBIENT * sky + l.a * saturate((dot(nb, L) + wr) / (1 + wr))) / (AMBIENT + l.a * saturate((dot(n, L) + wr) / (1 + wr))); ratio = ratio > 1 ? 1 + (ratio - 1) / (1 + 1.5 * steep * (ratio - 1)) : 1 - (1 - ratio) / (1 + 1.1 * steep * (1 - ratio));        // both sides softened on steep ground, else the lee side of a bump turns black
    float3 c = l.rgb * d.rgb * ratio * even; float gloss = 1;                        // alpha written as the original shaders do
#if HAS_NORMAL
    // forest: the alpha used to be the gloss mask; now it follows from the brightness of the picture. Elsewhere the gloss is still there and stays
    float lu = lum(d.rgb); gloss = own ? d.a : .6 * lu * lu * lerp(.45, .5, earth);
    c *= own ? 1 : lerp(1.035, .907, earth);                      // measured: mean brightness of the road as before
    float3 hv = normalize(normalize(own ? i.q : -i.p) + L); float k = saturate(dot(normalize(lerp(nb, n, .85 * calm)), hv)); k *= k; k *= k; k *= k; float flat_ = saturate(dot(n, hv)); flat_ *= flat_; flat_ *= flat_; flat_ *= flat_;
    k *= (dot(nb, L) > 0) * (own ? lerp(GLINT, 1, calm) : 1); k = own ? max(0, k + i.k - flat_ * lerp(KEEP, 1, calm)) : k; c += i.s * k * gloss * l.a;      // power 8 as the original
#endif
    return float4(c, l.a * gloss);
}
