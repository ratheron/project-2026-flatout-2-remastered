#include "bump.hlsli"
// Bumps on the lightmapped ground. The lightmap already holds colour x light, with the sun's shadows as a mask in its alpha (1 = sun,
// 0 = shade). So the bumps only scale it: (ambient + sun N'.L) / (ambient + sun N.L); in the shade the sun part is gone
// and only the sky is left, brightest halfway between the sun and straight up.
float4 wvp[4] : register(c0); float4 eye : register(c8); float4 sun : register(c20); float4 spec : register(c22);
struct V { float4 pos : POSITION; float2 lm : TEXCOORD0; float2 uv : TEXCOORD1; float3 p : TEXCOORD2; float3 n : TEXCOORD3; float3 l : TEXCOORD4; float3 s : TEXCOORD5; };
#if HAS_NORMAL
V vs_main(float4 p : POSITION, float3 n : NORMAL, float2 lm : TEXCOORD0, float2 uv : TEXCOORD1) {
#else
V vs_main(float4 p : POSITION, float2 lm : TEXCOORD0, float2 uv : TEXCOORD1) { float3 n = float3(0, 1, 0);
#endif
    V o; o.pos = float4(dot(p, wvp[0]), dot(p, wvp[1]), dot(p, wvp[2]), dot(p, wvp[3])); o.lm = lm; o.uv = uv; o.p = p.xyz - eye.xyz; o.n = n; o.l = sun.xyz; o.s = spec.xyz; return o; }
sampler sLight : register(s0); sampler sDetail : register(s1);
static const float AMBIENT = 0.40;
float4 ps_main(V i) : COLOR {
    float4 l = tex2D(sLight, i.lm), d = tex2D(sDetail, i.uv);
#if HAS_NORMAL
    float3 n = normalize(i.n);
#else
    float3 n = normalize(cross(ddx(i.p), ddy(i.p))); n *= n.y < 0 ? -1 : 1;
#endif
    float3 nb = bumped(sDetail, i.uv, d.a, i.p, n, RANGE), L = i.l;
#if HAS_NORMAL
    // earth or asphalt: only the lightmap knows, the detail pictures are grey (measured (r-b)/r: earth .39-.55, asphalt 0-.16). Asphalt gets half the relief and little shine
    float earth = saturate(((l.r - l.b) / max(l.r, .02) - .18) * 5); nb = normalize(lerp(n, nb, lerp(.5, 1, earth)));
#endif
    float3 S = normalize(L + float3(0, 1, 0)); float sky = (1.0 + dot(nb, S)) / (1.0 + dot(n, S)), ratio = (AMBIENT * sky + l.a * saturate(dot(nb, L))) / (AMBIENT + l.a * saturate(dot(n, L)));
    float3 c = l.rgb * d.rgb * ratio * 1.07; float gloss = 1;                        // alpha written as the original shaders do
#if HAS_NORMAL
    // the alpha used to be the gloss mask; now it follows from the brightness of the picture
    float lum = dot(d.rgb, float3(.3, .59, .11)); gloss = .6 * lum * lum * lerp(.45, .5, earth);
    c *= lerp(1.035, .907, earth);                      // measured: mean brightness of the road as before
    float g = saturate(dot(nb, normalize(normalize(-i.p) + L))); g *= g; g *= g; g *= g; c += i.s * g * gloss * l.a * (dot(nb, L) > 0);      // power 8 as the original
#endif
    return float4(c, l.a * gloss);
}
