#include "bump.hlsli"
// Bumps on prelit things (rocks, tree trunks): texture x vertex colour x 2. The vertices hold no normals, so the face normal comes from
// the screen derivatives. Only a ratio against the plain face: the baked light stays as it is on average.
float4 wvp[4] : register(c0); float4 eye : register(c8); float4 sun : register(c20);
struct V { float4 pos : POSITION; float4 c : COLOR0; float2 uv : TEXCOORD0; float3 p : TEXCOORD1; float3 l : TEXCOORD2; };
V vs_main(float4 p : POSITION, float4 c : COLOR0, float2 uv : TEXCOORD0) {
    V o; o.pos = float4(dot(p, wvp[0]), dot(p, wvp[1]), dot(p, wvp[2]), dot(p, wvp[3])); o.c = c; o.uv = uv; o.p = p.xyz - eye.xyz; o.l = sun.xyz; return o; }
sampler sTex : register(s0);
static const float AMBIENT = 0.50;
float4 ps_main(V i) : COLOR {
    float4 d = tex2D(sTex, i.uv); float3 n = normalize(cross(ddx(i.p), ddy(i.p))); n *= dot(n, i.p) > 0 ? -1 : 1;
    float3 nb = bumped(sTex, i.uv, d.a, i.p, n, RANGE);
#ifdef DETAIL        // one tile covers more than 30 m of rock: the same picture again, DETAIL times finer, for the relief and a little for the colour
    float4 f = tex2D(sTex, i.uv * DETAIL); float near = saturate(1.4 - length(i.p) / 45); nb = normalize(lerp(nb, bumped(sTex, i.uv * DETAIL, f.a, i.p, nb, RANGE / DETAIL), near)); d.rgb *= lerp(1, .5 + f.a, near);
#endif
    float vis = saturate(dot(i.c.rgb, float3(.3, .59, .11)) * 2.4 - .2);        // sun or shade: only known from the baked brightness
    float wrap = .25, a = saturate((dot(nb, i.l) + wrap) / (1 + wrap)), b = saturate((dot(n, i.l) + wrap) / (1 + wrap));            // softened, because the face normal is coarser than the baked light
    float ratio = (AMBIENT * (1.2 + nb.y) / (1.2 + n.y) + vis * a) / (AMBIENT + vis * b);
    return float4(saturate(d.rgb * i.c.rgb * 2 * ratio), i.c.a);
}
