#include "relief.hlsli"
// Relief on prelit things (rocks, walls, tree trunks): texture x vertex colour x 2. The vertices hold no normals, so the face normal comes from
// the screen derivatives. Only a ratio against the plain face: the baked light stays as it is on average.
float4 wvp[4] : register(c0); float4 eye : register(c8); float4 sun : register(c20);
struct V { float4 pos : POSITION; float4 c : COLOR0; float2 uv : TEXCOORD0; float3 p : TEXCOORD1; float3 l : TEXCOORD2; };
V vs_main(float4 p : POSITION, float4 c : COLOR0, float2 uv : TEXCOORD0) {
    V o; o.pos = float4(dot(p, wvp[0]), dot(p, wvp[1]), dot(p, wvp[2]), dot(p, wvp[3])); o.c = c; o.uv = uv; o.p = p.xyz - eye.xyz; o.l = sun.xyz; return o; }
sampler sTex : register(s0);
static const float AMBIENT = 0.50;
#ifndef MOST
#define FINE 1.0
#define BROAD 1.0
#define NEAR 1.0
#ifndef EVEN
#define EVEN 1.035
#endif
#define MOST 1.3
#define SOFT 0.7
#endif
float4 ps_main(V i) : COLOR {
    float4 d = tex2D(sTex, i.uv); float3 n = normalize(cross(ddx(i.p), ddy(i.p))); n *= dot(n, i.p) > 0 ? -1 : 1; Surf s = surf(i.p, i.uv, n);
    float far = length(i.p), code = tex2Dlod(sTex, float4(0, 0, 0, 14)).a, own = abs(code - .5) > .045; float2 rl = own_range(code); float R = own ? rl.x : RANGE;
    float fine = own ? FINE * saturate(3.5 - s.lod) : 1; float2 g = grad(sTex, i.uv, d.a, 1.0 / BASE) * R * fine; float2 b2 = broad(sTex, i.uv, s.lod); b2 *= code > .55 ? smoothstep(1.2, 2.6, length(b2) * 255 / 64) : 1;        // walls: a single step of the 8 bits is no height, it would draw contour lines on a flat wall
    b2 *= R * 8 * BROAD * lerp(1, .55, saturate((s.lod - 4.5) / 2.5)); g += own * b2; if (code > .97) { g = from_light(sTex, i.uv, s); rl.y = .985; }
    float3 nb = bend(n, slope(s, g), own ? MOST : 1.3);
#ifdef DETAIL        // one tile covers more than 30 m of rock: the same picture again, DETAIL times finer, for the relief and a little for the colour
    float use = code < .55; float4 f = tex2D(sTex, i.uv * DETAIL); float near = saturate(1.4 - far / 45) * use; float2 gf = grad(sTex, i.uv * DETAIL, f.a, 1.0 / BASE) * R * (own ? NEAR : 1);
    s.r1 = cross(s.py, nb); s.r2 = cross(nb, s.px); s.det = dot(s.px, s.r1); float3 nf = bend(nb, slope(s, gf), 1.3); nb = normalize(lerp(nb, nf, near)); d.rgb *= lerp(1, .5 + f.a, near * (own ? saturate(3.5 - s.lod - 2.8) : 1));
#endif
    float vis = saturate(dot(i.c.rgb, float3(.3, .59, .11)) * 2.4 - .2);        // sun or shade: only known from the baked brightness
    float wrap = .25, a = saturate((dot(nb, i.l) + wrap) / (1 + wrap)), b = saturate((dot(n, i.l) + wrap) / (1 + wrap));            // softened, because the face normal is coarser than the baked light
    float open = own ? 1.2 + .8 * saturate(-1.25 * n.y - .25) : 1.2;        // sky from above; ceilings see it only by way of the floor
    float ratio = (AMBIENT * (open + nb.y) / (open + n.y) + vis * a) / (AMBIENT + vis * b); if (own) ratio = ratio > 1 ? 1 + (ratio - 1) / (1 + SOFT * (ratio - 1)) : ratio; if (own) ratio *= lerp(1, code < .55 ? EVEN : 1 + .4 * (EVEN - 1), vis) * rl.y;        // measured: a bent surface catches a little less sun
#ifdef SHOWN
    return float4(own ? nb * .5 + .5 : float3(0, 0, 0), 1);
#endif
    return float4(saturate(d.rgb * i.c.rgb * 2 * ratio), i.c.a);
}
