// Relief for world surfaces. A picture says in the alpha of its smallest level (1 x 1) what its alpha holds:
//   .46 to .54    heights as heights.py writes them (forest): one range for all, given by the shader file (RANGE)
//   below .40     heights with their own range, and the same picture again DETAIL times finer near the camera (rock walls, one tile covers up to 100 m)
//   .60 to .95    heights with their own range (bricks, stones, concrete)
//   above .97     the alpha stays the gloss; the relief comes from the brightness of the picture itself (roads: grains bright, cracks dark). No extra memory.
//                 Ground with highlight only: DXT3 holds 16 steps: 255 = plain, 238 and 221 = dark lines count more (cracks in smooth asphalt), 204 = cracks deep, grains calm (coarse pictures that would look like orange peel)
// With an own range the levels down to 256 x 256 hold the fine heights, those from 128 x 128 on the broad ones, 8 times the range:
// 8 bits would be too coarse for cracks and boulders at once.
// With an own range the number also carries a small correction of the light, so every surface stays as bright as it was: number = 4 x q + b, light = 1 + .03 (b - 2).
#define BASE 2048.0
float2 own_range(float code) { float x = floor(code * 255 + .5); x -= x > 127 ? 153 : 0; return float2(.01 * exp2(22.5 / 255 * x), .94 + .03 * (x - 4 * floor(x / 4))); }        // metres, light
struct Surf { float3 px, py, r1, r2; float2 ux, uy; float det, m, lod; };
Surf surf(float3 p, float2 uv, float3 n) {
    Surf s; s.px = ddx(p); s.py = ddy(p); s.ux = ddx(uv); s.uy = ddy(uv); s.r1 = cross(s.py, n); s.r2 = cross(n, s.px); s.det = dot(s.px, s.r1);
    s.m = sqrt(length(cross(s.px, s.py)) / max(abs(s.ux.x * s.uy.y - s.ux.y * s.uy.x), 1e-12));                                      // metres per tile
    float a = dot(s.ux, s.ux), b = dot(s.uy, s.uy); s.lod = .5 * log2(max(min(a, b), max(a, b) / 256) * BASE * BASE + 1e-12); return s; }           // level the anisotropic filter takes
// g = change of height in metres per tile along u and v -> slope on the surface
float3 slope(Surf s, float2 g) { return (s.r1 * dot(g, s.ux) + s.r2 * dot(g, s.uy)) * (s.det < 0 ? -1 : 1) / max(abs(s.det), 1e-12); }
float3 bend(float3 n, float3 up, float most) { return normalize(n - up * most / sqrt(most * most + dot(up, up))); }
float2 grad(sampler t, float2 uv, float h0, float e) { return (float2(tex2D(t, uv + float2(e, 0)).a, tex2D(t, uv + float2(0, e)).a) - h0) / e; }
float2 broad(sampler t, float2 uv, float lod) { const float e = 1.0 / 128; float l = max(4, lod); return float2(tex2Dlod(t, float4(uv.x + e, uv.y, 0, l)).a - tex2Dlod(t, float4(uv.x - e, uv.y, 0, l)).a, tex2Dlod(t, float4(uv.x, uv.y + e, 0, l)).a - tex2Dlod(t, float4(uv.x, uv.y - e, 0, l)).a) / (2 * e); }
float lum(float3 c) { return dot(c, float3(.3, .59, .11)); }
// Pictures without any alpha (DXT1 reads 1 there): the brightness itself is the height, at three sizes (1, 4 and 16 pixels, never finer than the picture). Costs no memory. For rock and stone, where bright is high. m = metres per tile
#ifndef ROCK1
#define ROCK1 0.55
#define ROCK2 0.75
#define ROCK3 0.95
#endif
#define LD(d, k) (lum(tex2Dgrad(t, uv + d, s.ux * k, s.uy * k).rgb) - lum(tex2Dgrad(t, uv - d, s.ux * k, s.uy * k).rgb))        // tex2Dgrad: works inside a branch, so other surfaces do not pay for it
float2 from_light(sampler t, float2 uv, Surf s) {
    float e = exp2(max(s.lod, 0)) / BASE, E = 4 * e, F = 16 * e, m = lum(tex2Dlod(t, float4(uv, 0, max(s.lod, 0) + 6)).rgb);
    return (ROCK1 * float2(LD(float2(e, 0), 1), LD(float2(0, e), 1)) + ROCK2 * float2(LD(float2(E, 0), 4), LD(float2(0, E), 4)) + ROCK3 * float2(LD(float2(F, 0), 16), LD(float2(0, F), 16))) * s.m / (m + .12); }
