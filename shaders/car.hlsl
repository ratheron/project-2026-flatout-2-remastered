// The car body with relief. The light of the game stays: every value of today's pro_car_body.sha is computed as before, with the plain normal,
// and only the paint colour is multiplied by "light on the bent normal / light on the plain normal". Where the height map is flat that factor is
// exactly 1. Reflection, gloss and highlight never see the bent normal.
// Height: alpha of the damaged picture (the only second picture a car has). A picture that carries a height is marked by a magenta smallest mip
// level; for every other car the shader gives today's picture. The gloss of the damaged state had to leave that alpha: the shader estimates it, and the
// levels from 128 x 128 down hold what the real gloss has more or less than the estimate (128 = nothing). So the height is used only while larger levels are drawn.
float4 wvp[4] : register(c0); float4 world[3] : register(c4); float4 eye : register(c8); float4 sh[3] : register(c17); float4 spec : register(c22);
struct V { float4 pos : POSITION; float4 uvd : TEXCOORD0; float3 r : TEXCOORD1; float4 n : TEXCOORD2; float4 amb : TEXCOORD3; float4 p : TEXCOORD4; float3 s0 : TEXCOORD5; float3 s1 : TEXCOORD6; float3 s2 : TEXCOORD7; };
V vs_main(float4 p : POSITION, float3 n : NORMAL, float4 c : COLOR0, float2 uv : TEXCOORD0) {
    V o; o.pos = float4(dot(p, wvp[0]), dot(p, wvp[1]), dot(p, wvp[2]), dot(p, wvp[3]));
    float3 N = float3(dot(n, world[0].xyz), dot(n, world[1].xyz), dot(n, world[2].xyz)); float3 w = float3(dot(p, world[0]), dot(p, world[1]), dot(p, world[2]));
    float4 q = float4(N, 1); o.amb.rgb = saturate(sqrt(abs(float3(dot(q, sh[0]), dot(q, sh[1]), dot(q, sh[2])))));
    float3 v = normalize(eye.xyz - w); float d = dot(v, N); o.r = 2 * d * N - v; float f = 1 - abs(d); o.amb.w = saturate(f * f * f * f * f + .15);
    o.uvd = float4(uv, c.a, spec.x); o.n = float4(N, spec.y); o.p = float4(w - eye.xyz, spec.z); o.s0 = sh[0].xyz; o.s1 = sh[1].xyz; o.s2 = sh[2].xyz; return o; }
sampler sSkin : register(s0); samplerCUBE sEnv : register(s1); sampler sDam : register(s2); samplerCUBE sSun : register(s3); float4 c1 : register(c1); float4 sun : register(c2);
static const float3 LUM = float3(.3, .59, .11); static const float RANGE = .012;                      // metres over the whole alpha
float4 ps_main(V i) : COLOR {
    float2 uv = i.uvd.xy; float dmg = i.uvd.z; float4 a = tex2D(sSkin, uv), b = tex2D(sDam, uv); float4 m = tex2Dlod(sDam, float4(.5, .5, 0, 15)); float mark = m.r + m.b - 2 * m.g > 1.4;
    float2 ux = ddx(uv), uy = ddy(uv); float s = max(1. / 2048, .5 * max(length(ux), length(uy))); float2 sx = float2(s, 0), sy = float2(0, s);
    float4 e = tex2D(sDam, uv + sx), w = tex2D(sDam, uv - sx), n_ = tex2D(sDam, uv + sy), t = tex2D(sDam, uv - sy);
    float fp = max(length(ux), length(uy)), la = dot(a.rgb, LUM), lb = dot(b.rgb, LUM), q = (lb + .04) / (la + .04), ga = tex2Dbias(sSkin, float4(uv, 0, 3)).a;
    float lod = log2(max(fp, 1e-6) * 2048);
    b.a = mark > 0 ? saturate(saturate(ga * (.67 * min(q, 1) - .06 * saturate(q - 1) - .42) + .75 * a.a + .14 * (lb - la)) + tex2Dlod(sDam, float4(uv, 0, max(lod, 4))).a - 128. / 255) : b.a;      // gloss of the damaged state: the fine part told from the clean gloss and the change of brightness, the rest from the small levels
    float4 r0 = lerp(a, b, dmg); float4 env = texCUBE(sEnv, i.r); float k = texCUBE(sSun, i.n.xyz).a;
    float4 b1 = clamp(c1, -1, 1); float3 L = saturate(saturate((k * clamp(sun.rgb, -1, 1) + i.amb.rgb) * .5 * b1.rgb) * b1.a);        // version 1.1 holds its constants within -1 to 1: the 1.227 of the game counts as 1
    // slope of the height on the surface, from the screen derivatives of place and picture coordinate
    float2 g = float2(e.a - w.a, n_.a - t.a) * (RANGE / (2 * s)) * mark * saturate(3 - lod);
#ifdef DENT          // dents and scratches: what the damage changed in the brightness, softened, so that grain does not become relief
    if (mark * dmg > 0) { float l = max(0, lod) + 1.5, d = exp2(l) / 2048; float4 dx = float4(d, 0, 0, 0), dy = float4(0, d, 0, 0), z = float4(uv, 0, l), z1 = z + float4(0, 0, 0, 1);
        g += float2(dot(tex2Dlod(sDam, z + dx).rgb - tex2Dlod(sSkin, z1 + dx).rgb - tex2Dlod(sDam, z - dx).rgb + tex2Dlod(sSkin, z1 - dx).rgb, LUM),
                    dot(tex2Dlod(sDam, z + dy).rgb - tex2Dlod(sSkin, z1 + dy).rgb - tex2Dlod(sDam, z - dy).rgb + tex2Dlod(sSkin, z1 - dy).rgb, LUM)) * (DENT / (2 * d)) * dmg; }
#endif
    float3 n = normalize(i.n.xyz), px = ddx(i.p.xyz), py = ddy(i.p.xyz), r1 = cross(py, n), r2 = cross(n, px); float det = dot(px, r1);
    float3 up = (r1 * dot(g, ux) + r2 * dot(g, uy)) * (det < 0 ? -1 : 1) / max(abs(det), 1e-12); up *= STEEP / sqrt(STEEP * STEEP + dot(up, up));
    float3 nb = n - up; float len = length(nb); nb /= len;
    float3 amb2 = sqrt(max(i.amb.rgb * i.amb.rgb - float3(dot(up, i.s0), dot(up, i.s1), dot(up, i.s2)), .01));
    float kb = texCUBE(sSun, nb).a, k0 = texCUBE(sSun, n).a;
    float diff = dot((kb - k0) * sun.rgb + amb2 - i.amb.rgb, LUM) / dot(k0 * sun.rgb + i.amb.rgb, LUM); diff = dot(up, up) > 0 ? clamp(diff * FORCE * lerp(CLEAN, 1, dmg), -.6, .7) : 0;
#ifdef MIRROR      // variant: the mirrored surroundings bend at an edge as well, again only the difference; the highlight (alpha) stays
    float3 v = normalize(-i.p.xyz); env.rgb += dot(up, up) > 0 ? MIRROR * (texCUBE(sEnv, 2 * dot(v, nb) * nb - v).rgb - texCUBE(sEnv, 2 * dot(v, n) * n - v).rgb) : 0;
#endif
    float3 c = saturate(2 * r0.rgb * L * (1 + diff));
    return float4(saturate(lerp(c, env.rgb, saturate(r0.a * i.amb.w)) + float3(i.uvd.w, i.n.w, i.p.w) * r0.a * env.a), 1);
}
