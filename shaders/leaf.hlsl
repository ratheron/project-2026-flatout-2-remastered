// Leaves and needles. The baked colour gives light side and dark side of the whole crown (treelight.py); this adds what depends on the place in the picture
// and on the view: every bunch gets a side to the sun and one away from it, its inside is darker than its rim, and against the sun the rims glow through.
// The game draws leaves twice, solid where alpha > .75 and blended below, so the alpha leaves here as it comes from the picture.
float4 wvp[4] : register(c0); float4 eye : register(c8); float4 sun : register(c20); float4 tint : register(c32);
struct V { float4 pos : POSITION; float4 c : COLOR0; float2 uv : TEXCOORD0; float3 p : TEXCOORD1; float3 l : TEXCOORD2; };
V vs_main(float4 p : POSITION, float4 c : COLOR0, float2 uv : TEXCOORD0) {
    V o; o.pos = float4(dot(p, wvp[0]), dot(p, wvp[1]), dot(p, wvp[2]), dot(p, wvp[3])); o.c = c * tint; o.uv = uv; o.p = p.xyz - eye.xyz; o.l = sun.xyz; return o; }
sampler sTex : register(s0);
#ifndef RANGE
#define RANGE 32
#endif
#ifndef EDGE
#define EDGE .05, .30
#endif
#ifndef KNEE
#define KNEE .42
#define SOFT 1.1
#endif
#ifndef DEEP
#define DEEP .62
#endif
#ifndef TINT
#define TINT 1, 1, 1
#endif
#ifndef LEVEL
#define LEVEL 1
#endif
float4 ps_main(V i) : COLOR {
    float4 d = tex2D(sTex, i.uv); float3 v = normalize(i.p), px = ddx(i.p), py = ddy(i.p); float2 ux = ddx(i.uv), uy = ddy(i.uv);
    float3 n = cross(px, py); float face = abs(dot(n, v)) / max(length(n), 1e-9), flat = max(dot(ux, ux), dot(uy, uy));      // these stand before the branch and are used in or after it, so that the compiler leaves the differences to the neighbour pixel outside
#ifdef MARKED
    float3 m = tex2Dlod(sTex, float4(.5, .5, 0, 12)).rgb; bool plain = m.r > .9 && m.g < .1 && m.b > .9;      // a picture with a magenta smallest level (fields, racing, desert) keeps the plain look of the game, only the smears of cards seen edge on go
#else
    const bool plain = false;
#endif
    float go = 1;                                                                                    // a card seen edge on loses its leaves one group after the other; one even fade for the whole card left a pale ghost of it before the sky
    if (plain) { d.rgb = saturate(d.rgb * saturate(i.c.rgb) * 2);
        float2 q = i.uv * 110, w = floor(q); q -= w; q *= q * (3 - 2 * q); float4 h = frac(sin(float4(w.x + w.y * 57, w.x + 1 + w.y * 57, w.x + w.y * 57 + 57, w.x + w.y * 57 + 58) * 12.9898) * 4375.85); go = saturate((smoothstep(.20, .50, face) * 1.3 - lerp(lerp(h.x, h.y, q.x), lerp(h.z, h.w, q.x), q.y)) * 6); }
    else if (d.a * i.c.a > .031 && flat < 1e6) {                                                     // the game throws away alpha up to 8 of 255: more than half of a leaf card is empty and costs nothing here
    float near = saturate(1.6 - length(i.p) / RANGE), shade = 1, back = saturate(dot(v, i.l) * 1.3 - .05), thin = .45; back *= back;      // far away the small levels of the picture do this by themselves, and the three extra looks into it are saved
    if (near > 0) {
    // which way in the picture leads to the sun: solve t = a px + b py for the part t of the sun direction inside the card
    float a = dot(px, px), b = dot(px, py), c = dot(py, py), e = dot(px, i.l), f = dot(py, i.l), k = 1 / max(a * c - b * b, 1e-12); float2 g = ux * ((e * c - f * b) * k) + uy * ((f * a - e * b) * k);       // picture units per metre towards the sun
    g *= REACH; g *= min(1, .06 / max(length(g), 1e-5));
    float s1 = tex2Dgrad(sTex, i.uv + g, ux * 5.657, uy * 5.657).a, s2 = tex2Dgrad(sTex, i.uv - g, ux * 5.657, uy * 5.657).a, deep = tex2Dgrad(sTex, i.uv, ux * 11.314, uy * 11.314).a;
    thin = lerp(thin, saturate(1.35 - 1.25 * deep), near); shade = 1 + (SIDE * clamp(s2 - s1, -.6, .6) + INNER * (DEEP - deep)) * near; }
    float lum = dot(d.rgb, float3(.3, .59, .11)); float3 t = lerp(lum.xxx, d.rgb, SAT);
    float3 r = t * i.c.rgb * 2 * shade + t * float3(1.15, 1.45, .45) * (back * thin * GLOW);
    r /= 1 + SOFT * saturate(max(r.r, r.g) - KNEE);                                            // soft shoulder: the full-screen passes of the game burn out anything brighter
    d.rgb = saturate(r * float3(TINT) * LEVEL); }
    return float4(d.rgb, d.a * i.c.a * (plain ? go : smoothstep(EDGE, face)));                        // a card seen edge on is only a bundle of long smears: let it fade; leaf sprites turn only about the upright axis, so from steeply below they lie flat and must stay (EDGE 0, .04)
}
