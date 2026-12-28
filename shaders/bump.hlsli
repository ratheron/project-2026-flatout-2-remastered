// Height (metres) sits in the alpha of the colour texture: 0.5 + height / RANGE. The slope comes from three samples and is laid onto the
// surface with the screen derivatives of position and texture coordinate, so it needs no tangents and no second texture. (The game loads
// only two textures per material: the third name in track_geom.w32 is read and thrown away, 0x592540.)
static const float STEP = 1.0 / 2048;
float3 bumped(sampler s, float2 uv, float h0, float3 p, float3 n, float range) {
    float2 g = float2(tex2D(s, uv + float2(STEP, 0)).a, tex2D(s, uv + float2(0, STEP)).a) - h0; g *= range / STEP;      // metres per texture tile
    float3 px = ddx(p), py = ddy(p); float2 ux = ddx(uv), uy = ddy(uv); float3 r1 = cross(py, n), r2 = cross(n, px); float det = dot(px, r1);
    float3 up = (r1 * dot(g, ux) + r2 * dot(g, uy)) * (det < 0 ? -1 : 1) / max(abs(det), 1e-12);                        // height gradient on the surface
    float k = dot(up, up); up *= 1.3 / sqrt(1.69 + k);                                                                  // never steeper than about 52 degrees
    return normalize(n - up);
}
