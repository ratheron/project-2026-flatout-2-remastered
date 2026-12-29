// the game's own pro_lightmapped_spec for the viewer: highlight per vertex (points moved 5 m along the view), power 8, x c22 x lightmap alpha x gloss
float4 wvp[4] : register(c0); float4 eye : register(c8); float4 look : register(c9); float4 sun : register(c20); float4 spec : register(c22);
struct V { float4 pos : POSITION; float2 lm : TEXCOORD0; float2 uv : TEXCOORD1; float3 s : COLOR0; };
V vs_main(float4 p : POSITION, float3 n : NORMAL, float2 lm : TEXCOORD0, float2 uv : TEXCOORD1) { V o; o.pos = float4(dot(p, wvp[0]), dot(p, wvp[1]), dot(p, wvp[2]), dot(p, wvp[3])); o.lm = lm; o.uv = uv;
    float3 h = normalize(normalize(eye.xyz - p.xyz - 5 * look.xyz) + sun.xyz); float k = dot(n, h); k *= (k >= 0) * (dot(n, sun.xyz) >= 0); k *= k; k *= k; k *= k; o.s = spec.xyz * k; return o; }
sampler sLight : register(s0); sampler sDetail : register(s1);
float4 ps_main(V i) : COLOR { float4 l = tex2D(sLight, i.lm), d = tex2D(sDetail, i.uv); return float4(l.rgb * d.rgb + i.s * l.a * d.a, l.a * d.a); }
