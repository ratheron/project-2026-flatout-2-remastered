// Plants. The game draws them all with number 18 on every track, so this shader does exactly what the original does unless the layout carries our mark
// (third coefficient of red in lighting/sh_w2.ini, seen here in c17). With the mark, the lowest colour bits written by lawn_w.py say what a card is:
//   size lines 0 and 1 = the plants of the original, unchanged, only their picture is a sharper one (left half of the sheet, red bit 2 = rows 3 and 2)
//   size line 2 = short tufts, 3 = tall grass (right half of the sheet, 4 x 4 pictures each: red bits 2 and 3 = row).
//   Row 4 of the tall ones lies just above the ground and shows grass from above: its far edge is moved 66 cm away and 64 cm down, what is left of the height is the slope.
//   Their colour lies in the high bits (4, 5, 4) as a square root, and green 0..1 way it leans, 2 the end with the smaller u lies in the shade | blue 0..2 how much that end is higher, 3 the second page | the high bits together also move it
//   by up to 12 cm, because the game keeps places on a grid of 25 cm
#ifndef TOP
#define FOOT .80                                                    // light at the foot and at the tip of a short tuft; lawn_w.py needs the same two numbers (env TUFT) to keep its mean at the ground's value
#define TOP 1.40
#endif
#ifndef LEANS
#define LEANS .055                                                  // how far the tip of a card leans over, short and tall, in metres
#define LEANT .20
#endif
#ifndef FAR
#define FAR 1                                      // 0.3 for the cheaper version: the first 25 m stay as they are, beyond that the cards are gone sooner
#endif
#ifndef SEEN
#define SEEN 1                                    // how far the new plants are seen; 0.5 for the lighter version
#endif
float4 wvp[4] : register(c0); float4 sh : register(c17);
struct V { float4 pos : POSITION; float4 c : COLOR0; float2 uv : TEXCOORD0; };
V vs_main(float4 p : POSITION, float4 c : COLOR0, float2 uv : TEXCOORD0) {
    V o; float on = abs(frac(sh.z / sh.y * 1024 + .53823) - .5) < .02 ? 1 : 0;      // the mark: the ratio lies on a grid of 1/1024 that no layout of the game hits (nearest .043), any layout reaches it by a change of at most .0006 (lawn_w.py)
    float3 b = floor(c.rgb * 255 + .5); float2 t = floor(uv * 4 + .5), par = frac(t * .5) * 2; float4 r = frac(floor(b.r * float4(1, .5, .25, .125)) * .5) * 2;
    float top = 1 - abs(par.y - r.x), left = 1 - abs(par.x - r.y), size = t.y - 1 + top, pic = t.x - 1 + left, row = r.z + 2 * r.w;      // the corner number is even or odd like the picture number: near edge, else far edge
    float mine = size > 1.5 ? 1 : 0, tall = size > 2.5 ? 1 : 0, page = frac(floor(b.b * .125) * .5) * 2, lying = tall * r.z * r.w
#ifdef MEADOW
        * page                                                     // the meadow has only standing grass; lying leaves and needles are on the second page
#endif
        ;
    float3 hi = floor(b * float3(.0625, .125, .0625)); float way = floor(frac(b.g * .25) * 4 + .5), shade = frac(floor(b.g * .25) * .5) * 2, end = floor(frac(b.b * .125) * 8 + .5);      // the sheet has a second page below the first one: forest floor, 0..3 tall and lying ones on the left, short ones on the right
    float2 n = float2((pic + 1 - left) * .125 + .5 * (mine - page * tall), mine < .5 ? (lerp(size, 3 - size, r.z) + 1 - top) * .125 : lerp(lerp((row + 1 - top) * .03125, .125 + (row + 1 - top) * .09375, tall), .5 + (row + 1 - top) * lerp(.0625, .125, tall), page));
    float2 lean; sincos(way * 1.5707963 + .7853982, lean.y, lean.x); lean *= lerp(lerp(LEANS, LEANT, tall), .66, lying) * top; lean += (frac(float2(dot(hi, float3(.3125, .5625, .1875)), dot(hi, float3(.4375, .1875, .8125)))) - .46875) * .25;
    float3 col = (hi + .5) * float3(.0625, .03125, .0625); col *= .8 * col;
    col *= lerp(lerp(lerp(lerp(FOOT, .55, tall), .70, page), lerp(lerp(TOP, 1.20, tall), 1.25, page), top), 1.1, lying) * (1 - .55 * shade * left);
    // first exactly what the original computes, then our part on top: without the mark that is a plus zero, so other layouts come out bit for bit as before
    float3 m = mine * float3(lean.x, (left * 2 - 1) * (end - 3.5) * lerp(.04, .08, tall) - .64 * lying * top, lean.y); o.pos = float4(dot(p, wvp[0]), dot(p, wvp[1]), dot(p, wvp[2]), dot(p, wvp[3])); o.pos += on * float4(dot(m, wvp[0].xyz), dot(m, wvp[1].xyz), dot(m, wvp[2].xyz), dot(m, wvp[3].xyz));
    o.c = float4(c.rgb + on * mine * (col - c.rgb), c.a); o.uv = uv + on * (n - uv);
#ifndef NOLOD
    // the further away, the fewer cards: each one sinks into the ground at a distance of its own, behind the rows in front of it, so nothing pops; what costs time is pixels stacked behind each other, not corners
    float rnd = frac(dot(hi, float3(.3771, .6193, .2837)) + way * .37 + pic * .23 + row * .41 + end * .137), away = dot(p, wvp[3]), from_ = lying > .5 ? 14 + 20 * SEEN * rnd : tall > .5 ? 16 + 62 * SEEN * rnd : 13 + 46 * SEEN * rnd * rnd, gone = (away - (from_ - max(from_ - 25, 0) * (1 - FAR))) * .125, sink = (saturate(gone) * lerp(.45, 1.7, tall) + 300 * saturate(gone - 1)) * mine * on;       // once below the ground it goes on far down, out of the picture, where it costs nothing
    o.pos -= sink * float4(wvp[0].y, wvp[1].y, wvp[2].y, wvp[3].y);
#endif
#ifdef KINDS                                                        // renderer only, for closed.py: short red, tall green, lying blue, plants of the original white
    o.c.rgb = mine < .5 ? 9 : lying > .5 ? float3(0, 0, 9) : tall > .5 ? float3(0, 9, 0) : float3(9, 0, 0);
#endif
#ifdef DROP                                                         // renderer only, for timing (NEAR = metres): leaves out 1 short, 2 tall, 4 lying cards, 8 everything within, 16 everything beyond NEAR metres
    float k = mine < .5 ? 0 : lying > .5 ? 4 : tall > .5 ? 2 : 1, off_ = 0, gone = DROP; if (gone == 7) off_ = mine; else if (gone < 7) off_ = k == gone ? 1 : 0; else if (gone == 8) off_ = mine * (dot(p, wvp[3]) < NEAR ? 1 : 0); else off_ = mine * (dot(p, wvp[3]) < NEAR ? 0 : 1); o.pos = lerp(o.pos, float4(3, 3, .5, 1), off_);
#endif
#ifdef MARK                                                         // renderer only: lying cards red, short upright ones blue
    if (lying > .5) o.c.rgb = float3(2, .1, .1); else if (mine > .5 && tall < .5) o.c.rgb = float3(.2, .5, 3);
#endif
    return o; }
#ifdef RENDERER                                                     // outside the game; in the game the pixel shader stays the original one of pro_static2x.sha
sampler s : register(s0); float4 ps_main(V i) : COLOR { float4 t = tex2D(s, i.uv); 
#ifdef BLACK
    t.rgb = 0;
#endif
#ifdef KINDS
    t.rgb = 1;
#endif
#ifdef WHITE
    t.rgb = 9;
#endif
    return float4(saturate(t.rgb * i.c.rgb * 2), t.a * i.c.a); }
#endif
