// TEST COPIES ONLY (never shipped): fixed camera places, pictures of the back buffer and frame times, all steered by
// small text files next to the exe, so that "before" and "after" are taken from exactly the same places.
//   look_cam.txt    "x y z  tx ty tz"   camera at x y z looking at tx ty tz (absent: the game's own camera)
//                   with the word "car" behind them the six numbers are metres right, up, ahead of the player's car, which the camera then follows
//   look_hold.txt   present: the player's car stays where it is
//   look_shot.txt   "path.bmp"          writes the next finished frame there, then deletes look_shot.txt
//   look_time.txt   "seconds label"     measures frame times, appends one line to look_time.log, then deletes the file
//   look_fly.txt    "metres/s label [every-nth-frame shotprefix]"  flies along look_path.txt (x y z per line)
//   look_draws.txt  "prefix"          one frame: every draw call with states, constants and pictures -> prefix.txt, vertices of moving buffers -> prefix.bin
//   look_mem.log    (always) address space every 0.25 s; at every jump of 24 MB or more the new large blocks and a picture
//   look_spin.txt   "metres label"    turns the camera through 8 directions at every so many metres of look_path.txt and notes the most plant cells in view (look.log)
//   look_damage.txt "0..1"          car bodies are drawn with this damage value at every vertex (absent: the game's own); only the drawing changes
//   look_shade.txt                    car bodies are drawn with the light the game uses in the shade (values recorded on forest1/a)
//   look_nohud.txt                    the race interface is left out (for pictures; not while look_draws, look_damage or look_shade are in use)
//   look_solo.txt   present at start: only one computer driver (like the solo checks)
//   look_size.txt   "w h", present at start: the driver's mode 2560x1440 is reported to the game as this size (the test copies run in a window, where the back buffer may be larger than the screen); Savegame\device.cfg has to ask for it
#include <windows.h>
#include <d3d9.h>
#include <stdio.h>
#include <math.h>
#include <string.h>
#include <stdint.h>
#include <algorithm>
#include <vector>
typedef unsigned char u8;
static const unsigned VA_SETVIEW = 0x5a6f50, VA_SETVIEW_SLOT = 0x67d60c, VA_NODE_UPDATE = 0x54d0b0, RET_SCENE_CAM = 0x5a33d9, VT_CAMERA = 0x67b020, VA_DEVICE = 0x8da788;
static double now() { static LARGE_INTEGER f; LARGE_INTEGER t; if (!f.QuadPart) QueryPerformanceFrequency(&f); QueryPerformanceCounter(&t); return (double)t.QuadPart / (double)f.QuadPart; }
static void note(const char* s) { FILE* f = fopen("look.log", "a"); if (f) { fprintf(f, "%s\n", s); fclose(f); } }
static bool readable(const void* p) { MEMORY_BASIC_INFORMATION m; return p && VirtualQuery(p, &m, sizeof m) && m.State == MEM_COMMIT && !(m.Protect & (PAGE_NOACCESS | PAGE_GUARD)); }

static void cells_step(); static u8* g_cam; static double g_camSeen; static bool g_on; static float g_at[6];
// cells of plants in view: the engine collects them in a list for 1024 on the stack (0x595000), more would crash
extern "C" { unsigned g_cells, g_cellsMost; static u8* g_cellsCode; } static bool g_spin; static double g_spinStep; static unsigned g_spinN, g_spinMost, g_spinAt[2]; static char g_spinLabel[100];
struct P3 { float x, y, z; }; static std::vector<P3> g_path; static std::vector<double> g_len;
static bool g_fly; static double g_flyPos, g_flySpeed, g_flyLast; static int g_flyEvery; static unsigned g_flyFrame; static char g_flyPrefix[200], g_label[100];
static std::vector<float> g_ms; static double g_last, g_until; static bool g_timing; static std::vector<float> g_cl;

static P3 along(double d) { size_t i = std::upper_bound(g_len.begin(), g_len.end(), d) - g_len.begin(); if (i < 1) i = 1; if (i >= g_path.size()) i = g_path.size() - 1;
    double a = g_len[i - 1], b = g_len[i], t = b > a ? (d - a) / (b - a) : 0; if (t > 1) t = 1; if (t < 0) t = 0; P3 p = g_path[i - 1], q = g_path[i], r = { (float)(p.x + (q.x - p.x) * t), (float)(p.y + (q.y - p.y) * t), (float)(p.z + (q.z - p.z) * t) }; return r; }
static bool g_rel, g_hold;
static float* car_at() { u8* p = *(int*)0x6b21d8 > 0 ? *(u8**)0x6b21f8 : 0; if (!readable(p)) return 0; u8* c = *(u8**)(p + 0x33c); return readable(c) ? (float*)(c + 0x1b0) : 0; }      // rows right, up, ahead, place
extern "C" void __cdecl node_post() {
    static float home[16]; static float* of; float* C = g_rel || g_hold ? car_at() : 0; if (!g_hold) of = 0; else if (C) { if (of != C) { of = C; memcpy(home, C, 64); } memcpy(C, home, 64); memset((u8*)C + 0xd0, 0, 0x20); }
    if (!g_cam || now() - g_camSeen > 0.5 || !readable(g_cam) || *(unsigned*)g_cam != VT_CAMERA) return;
    float e[3], t[3];
    if (g_spin) { P3 a = along(g_spinStep * (g_spinN / 24)); double w = (g_spinN / 3 % 8) * 0.78539816; e[0] = a.x; e[1] = a.y; e[2] = a.z; t[0] = a.x + (float)(10 * cos(w)); t[1] = a.y - .3f; t[2] = a.z + (float)(10 * sin(w)); }
    else if (g_fly) { P3 a = along(g_flyPos), b = along(g_flyPos + 14); e[0] = a.x; e[1] = a.y; e[2] = a.z; t[0] = b.x; t[1] = b.y - 0.35f; t[2] = b.z; }
    else if (g_on && g_rel) { if (!C) return; for (int i = 0; i < 3; i++) { e[i] = C[12 + i]; t[i] = C[12 + i]; for (int k = 0; k < 3; k++) { e[i] += g_at[k] * C[4 * k + i]; t[i] += g_at[3 + k] * C[4 * k + i]; } } }
    else if (g_on) { memcpy(e, g_at, 12); memcpy(t, g_at + 3, 12); } else return;
    float* W = (float*)(g_cam + 0x80); float f[3] = { t[0] - e[0], t[1] - e[1], t[2] - e[2] }, n = sqrtf(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]); if (n < 1e-4f) return;
    for (int i = 0; i < 3; i++) f[i] /= n;
    float r[3] = { f[2], 0, -f[0] }; n = sqrtf(r[0] * r[0] + r[2] * r[2]); if (n < 1e-4f) return; r[0] /= n; r[2] /= n;
    float u[3] = { f[1] * r[2] - f[2] * r[1], f[2] * r[0] - f[0] * r[2], f[0] * r[1] - f[1] * r[0] };
    for (int i = 0; i < 3; i++) { W[i] = r[i]; W[4 + i] = u[i]; W[8 + i] = f[i]; W[12 + i] = e[i]; }
    for (int i = 0; i < 3; i++) W[i - 4] = e[i];      // the local matrix too: the track's visible set is looked up with its position (+0x70)
}
extern "C" const float* __cdecl view_pre(unsigned ret, const float* m, unsigned ebp) {
    if (ret == RET_SCENE_CAM && ebp && readable((void*)(ebp + 0xc))) { u8* c = *(u8**)(ebp + 0xc); if (readable(c) && *(unsigned*)c == VT_CAMERA && ((unsigned*)c)[1] == 3) { g_cam = c; g_camSeen = now(); } }
    return m;
}

static void put_bmp(const char* path, const u8* px, int pitch, int w, int h) {
    FILE* f = fopen(path, "wb"); if (!f) return; BITMAPFILEHEADER a = {}; BITMAPINFOHEADER b = {}; a.bfType = 0x4d42; a.bfOffBits = sizeof a + sizeof b; a.bfSize = a.bfOffBits + w * h * 4;
    b.biSize = sizeof b; b.biWidth = w; b.biHeight = -h; b.biPlanes = 1; b.biBitCount = 32; fwrite(&a, sizeof a, 1, f); fwrite(&b, sizeof b, 1, f);
    for (int y = 0; y < h; y++) fwrite(px + y * pitch, 4, w, f); fclose(f); }
static void shot(IDirect3DDevice9* d, const char* path) {
    IDirect3DSurface9 *bb = 0, *rt = 0, *sys = 0; HRESULT r = d->GetBackBuffer(0, 0, D3DBACKBUFFER_TYPE_MONO, &bb); if (r) { note("no back buffer"); return; }
    D3DSURFACE_DESC s; bb->GetDesc(&s); IDirect3DSurface9* src = bb; char b[300];
    if (s.MultiSampleType) { r = d->CreateRenderTarget(s.Width, s.Height, s.Format, D3DMULTISAMPLE_NONE, 0, FALSE, &rt, 0); if (!r) r = d->StretchRect(bb, 0, rt, 0, D3DTEXF_NONE); src = rt; }
    if (!r) r = d->CreateOffscreenPlainSurface(s.Width, s.Height, s.Format, D3DPOOL_SYSTEMMEM, &sys, 0); if (!r) r = d->GetRenderTargetData(src, sys);
    D3DLOCKED_RECT l; if (!r && !sys->LockRect(&l, 0, D3DLOCK_READONLY)) { put_bmp(path, (u8*)l.pBits, l.Pitch, s.Width, s.Height); sys->UnlockRect(); } else r = r ? r : -1;
    sprintf(b, "shot %s %ux%u ms%d fmt%d result %08lx", path, s.Width, s.Height, (int)s.MultiSampleType, (int)s.Format, r); note(b);
    if (sys) sys->Release(); if (rt) rt->Release(); bb->Release(); }
// The game limits itself to 100 frames/s, so the time between frames says little: also the graphics card's own clock from the first to the
// last command of a frame, and the processor time of the drawing thread.
struct Gpu { IDirect3DQuery9 *a, *b, *dis, *fr; int state; }; static Gpu g_q[8]; static unsigned g_qi; static bool g_qok, g_qtry; static std::vector<float> g_gpu, g_cpu;
static double tsc_ghz() { static double r; if (r) return r; unsigned long long a = __builtin_ia32_rdtsc(); double t = now(); while (now() - t < .05) {} return r = (double)(long long)(__builtin_ia32_rdtsc() - a) / (now() - t) / 1000.; }   // ticks per ms
static double cpu_ms() { ULONG64 c = 0; QueryThreadCycleTime(GetCurrentThread(), &c); return (double)(long long)c / tsc_ghz(); }
static void gpu_end(IDirect3DDevice9* d) {
    if (!g_qtry) { g_qtry = true; g_qok = true; for (Gpu& q : g_q) if (d->CreateQuery(D3DQUERYTYPE_TIMESTAMP, &q.a) || d->CreateQuery(D3DQUERYTYPE_TIMESTAMP, &q.b) || d->CreateQuery(D3DQUERYTYPE_TIMESTAMPDISJOINT, &q.dis) || d->CreateQuery(D3DQUERYTYPE_TIMESTAMPFREQ, &q.fr)) g_qok = false; note(g_qok ? "gpu clock ok" : "no gpu clock"); }
    if (!g_qok) return; Gpu& q = g_q[g_qi % 8]; if (q.state == 1) { q.b->Issue(D3DISSUE_END); q.fr->Issue(D3DISSUE_END); q.dis->Issue(D3DISSUE_END); q.state = 2; } g_qi++;
    for (Gpu& z : g_q) if (z.state == 2) { BOOL dj = 0; UINT64 f = 0, a = 0, b = 0; if (z.dis->GetData(&dj, sizeof dj, 0) == S_OK && z.fr->GetData(&f, 8, 0) == S_OK && z.a->GetData(&a, 8, 0) == S_OK && z.b->GetData(&b, 8, 0) == S_OK) { z.state = 0; if (!dj && f && b > a && (g_timing || g_fly)) g_gpu.push_back((float)((double)(long long)(b - a) * 1000. / (double)(long long)f)); } } }
static void gpu_begin() { if (!g_qok) return; Gpu& q = g_q[g_qi % 8]; if (q.state == 0) { q.dis->Issue(D3DISSUE_BEGIN); q.a->Issue(D3DISSUE_END); q.state = 1; } }
static void brief(FILE* f, const char* n, std::vector<float> v) { if (v.empty()) return; std::sort(v.begin(), v.end()); double s = 0; for (float x : v) s += x; fprintf(f, " | %s mean %.2f median %.2f p95 %.2f max %.2f", n, s / v.size(), v[v.size() / 2], v[v.size() * 95 / 100], v.back()); }
static void sun_note(IDirect3DDevice9* d) { static int n; if (n++ > 3) return; float a[4] = {}, b[4] = {}; d->GetVertexShaderConstantF(20, a, 1); d->GetVertexShaderConstantF(22, b, 1); const float* g = (const float*)0x8e58b0; char t[300];
    sprintf(t, "sun direction: game %.3f %.3f %.3f, shader c20 %.3f %.3f %.3f %.3f, specular c22 %.3f %.3f %.3f", g[0], g[1], g[2], a[0], a[1], a[2], a[3], b[0], b[1], b[2]); note(t); }
static void report(IDirect3DDevice9* d) {
    sun_note(d);
    std::vector<float> v = g_ms; if (v.size() < 5) return; std::sort(v.begin(), v.end()); double sum = 0; for (float x : v) sum += x; size_t n = v.size(); size_t over = 0; for (float x : v) if (x > 25) over++;
    MEMORY_BASIC_INFORMATION m; size_t com = 0, res = 0, big = 0; for (u8* p = 0; (size_t)p < 0xffff0000u && VirtualQuery(p, &m, sizeof m); p = (u8*)m.BaseAddress + m.RegionSize) { if (m.State == MEM_COMMIT) com += m.RegionSize; else if (m.State == MEM_RESERVE) res += m.RegionSize; else if ((size_t)m.BaseAddress < 0x7fff0000u && m.RegionSize > big) big = m.RegionSize; if ((u8*)m.BaseAddress + m.RegionSize < p) break; }
    FILE* f = fopen("look_time.log", "a"); if (!f) return;
    fprintf(f, "%s frames %u mean %.2f ms median %.2f p95 %.2f p99 %.2f max %.2f over25ms %u | committed %.0f MB reserved %.0f MB used %.0f MB largest free %.0f MB | texture memory free %u MB", g_label, (unsigned)n, sum / n, v[n / 2], v[n * 95 / 100], v[n * 99 / 100], v[n - 1], (unsigned)over, com / 1048576., res / 1048576., (com + res) / 1048576., big / 1048576., d->GetAvailableTextureMem() / 1048576); brief(f, "gpu", g_gpu); brief(f, "cpu", g_cpu); brief(f, "cells", g_cl); g_cl.clear(); fputc('\n', f); fclose(f); g_gpu.clear(); g_cpu.clear(); }
static volatile unsigned g_frames; static volatile float g_slow;
struct Reg { u8* a; size_t n; DWORD type, prot, state; };
static DWORD WINAPI mem_watch(void*) {
    static std::vector<Reg> old, cur; double prev = 0; int shots = 0; DeleteFileA("look_mem.log"); double t0 = now(); unsigned lf = 0; double lt = t0;
    for (;; Sleep(250)) {
        cur.clear(); MEMORY_BASIC_INFORMATION m; size_t com = 0, res = 0, big = 0;
        for (u8* p = 0; (size_t)p < 0x7fff0000u && VirtualQuery(p, &m, sizeof m); p = (u8*)m.BaseAddress + m.RegionSize) { if (m.State == MEM_FREE) { if (m.RegionSize > big) big = m.RegionSize; } else { (m.State == MEM_COMMIT ? com : res) += m.RegionSize; if (m.RegionSize >= 4u << 20) { Reg r = { (u8*)m.BaseAddress, m.RegionSize, m.Type, m.Protect, m.State }; cur.push_back(r); } } }
        double used = (com + res) / 1048576.; SYSTEMTIME st; GetLocalTime(&st); double t = now(); unsigned f = g_frames; FILE* o = fopen("look_mem.log", "a"); if (!o) continue;
        fprintf(o, "%02d:%02d:%02d.%03d,%.1f,%.1f,%.1f,%.1f,%.1f\n", st.wHour, st.wMinute, st.wSecond, st.wMilliseconds, t - t0, used, com / 1048576., big / 1048576., (f - lf) / (t - lt)); lf = f; lt = t;
        if (g_slow > 0 && t - t0 > 60) { fprintf(o, "# slow frame %.0f ms, used %+.0f MB\n", g_slow * 1000, used - prev); if (shots < 12 && GetFileAttributesA("look_shot.txt") == INVALID_FILE_ATTRIBUTES) { FILE* q = fopen("look_shot.txt", "w"); if (q) { fprintf(q, "jump_%d.bmp\n", shots); fclose(q); fprintf(o, "# picture jump_%d\n", shots++); } } } g_slow = 0;
        if (prev && used - prev > 24) { fprintf(o, "# jump %+.0f MB, new blocks:", used - prev); for (const Reg& r : cur) { bool had = false; for (const Reg& q : old) if (q.a == r.a && q.n == r.n) had = true; if (!had) fprintf(o, " %p %.1fMB %s %s prot%lx;", (void*)r.a, r.n / 1048576., r.type == MEM_PRIVATE ? "private" : r.type == MEM_MAPPED ? "mapped" : "image", r.state == MEM_COMMIT ? "commit" : "reserve", (unsigned long)r.prot); } fprintf(o, "\n");
            if (t - t0 > 60 && shots < 12 && GetFileAttributesA("look_shot.txt") == INVALID_FILE_ATTRIBUTES) { FILE* q = fopen("look_shot.txt", "w"); if (q) { fprintf(q, "jump_%d.bmp\n", shots++); fclose(q); } } }
        prev = used; old.swap(cur); fclose(o); } }
// ---- one frame's draw calls, for drawing the same view outside the game
typedef HRESULT (WINAPI *dp_t)(IDirect3DDevice9*, D3DPRIMITIVETYPE, UINT, UINT); typedef HRESULT (WINAPI *dip_t)(IDirect3DDevice9*, D3DPRIMITIVETYPE, INT, UINT, UINT, UINT, UINT);
typedef HRESULT (WINAPI *up_t)(IDirect3DDevice9*, D3DPRIMITIVETYPE, UINT, const void*, UINT); typedef HRESULT (WINAPI *iup_t)(IDirect3DDevice9*, D3DPRIMITIVETYPE, UINT, UINT, UINT, const void*, D3DFORMAT, const void*, UINT);
static dp_t g_dp; static dip_t g_dip; static up_t g_up; static iup_t g_iup; static FILE *g_dt, *g_db; static unsigned g_dn; static char g_dpre[260]; static bool g_dwant;
struct TexId { void* p; unsigned crc, w, h, lv; int fmt; }; static std::vector<TexId> g_tex;
static unsigned crc_of(const u8* p, size_t n) { unsigned c = ~0u; while (n--) { c ^= *p++; for (int k = 0; k < 8; k++) c = c >> 1 ^ (0xedb88320u & -(c & 1)); } return ~c; }
static TexId tex_id(IDirect3DBaseTexture9* b) {
    for (const TexId& t : g_tex) if (t.p == b) return t;
    TexId t = { b, 0, 0, 0, 0, 0 }; if (b->GetType() == D3DRTYPE_TEXTURE) { IDirect3DTexture9* x = (IDirect3DTexture9*)b; D3DSURFACE_DESC s; t.lv = x->GetLevelCount(); x->GetLevelDesc(0, &s); t.w = s.Width; t.h = s.Height; t.fmt = s.Format;
        unsigned l = 0; while (l + 1 < t.lv && (s.Width >> l) > 32 && (s.Height >> l) > 32) l++; D3DLOCKED_RECT r; if (s.Pool != D3DPOOL_DEFAULT && !x->LockRect(l, &r, 0, D3DLOCK_READONLY)) { unsigned hh = (s.Height >> l), dxt = s.Format > 0x10000000 ? (hh + 3) / 4 : hh; if (!dxt) dxt = 1; unsigned rows = dxt > 8 ? 8 : dxt; t.crc = crc_of((u8*)r.pBits, r.Pitch * rows); x->UnlockRect(l); } }
    g_tex.push_back(t); return t; }
static void draw_note(IDirect3DDevice9* d, const char* kind, int prim, int base, unsigned minv, unsigned nv, unsigned start, unsigned count, const void* up, unsigned upStride) {
    if (!g_dt) return; FILE* f = g_dt; fprintf(f, "draw %u %s prim %d base %d min %u nv %u start %u count %u", g_dn++, kind, prim, base, minv, nv, start, count);
    IDirect3DVertexBuffer9* vb = 0; UINT off = 0, st = 0; D3DVERTEXBUFFER_DESC vd = {}; if (!up) { d->GetStreamSource(0, &vb, &off, &st); if (vb) vb->GetDesc(&vd); } else st = upStride;
    fprintf(f, " | vb %p off %u stride %u size %u usage %lx pool %d", (void*)vb, off, st, vd.Size, vd.Usage, (int)vd.Pool);
    IDirect3DVertexShader9* vs = 0; IDirect3DPixelShader9* ps = 0; d->GetVertexShader(&vs); d->GetPixelShader(&ps); fprintf(f, " | vs %p ps %p", (void*)vs, (void*)ps); if (ps) { UINT n = 0; ps->GetFunction(0, &n); std::vector<u8> b(n); ps->GetFunction(b.data(), &n); fprintf(f, " pscrc %08x len %u", crc_of(b.data(), n), n); }
    for (int i = 0; i < 3; i++) { IDirect3DBaseTexture9* t = 0; d->GetTexture(i, &t); if (t) { TexId x = tex_id(t); fprintf(f, " | tex%d %08x %ux%u lv%u fmt%x", i, x.crc, x.w, x.h, x.lv, x.fmt); t->Release(); } }
    static const struct { int id; const char* n; } R[] = { {15,"atest"},{24,"aref"},{25,"afunc"},{27,"blend"},{19,"src"},{20,"dst"},{14,"zw"},{23,"zf"},{7,"ze"},{22,"cull"},{28,"fog"},{34,"fogcol"},{35,"fogtab"},{140,"fogvtx"},{36,"fogs"},{37,"foge"},{38,"fogd"},{161,"ms"},{162,"msmask"},{181,"atoc"},{154,"psize"},{168,"cwrite"},{195,"bias"},{60,"tfactor"} };
    fprintf(f, " | state"); for (auto& r : R) { DWORD v = 0; d->GetRenderState((D3DRENDERSTATETYPE)r.id, &v); fprintf(f, " %s=%lx", r.n, v); }
    fprintf(f, " | samp"); for (int i = 1; i <= 12; i++) { DWORD v = 0; d->GetSamplerState(0, (D3DSAMPLERSTATETYPE)i, &v); fprintf(f, " %lx", v); }
    float c[48 * 4]; memset(c, 0, sizeof c); d->GetVertexShaderConstantF(0, c, 48); fprintf(f, " | vc"); for (int i = 0; i < 48; i++) if (c[i * 4] || c[i * 4 + 1] || c[i * 4 + 2] || c[i * 4 + 3]) fprintf(f, " c%d(%.6g %.6g %.6g %.6g)", i, c[i * 4], c[i * 4 + 1], c[i * 4 + 2], c[i * 4 + 3]);
    memset(c, 0, 128); d->GetPixelShaderConstantF(0, c, 8); fprintf(f, " | pc"); for (int i = 0; i < 8; i++) fprintf(f, " (%.6g %.6g %.6g %.6g)", c[i * 4], c[i * 4 + 1], c[i * 4 + 2], c[i * 4 + 3]);
    const u8* src = (const u8*)up; unsigned first = up ? 0 : (unsigned)(base > 0 ? base : 0) + minv, num = nv; bool lock = false; if (num > 60000) num = 60000;
    if (!up && vb && (vd.Usage & D3DUSAGE_DYNAMIC) && num) { void* p = 0; if (!vb->Lock(off + first * st, num * st, &p, D3DLOCK_READONLY | D3DLOCK_NOOVERWRITE) || !vb->Lock(off + first * st, num * st, &p, D3DLOCK_READONLY)) { src = (u8*)p; lock = true; } }
    if (src && g_db) { fprintf(f, " | bytes %ld +%u", ftell(g_db), num * st); fwrite(src, st, num, g_db); } if (lock) vb->Unlock();
    fprintf(f, "\n"); if (vb) vb->Release(); if (vs) vs->Release(); if (ps) ps->Release(); }
static unsigned verts_of(int prim, unsigned n) { return prim == 1 ? n : prim == 2 ? n * 2 : prim == 3 ? n + 1 : prim == 4 ? n * 3 : n + 2; }
static HRESULT WINAPI my_dp(IDirect3DDevice9* d, D3DPRIMITIVETYPE t, UINT s, UINT n) { if (g_dt) draw_note(d, "DP", t, 0, s, verts_of(t, n), 0, n, 0, 0); return g_dp(d, t, s, n); }
static HRESULT WINAPI my_dip(IDirect3DDevice9* d, D3DPRIMITIVETYPE t, INT b, UINT m, UINT nv, UINT s, UINT n) { if (g_dt) draw_note(d, "DIP", t, b, m, nv, s, n, 0, 0); return g_dip(d, t, b, m, nv, s, n); }
static HRESULT WINAPI my_up(IDirect3DDevice9* d, D3DPRIMITIVETYPE t, UINT n, const void* p, UINT st) { if (g_dt) draw_note(d, "UP", t, 0, 0, verts_of(t, n), 0, n, p, st); return g_up(d, t, n, p, st); }
static HRESULT WINAPI my_iup(IDirect3DDevice9* d, D3DPRIMITIVETYPE t, UINT m, UINT nv, UINT n, const void* i, D3DFORMAT f, const void* p, UINT st) { if (g_dt) draw_note(d, "IUP", t, 0, m, nv, 0, n, p, st); return g_iup(d, t, m, nv, n, i, f, p, st); }
static void draws_step(IDirect3DDevice9* d) {
    if (g_dt) { fclose(g_dt); if (g_db) fclose(g_db); g_dt = g_db = 0; DeleteFileA("look_draws.txt"); note("draws done"); if (float* C = car_at()) { char t[200]; sprintf(t, "car at %.4f %.4f %.4f right %.4f %.4f %.4f ahead %.4f %.4f %.4f", C[12], C[13], C[14], C[0], C[1], C[2], C[8], C[9], C[10]); note(t); } void** vt = *(void***)d; DWORD o; VirtualProtect(vt + 81, 16, PAGE_EXECUTE_READWRITE, &o); vt[81] = (void*)g_dp; vt[82] = (void*)g_dip; vt[83] = (void*)g_up; vt[84] = (void*)g_iup; VirtualProtect(vt + 81, 16, o, &o); return; }
    if (!g_dwant) return; g_dwant = false; char p[300]; sprintf(p, "%s.txt", g_dpre); g_dt = fopen(p, "w"); sprintf(p, "%s.bin", g_dpre); g_db = fopen(p, "wb"); g_dn = 0; g_tex.clear(); if (!g_dt) return;
    void** vt = *(void***)d; DWORD o; VirtualProtect(vt + 81, 16, PAGE_EXECUTE_READWRITE, &o); g_dp = (dp_t)vt[81]; g_dip = (dip_t)vt[82]; g_up = (up_t)vt[83]; g_iup = (iup_t)vt[84]; vt[81] = (void*)my_dp; vt[82] = (void*)my_dip; vt[83] = (void*)my_up; vt[84] = (void*)my_iup; VirtualProtect(vt + 81, 16, o, &o); }
// ---- car bodies with a fixed damage value or with the light of the shade: only for the draw call, everything is put back afterwards
static float g_dmg = -1; static bool g_shade, g_carOn; static dip_t g_dip0; static unsigned g_carN;
struct Decl { IDirect3DVertexDeclaration9 *a, *b; }; static std::vector<Decl> g_decl; static IDirect3DVertexBuffer9* g_one; static float g_oneIs = -1;
static IDirect3DVertexDeclaration9* other_decl(IDirect3DDevice9* d, IDirect3DVertexDeclaration9* a) {      // the same, but the colour comes from stream 1
    for (const Decl& x : g_decl) if (x.a == a) return x.b;
    D3DVERTEXELEMENT9 e[MAXD3DDECLLENGTH + 1]; UINT n = 0; Decl x = { a, 0 }; if (!a->GetDeclaration(e, &n)) { for (UINT i = 0; i + 1 < n; i++) if (e[i].Usage == D3DDECLUSAGE_COLOR && !e[i].UsageIndex) { e[i].Stream = 1; e[i].Offset = 0; } 
        for (UINT i = 1; i + 1 < n; i++) for (UINT j = i; j && e[j].Stream < e[j - 1].Stream; j--) { D3DVERTEXELEMENT9 t = e[j]; e[j] = e[j - 1]; e[j - 1] = t; }
        if (d->CreateVertexDeclaration(e, &x.b)) x.b = 0; } if (!x.b) note("damage: no declaration"); g_decl.push_back(x); return x.b; }
static HRESULT WINAPI car_dip(IDirect3DDevice9* d, D3DPRIMITIVETYPE t, INT b, UINT m, UINT nv, UINT s, UINT n) {
    IDirect3DVertexBuffer9* vb = 0; UINT off = 0, st = 0; d->GetStreamSource(0, &vb, &off, &st); if (vb) vb->Release(); IDirect3DBaseTexture9 *t1 = 0, *t2 = 0; bool car = false;
    if (st == 36) { d->GetTexture(1, &t1); d->GetTexture(2, &t2); car = t1 && t2 && t1->GetType() == D3DRTYPE_CUBETEXTURE && t2->GetType() == D3DRTYPE_TEXTURE; if (t1) t1->Release(); if (t2) t2->Release(); }
    if (!car) return g_dip0(d, t, b, m, nv, s, n); g_carN++;
    float vc[24], pc[4]; static const float V[24] = { .0149358f, .0766152f, .00895791f, .153405f, .0127025f, .09629f, .00632032f, .173703f, .0123968f, .113084f, .00493385f, .188748f, 0, 0, 0, 0, .160784f, .157632f, .146913f, .160784f, .128627f, .128627f, .128627f, 0 };
    if (g_shade) { d->GetVertexShaderConstantF(17, vc, 6); d->GetPixelShaderConstantF(2, pc, 1); d->SetVertexShaderConstantF(17, V, 3); d->SetVertexShaderConstantF(21, V + 16, 2); d->SetPixelShaderConstantF(2, V + 16, 1); }
    IDirect3DVertexDeclaration9 *a = 0, *o = 0; IDirect3DVertexBuffer9* v1 = 0; UINT o1 = 0, s1 = 0;
    if (g_dmg >= 0) { if (!g_one) d->CreateVertexBuffer(64, 0, 0, D3DPOOL_MANAGED, &g_one, 0); if (g_one && g_oneIs != g_dmg) { DWORD* q; if (!g_one->Lock(0, 0, (void**)&q, 0)) { for (int i = 0; i < 16; i++) q[i] = (DWORD)(g_dmg * 255 + .5f) << 24; g_one->Unlock(); g_oneIs = g_dmg; } }
        d->GetVertexDeclaration(&a); if (a) o = other_decl(d, a); if (o && g_one) { d->GetStreamSource(1, &v1, &o1, &s1); d->SetVertexDeclaration(o); d->SetStreamSource(1, g_one, 0, 0); } }
    HRESULT h = g_dip0(d, t, b, m, nv, s, n);
    if (o && g_one) { d->SetStreamSource(1, v1, o1, s1); d->SetVertexDeclaration(a); } if (v1) v1->Release(); if (a) a->Release();
    if (g_shade) { d->SetVertexShaderConstantF(17, vc, 6); d->SetPixelShaderConstantF(2, pc, 1); } return h; }
static void car_step(IDirect3DDevice9* d) {      // looked up five times a second; the hook is in place only while one of the two files is there
    float v = -1; FILE* f = fopen("look_damage.txt", "r"); if (f) { if (fscanf(f, "%f", &v) != 1) v = -1; fclose(f); } bool sh = GetFileAttributesA("look_shade.txt") != INVALID_FILE_ATTRIBUTES, on = v >= 0 || sh;
    if (v != g_dmg || sh != g_shade) { char t[100]; sprintf(t, "car bodies: damage %g, shade %d, %u drawn that way before", v, sh, g_carN); note(t); g_carN = 0; } g_dmg = v; g_shade = sh; if (on == g_carOn || g_dt || g_dwant) return;
    void** vt = *(void***)d; DWORD o; VirtualProtect(vt + 82, 4, PAGE_EXECUTE_READWRITE, &o); if (on) { g_dip0 = (dip_t)vt[82]; vt[82] = (void*)car_dip; } else if (vt[82] == (void*)car_dip) vt[82] = (void*)g_dip0; VirtualProtect(vt + 82, 4, o, &o); g_carOn = on; }
// ---- pictures without the interface: after the last full-screen pass (no vertex shader) the game only draws its overlay, as indexed pieces out of the moving buffer
static bool g_nohud, g_post; static dp_t g_dpH; static dip_t g_dipH; static unsigned g_hudN;
static HRESULT WINAPI hud_dp(IDirect3DDevice9* d, D3DPRIMITIVETYPE t, UINT s, UINT n) { IDirect3DVertexShader9* v = 0; d->GetVertexShader(&v); if (v) v->Release(); else g_post = true; return g_dpH(d, t, s, n); }
static HRESULT WINAPI hud_dip(IDirect3DDevice9* d, D3DPRIMITIVETYPE t, INT b, UINT m, UINT nv, UINT s, UINT n) {
    if (g_post) { IDirect3DVertexBuffer9* vb = 0; UINT o, st = 0; D3DVERTEXBUFFER_DESC c = {}; d->GetStreamSource(0, &vb, &o, &st); if (vb) { vb->GetDesc(&c); vb->Release(); } if (c.Usage & D3DUSAGE_DYNAMIC) { g_hudN++; return D3D_OK; } }
    return g_dipH(d, t, b, m, nv, s, n); }
static void hud_step(IDirect3DDevice9* d) { bool on = GetFileAttributesA("look_nohud.txt") != INVALID_FILE_ATTRIBUTES; if (on == g_nohud || g_dt || g_dwant || g_carOn) return;
    void** vt = *(void***)d; DWORD o; VirtualProtect(vt + 81, 8, PAGE_EXECUTE_READWRITE, &o); if (on) { g_dpH = (dp_t)vt[81]; g_dipH = (dip_t)vt[82]; vt[81] = (void*)hud_dp; vt[82] = (void*)hud_dip; } else { if (vt[81] == (void*)hud_dp) vt[81] = (void*)g_dpH; if (vt[82] == (void*)hud_dip) vt[82] = (void*)g_dipH; }
    VirtualProtect(vt + 81, 8, o, &o); g_nohud = on; char t[80]; sprintf(t, "interface %s, %u pieces left out", on ? "off" : "on", g_hudN); note(t); g_hudN = 0; }
typedef HRESULT (WINAPI *present_t)(IDirect3DDevice9*, const RECT*, const RECT*, HWND, const RGNDATA*); static present_t g_present;
static HRESULT WINAPI my_present(IDirect3DDevice9* d, const RECT* a, const RECT* b, HWND w, const RGNDATA* r) {
    static UINT told; IDirect3DSurface9* b0 = 0; D3DSURFACE_DESC s0; if (!d->GetBackBuffer(0, 0, D3DBACKBUFFER_TYPE_MONO, &b0)) { if (!b0->GetDesc(&s0) && s0.Width != told) { told = s0.Width; char t[80]; sprintf(t, "back buffer %ux%u ms%d", s0.Width, s0.Height, (int)s0.MultiSampleType); note(t); } b0->Release(); }
    g_post = false; double t = now(), dt = t - g_last; g_last = t; g_frames++; if (dt > .15 && dt < 30 && dt > g_slow) g_slow = (float)dt; gpu_end(d); static double c0; double c1 = cpu_ms(); if ((g_timing || (g_fly && g_flyFrame))) g_cpu.push_back((float)(c1 - c0)); c0 = c1;
    if (g_fly) { if (g_flyFrame) g_ms.push_back((float)(dt * 1000)); double step = g_flyEvery ? 1 / 60. : dt; g_flyPos += g_flySpeed * step;
        if (g_flyEvery && g_flyFrame % g_flyEvery == 0) { char p[300]; sprintf(p, "%s%05u.bmp", g_flyPrefix, g_flyFrame / g_flyEvery); shot(d, p); } g_flyFrame++;
        if (g_flyPos >= g_len.back() - 15) { g_fly = false; report(d); g_ms.clear(); note("fly done"); DeleteFileA("look_fly.txt"); } }
    else if (g_timing) { g_ms.push_back((float)(dt * 1000)); if (t > g_until) { g_timing = false; report(d); g_ms.clear(); DeleteFileA("look_time.txt"); } }
    static double look; static bool pend; static char pth[260];
    cells_step();
    if (pend) { pend = false; shot(d, pth); DeleteFileA("look_shot.txt"); }
    draws_step(d);
    if (t - look > 0.2) { look = t; FILE* f; car_step(d); hud_step(d);
        if (!g_dt && (f = fopen("look_draws.txt", "r"))) { if (fgets(g_dpre, 250, f)) { g_dpre[strcspn(g_dpre, "\r\n")] = 0; g_dwant = g_dpre[0] != 0; } fclose(f); }
        if ((f = fopen("look_cam.txt", "r"))) { float v[6]; char w[8] = ""; if (fscanf(f, "%f %f %f %f %f %f %7s", v, v + 1, v + 2, v + 3, v + 4, v + 5, w) >= 6) { memcpy(g_at, v, 24); g_on = true; g_rel = !strcmp(w, "car"); } fclose(f); } else g_on = g_rel = false;
        g_hold = GetFileAttributesA("look_hold.txt") != INVALID_FILE_ATTRIBUTES;
        if ((f = fopen("look_shot.txt", "r"))) { if (fgets(pth, 260, f)) { pth[strcspn(pth, "\r\n")] = 0; pend = pth[0] != 0; } fclose(f); }
        if (!g_timing && !g_fly && (f = fopen("look_time.txt", "r"))) { float s = 0; if (fscanf(f, "%f %99s", &s, g_label) == 2) { g_timing = true; g_until = t + s; g_ms.clear(); g_gpu.clear(); g_cpu.clear(); } fclose(f); }
        if (!g_timing && !g_fly && !g_spin && (f = fopen("look_spin.txt", "r"))) { float s = 0; int n = fscanf(f, "%f %99s", &s, g_spinLabel); fclose(f); if (n == 2 && s > 0 && (f = fopen("look_path.txt", "r"))) { g_path.clear(); g_len.clear(); P3 p; double L = 0; while (fscanf(f, "%f %f %f", &p.x, &p.y, &p.z) == 3) { if (g_path.size()) { P3 q = g_path.back(); double dx = p.x - q.x, dy = p.y - q.y, dz = p.z - q.z; L += sqrt(dx * dx + dy * dy + dz * dz); } g_path.push_back(p); g_len.push_back(L); } fclose(f); if (g_path.size() > 2) { g_spinStep = s; g_spinN = g_spinMost = 0; g_spin = true; } } }
        if (!g_timing && !g_fly && (f = fopen("look_fly.txt", "r"))) { float s = 0; g_flyEvery = 0; g_flyPrefix[0] = 0; int n = fscanf(f, "%f %99s %d %199s", &s, g_label, &g_flyEvery, g_flyPrefix); fclose(f); if (n < 4) g_flyEvery = 0;
            if (n >= 2 && (f = fopen("look_path.txt", "r"))) { g_path.clear(); g_len.clear(); P3 p; double L = 0; while (fscanf(f, "%f %f %f", &p.x, &p.y, &p.z) == 3) { if (g_path.size()) { P3 q = g_path.back(); double dx = p.x - q.x, dy = p.y - q.y, dz = p.z - q.z; L += sqrt(dx * dx + dy * dy + dz * dz); } g_path.push_back(p); g_len.push_back(L); } fclose(f);
                if (g_path.size() > 2) { g_flySpeed = s; g_flyPos = 0; g_flyFrame = 0; g_ms.clear(); g_gpu.clear(); g_cpu.clear(); g_fly = true; } } } }
    HRESULT hr = g_present(d, a, b, w, r); gpu_begin(); return hr;
}
static DWORD WINAPI wait_device(void*) {
    IDirect3DDevice9** pd = (IDirect3DDevice9**)VA_DEVICE; while (!readable(pd) || !*pd) Sleep(50); Sleep(300);
    void** vt = *(void***)*pd; DWORD o; if (VirtualProtect(vt + 17, 4, PAGE_EXECUTE_READWRITE, &o)) { g_present = (present_t)vt[17]; vt[17] = (void*)my_present; VirtualProtect(vt + 17, 4, o, &o); note("present hooked"); } return 0; }
static void cells_hook() {      // the five bytes behind the call that fills the list: ecx = its start, edx = its end
    static const u8 old[] = { 0x8B,0x4E,0x04, 0x8B,0x16, 0x2B,0xD1, 0xC1,0xEA,0x03 }; u8* p = (u8*)0x595036; if (memcmp(p, old, 10)) { note("cells: other code"); return; }
    static const u8 c[] = { 0x8B,0x4E,0x04, 0x8B,0x16, 0x50, 0x8B,0xC2, 0x2B,0xC1, 0xC1,0xE8,0x03, 0x3B,0x05,0,0,0,0, 0x76,0x05, 0xA3,0,0,0,0, 0x58, 0xC3 }; u8* s = (u8*)VirtualAlloc(0, 64, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE); memcpy(s, c, sizeof c); *(unsigned**)(s + 15) = &g_cells; *(unsigned**)(s + 22) = &g_cells;
    DWORD o; VirtualProtect(p, 5, PAGE_EXECUTE_READWRITE, &o); p[0] = 0xE8; *(int*)(p + 1) = (int)s - (int)(p + 5); VirtualProtect(p, 5, o, &o); note("cells counted"); }
static void cells_step() {      // once per frame: g_cells is the largest list of the frame
    unsigned c = g_cells; g_cells = 0; if (c > g_cellsMost) { static unsigned told; g_cellsMost = c; if (c > told + 24) { told = c; char t[80]; sprintf(t, "cells in view: %u", c); note(t); } } if (g_fly || g_timing) g_cl.push_back((float)c);
    if (g_spin) { if (c > g_spinMost) { g_spinMost = c; g_spinAt[0] = g_spinN / 24; g_spinAt[1] = g_spinN / 3 % 8; } if (g_spinStep * (++g_spinN / 24) >= g_len.back() - 15) { char t[200]; sprintf(t, "%s: most cells in view in 8 directions %u of 1024, at %.0f m, direction %u; %u views; most since start %u", g_spinLabel, g_spinMost, g_spinStep * g_spinAt[0], g_spinAt[1], g_spinN / 3, g_cellsMost); note(t); g_spin = false; DeleteFileA("look_spin.txt"); } } }
static int g_sizeW, g_sizeH; typedef HRESULT (WINAPI *enum_t)(IDirect3D9*, UINT, D3DFORMAT, UINT, D3DDISPLAYMODE*); static enum_t g_enum;
static HRESULT WINAPI my_enum(IDirect3D9* d, UINT a, D3DFORMAT f, UINT i, D3DDISPLAYMODE* m) { HRESULT r = g_enum(d, a, f, i, m); if (!r && m && m->Width == 2560 && m->Height == 1440) { m->Width = g_sizeW; m->Height = g_sizeH; } return r; }
static IDirect3D9* WINAPI my_create(UINT v) {
    IDirect3D9* d = (*(IDirect3D9* (WINAPI**)(UINT))0x6523bc)(v); if (!d) return d; void** vt = *(void***)d; DWORD o;
    if (vt[7] != (void*)my_enum && VirtualProtect(vt + 7, 4, PAGE_EXECUTE_READWRITE, &o)) { g_enum = (enum_t)vt[7]; vt[7] = (void*)my_enum; VirtualProtect(vt + 7, 4, o, &o); note("mode list changed"); } return d; }
static void size_hook() {
    FILE* f = fopen("look_size.txt", "r"); if (!f) return; int n = fscanf(f, "%d %d", &g_sizeW, &g_sizeH); fclose(f); u8* p = (u8*)0x5a5869; if (n != 2 || p[0] != 0xE8 || *(int*)(p + 1) != 0x5ffa80 - 0x5a586e) { note("size not changed"); return; }
    DWORD o; VirtualProtect(p, 5, PAGE_EXECUTE_READWRITE, &o); *(int*)(p + 1) = (int)my_create - 0x5a586e; VirtualProtect(p, 5, o, &o); }
static void hooks() {
    cells_hook(); size_hook();
    static const u8 sig[] = { 0x81, 0xEC, 0x04, 0x02, 0, 0, 0x53, 0x55 }; if (memcmp((void*)VA_NODE_UPDATE, sig, 8) || *(unsigned*)VA_SETVIEW_SLOT != VA_SETVIEW) { note("other code or freelook loaded: no camera"); return; }
    u8* s = (u8*)VirtualAlloc(0, 256, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE); DWORD o;
    static const u8 w[] = { 0xFF,0x74,0x24,0x04, 0xE8,0,0,0,0, 0x9C,0x60, 0xFF,0x15,0,0,0,0, 0x61,0x9D, 0xC2,0x04,0 }; memcpy(s, w, sizeof w); *(int*)(s + 5) = 0x18 - 9; *(unsigned*)(s + 0xd) = (unsigned)(s + 0x30); memcpy(s + 0x18, sig, 6); s[0x1e] = 0xE9; *(int*)(s + 0x1f) = (int)(VA_NODE_UPDATE + 6) - (int)(s + 0x23); *(void**)(s + 0x30) = (void*)node_post;
    static const u8 v[] = { 0x9C,0x60, 0xFF,0x74,0x24,0x08, 0xFF,0x74,0x24,0x2C, 0xFF,0x74,0x24,0x2C, 0xFF,0x15,0,0,0,0, 0x83,0xC4,0x0C, 0x89,0x44,0x24,0x28, 0x61,0x9D, 0xFF,0x25,0,0,0,0 }; u8* q = s + 64; memcpy(q, v, sizeof v); *(unsigned*)(q + 0x10) = (unsigned)(q + 0x30); *(unsigned*)(q + 0x1f) = (unsigned)(q + 0x34); *(void**)(q + 0x30) = (void*)view_pre; *(unsigned*)(q + 0x34) = VA_SETVIEW;
    u8* p = (u8*)VA_NODE_UPDATE; VirtualProtect(p, 6, PAGE_EXECUTE_READWRITE, &o); p[0] = 0xE9; *(int*)(p + 1) = (int)s - (int)(p + 5); p[5] = 0x90; VirtualProtect(p, 6, o, &o);
    VirtualProtect((void*)VA_SETVIEW_SLOT, 4, PAGE_READWRITE, &o); *(u8**)VA_SETVIEW_SLOT = q; VirtualProtect((void*)VA_SETVIEW_SLOT, 4, o, &o);
    p = (u8*)0x45da1f; if (GetFileAttributesA("look_solo.txt") != INVALID_FILE_ATTRIBUTES && p[0] == 0x8b) { VirtualProtect(p, 4, PAGE_EXECUTE_READWRITE, &o); p[0] = 0x31; p[1] = 0xc0; p[2] = 0x40; p[3] = 0x90; VirtualProtect(p, 4, o, &o); note("solo"); }
}
BOOL WINAPI DllMain(HINSTANCE i, DWORD r, LPVOID) { if (r == DLL_PROCESS_ATTACH) { DisableThreadLibraryCalls(i); DeleteFileA("look.log"); hooks(); CreateThread(0, 0, wait_device, 0, 0, 0); CreateThread(0, 65536, mem_watch, 0, STACK_SIZE_PARAM_IS_A_RESERVATION, 0); } return TRUE; }
