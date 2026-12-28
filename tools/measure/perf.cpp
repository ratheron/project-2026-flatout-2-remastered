// TEST COPIES ONLY: writes down how long every frame takes, what the game's main thread did in it, which files were read and
// which textures were made meanwhile. perf.go starts a recording, perf.stop writes it to perf.csv + reads.csv (nothing is written while it records).
#include <windows.h>
#include <d3d9.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <mmdeviceapi.h>
#include <audiopolicy.h>
struct Fr { unsigned at, us, present; unsigned long long cyc; unsigned tex, texkb, reads, readkb, readus; int race, lap, state; unsigned newtex, newkb, maxdraw, drawus, var, hook, nodes, evals; float cam[6]; }; static bool light; static volatile unsigned* ab; static volatile float* cam;
static volatile LONG on; struct Rd { unsigned at, us, bytes; int main, file; unsigned off; };
struct Fl { HANDLE h; char name[120]; }; static Fl fl[128]; static volatile LONG fln;
static int file_of(HANDLE h, unsigned off) { for (int i = fln - 1; i >= 0; i--) if (fl[i].h == h) { if (off) return i; break; } DWORD e = GetLastError(); char b[300]; if (!GetFinalPathNameByHandleA(h, b, sizeof b, 0)) strcpy(b, "?"); b[299] = 0; int n = strlen(b); const char* s = b + (n > 119 ? n - 119 : 0);
    for (int i = fln - 1; i >= 0; i--) if (fl[i].h == h && !strcmp(fl[i].name, s)) return i; int i = InterlockedIncrement(&fln) - 1; if (i >= 128) { fln = 128; return 127; } strcpy(fl[i].name, s); fl[i].h = h; SetLastError(e); return i; }
// where the main thread is while a frame takes long: every few ms its instruction pointer and the return addresses on its stack
struct Sp { unsigned at, since, pc, n, ret[22]; }; static Sp* sp; static volatile LONG sn; static const int SM = 8000; static HANDLE mainH; static volatile unsigned lastP; struct Mo { unsigned a, b; char name[40]; }; static Mo mo[200]; static int mon;
typedef BOOL (WINAPI *enum_t)(HANDLE, HMODULE*, DWORD, LPDWORD);
static void modules() { enum_t f = (enum_t)GetProcAddress(GetModuleHandleA("kernel32.dll"), "K32EnumProcessModules"); static HMODULE m[200]; DWORD n = 0; mon = 0; if (!f || !f(GetCurrentProcess(), m, sizeof m, &n)) return; n /= 4; if (n > 200) n = 200;
    for (DWORD i = 0; i < n; i++) { char b[300]; if (!GetModuleFileNameA(m[i], b, 300)) continue; b[299] = 0; char* s = strrchr(b, 92); s = s ? s + 1 : b; s[39 < strlen(s) ? 39 : strlen(s)] = 0; IMAGE_NT_HEADERS* h = (IMAGE_NT_HEADERS*)((char*)m[i] + ((IMAGE_DOS_HEADER*)m[i])->e_lfanew); mo[mon].a = (unsigned)(uintptr_t)m[i]; mo[mon].b = mo[mon].a + h->OptionalHeader.SizeOfImage; strcpy(mo[mon].name, s); mon++; } }
static unsigned us();
static DWORD WINAPI stacks(LPVOID) { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL); static unsigned st[2048];
    for (;; Sleep(6)) { if (!on || light || !mainH || !lastP || sn >= SM) continue; unsigned n = us(), d = n - lastP; if (d < 45000 || d > 3000000) continue; CONTEXT c; memset(&c, 0, sizeof c); c.ContextFlags = CONTEXT_CONTROL; if (SuspendThread(mainH) == (DWORD)-1) continue; SIZE_T got = 0;
        if (GetThreadContext(mainH, &c)) { MEMORY_BASIC_INFORMATION i; if (VirtualQuery((void*)(uintptr_t)c.Esp, &i, sizeof i)) { got = (char*)i.BaseAddress + i.RegionSize - (char*)(uintptr_t)c.Esp; if (got > sizeof st) got = sizeof st; if (!ReadProcessMemory(GetCurrentProcess(), (void*)(uintptr_t)c.Esp, st, got, &got)) got = 0; } }
        ResumeThread(mainH); Sp& s = sp[sn]; s.at = n; s.since = d; s.pc = c.Eip; s.n = 0; for (unsigned k = 0; k < got / 4 && s.n < 22; k++) { unsigned v = st[k]; bool in = false; for (int m = 0; m < mon; m++) if (v > mo[m].a + 0x1000 && v < mo[m].b) { in = true; break; } if (!in) continue; unsigned char q[6]; SIZE_T z; if (!ReadProcessMemory(GetCurrentProcess(), (void*)(uintptr_t)(v - 6), q, 6, &z)) continue; if (q[1] == 0xe8 || q[0] == 0xff || (q[4] == 0xff && (q[5] & 0x30) == 0x10) || (q[3] == 0xff && (q[4] & 0x38) == 0x10)) s.ret[s.n++] = v; }
        sn++; } }
static Fr* fr; static volatile LONG fn; static Rd* rd; static volatile LONG rn; static const int FM = 60000, RM = 120000;
static DWORD mainT; static LARGE_INTEGER q0, qf; static volatile LONG tex, texkb, reads, readkb, readus;
static unsigned us() { LARGE_INTEGER t; QueryPerformanceCounter(&t); return (unsigned)((t.QuadPart - q0.QuadPart) * 1000 / (qf.QuadPart / 1000)); }
typedef HRESULT (STDMETHODCALLTYPE *present_t)(IDirect3DDevice9*, const RECT*, const RECT*, HWND, const RGNDATA*); static present_t g_present;
typedef HRESULT (STDMETHODCALLTYPE *tex_t)(IDirect3DDevice9*, UINT, UINT, UINT, DWORD, D3DFORMAT, D3DPOOL, IDirect3DTexture9**, HANDLE*); static tex_t g_tex;
typedef HRESULT (STDMETHODCALLTYPE *create_t)(IDirect3D9*, UINT, D3DDEVTYPE, HWND, DWORD, D3DPRESENT_PARAMETERS*, IDirect3DDevice9**); static create_t g_create;
typedef IDirect3D9* (WINAPI *d3d_t)(UINT); static d3d_t g_d3d;
typedef BOOL (WINAPI *read_t)(HANDLE, LPVOID, DWORD, LPDWORD, LPOVERLAPPED); static read_t g_read;
typedef HRESULT (STDMETHODCALLTYPE *settex_t)(IDirect3DDevice9*, DWORD, IDirect3DBaseTexture9*); static settex_t g_settex;
typedef HRESULT (STDMETHODCALLTYPE *dp_t)(IDirect3DDevice9*, D3DPRIMITIVETYPE, UINT, UINT); static dp_t g_dp;
typedef HRESULT (STDMETHODCALLTYPE *dip_t)(IDirect3DDevice9*, D3DPRIMITIVETYPE, INT, UINT, UINT, UINT, UINT); static dip_t g_dip;
// first use: the first SetTexture of a texture since it was made (the graphics card gets a managed texture only with the first draw call that uses it)
struct Fu { unsigned at, frame, kb, drawus; unsigned short w, h, lv, pool; unsigned fmt; unsigned char sig[32]; }; static Fu* fu; static volatile LONG un; static const int UM = 20000; static LONG open1 = -1; static unsigned newtex, newkb, maxdraw, drawus; static ULONG64 usedkb; static unsigned usedn;
static const unsigned HM = 65536; static void** seen; static unsigned hsh(void* p) { return ((unsigned)(uintptr_t)p >> 3) * 2654435761u >> 16; }
static bool known(void* p) { for (unsigned i = hsh(p), n = 0; n < 512; i++, n++) { void*& s = seen[i & (HM - 1)]; if (s == p) return true; if (!s) { s = p; return false; } } return true; }
static void forget(void* p) { for (unsigned i = hsh(p), n = 0; n < 512; i++, n++) { void*& s = seen[i & (HM - 1)]; if (s == p) { s = (void*)1; return; } if (!s) return; } }
struct Mm { unsigned at, commit, priv, mapped, wc, freemb, big, maxwc, faults, iokb, ios; }; static Mm* mm; static volatile LONG mn; static const int MMAX = 6000;
static DWORD WINAPI memlog(LPVOID) {      // address space every 0.3 s
    for (;; Sleep(300)) { if (!on || light || mn >= MMAX) continue; Mm m; memset(&m, 0, sizeof m); unsigned long long c = 0, p = 0, a = 0, w = 0, f = 0, b = 0, x = 0; MEMORY_BASIC_INFORMATION i; char* q = 0; m.at = us();
        while (VirtualQuery(q, &i, sizeof i) == sizeof i) { if (i.State == MEM_FREE) { f += i.RegionSize; if (i.RegionSize > b) b = i.RegionSize; } else if (i.State == MEM_COMMIT) { c += i.RegionSize; if (i.Type == MEM_PRIVATE) p += i.RegionSize; else if (i.Type == MEM_MAPPED) a += i.RegionSize; if (i.Protect & PAGE_WRITECOMBINE) { w += i.RegionSize; if (i.RegionSize > x) x = i.RegionSize; } } char* z = (char*)i.BaseAddress + i.RegionSize; if (z <= q) break; q = z; }
        m.commit = c >> 10; m.priv = p >> 10; m.mapped = a >> 10; m.wc = w >> 10; m.freemb = f >> 10; m.big = b >> 10; m.maxwc = x >> 10; { IO_COUNTERS o; GetProcessIoCounters(GetCurrentProcess(), &o); m.iokb = (unsigned)(o.ReadTransferCount >> 10); m.ios = (unsigned)o.ReadOperationCount; struct { DWORD cb, faults; SIZE_T a[8]; } k; k.cb = sizeof k; typedef BOOL (WINAPI *mi_t)(HANDLE, void*, DWORD); static mi_t mi = (mi_t)GetProcAddress(GetModuleHandleA("kernel32.dll"), "K32GetProcessMemoryInfo"); if (mi && mi(GetCurrentProcess(), &k, sizeof k)) m.faults = k.faults; } mm[mn] = m; mn++; }
}
static void* swap(void** v, void* n) { DWORD o; void* r = *v; if (r == n) return NULL; VirtualProtect(v, 4, PAGE_READWRITE, &o); *v = n; VirtualProtect(v, 4, o, &o); return r; }
static HRESULT STDMETHODCALLTYPE my_present(IDirect3DDevice9* d, const RECT* a, const RECT* b, HWND h, const RGNDATA* r) {
    static unsigned last; static ULONG64 cl; unsigned t0 = us(); HRESULT x = g_present(d, a, b, h, r); unsigned t1 = us(); lastP = t1; if (!mainT) { mainT = GetCurrentThreadId(); DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &mainH, 0, FALSE, DUPLICATE_SAME_ACCESS); } ULONG64 c = 0; QueryThreadCycleTime(GetCurrentThread(), &c);
    if (on && fn < FM) { Fr& f = fr[fn]; f.at = t1; f.us = t1 - last; f.present = t1 - t0; f.cyc = c - cl; f.tex = InterlockedExchange(&tex, 0); f.texkb = InterlockedExchange(&texkb, 0); f.reads = InterlockedExchange(&reads, 0); f.readkb = InterlockedExchange(&readkb, 0); f.readus = InterlockedExchange(&readus, 0);
        f.race = f.lap = f.state = -1; unsigned char* g = *(unsigned char**)0x8e8410; if (g) { f.state = *(int*)(g + 0x91c); unsigned char* host = *(unsigned char**)(g + 0x9b8); if (host && f.state == 8) { f.race = *(int*)(host + 0x2087c); unsigned char** pl = *(unsigned char***)(host + 0x14); if (pl && *pl) f.lap = *(int*)(*pl + 0x488); } }
        f.newtex = newtex; f.newkb = newkb; f.maxdraw = maxdraw; f.drawus = drawus; if (ab) { f.var = ab[0]; f.hook = ab[1]; f.nodes = ab[2]; f.evals = ab[3]; ab[1] = ab[2] = ab[3] = 0; } if (cam) for (int k = 0; k < 6; k++) f.cam[k] = cam[k]; newtex = newkb = maxdraw = drawus = 0; fn++; }
    last = t1; cl = c; return x;
}
static HRESULT STDMETHODCALLTYPE my_tex(IDirect3DDevice9* d, UINT w, UINT h, UINT l, DWORD u, D3DFORMAT f, D3DPOOL p, IDirect3DTexture9** t, HANDLE* s) { InterlockedIncrement(&tex); InterlockedExchangeAdd(&texkb, w * h / 1024); HRESULT r = g_tex(d, w, h, l, u, f, p, t, s); if (SUCCEEDED(r) && t && *t) forget(*t); return r; }
static HRESULT STDMETHODCALLTYPE my_settex(IDirect3DDevice9* d, DWORD s, IDirect3DBaseTexture9* b) {
    if (b && !known(b) && b->GetType() == D3DRTYPE_TEXTURE) { IDirect3DTexture9* t = (IDirect3DTexture9*)b; D3DSURFACE_DESC e; if (SUCCEEDED(t->GetLevelDesc(0, &e)) && !(e.Usage & (D3DUSAGE_RENDERTARGET | D3DUSAGE_DEPTHSTENCIL))) {
        unsigned lv = t->GetLevelCount(), bpp = e.Format == D3DFMT_DXT1 ? 4 : e.Format == D3DFMT_DXT3 || e.Format == D3DFMT_DXT5 || e.Format == D3DFMT_L8 || e.Format == D3DFMT_A8 ? 8 : e.Format == D3DFMT_R5G6B5 || e.Format == D3DFMT_A1R5G5B5 || e.Format == D3DFMT_A4R4G4B4 ? 16 : 32; unsigned kb = e.Width * e.Height / 1024 * bpp / 8; if (lv > 1) kb = kb * 4 / 3; usedkb += kb; usedn++;
        if (on) { newtex++; newkb += kb; LONG i = un; if (i < UM) { Fu& f = fu[i]; memset(&f, 0, sizeof f); f.at = us(); f.frame = fn; f.kb = kb; f.w = e.Width; f.h = e.Height; f.lv = lv; f.pool = e.Pool; f.fmt = e.Format; for (unsigned k = 0; k < lv; k++) if (e.Width >> k == 16) { D3DLOCKED_RECT q; if (e.Pool == D3DPOOL_MANAGED && SUCCEEDED(t->LockRect(k, &q, 0, D3DLOCK_READONLY))) { memcpy(f.sig, q.pBits, 32); t->UnlockRect(k); } } if (open1 < 0) open1 = i; un = i + 1; } } } }
    return g_settex(d, s, b);
}
static inline void drawn(unsigned t0) { unsigned x = us() - t0; drawus += x; if (x > maxdraw) maxdraw = x; if (open1 >= 0) { for (LONG i = open1; i < un; i++) fu[i].drawus = x; open1 = -1; } }
static HRESULT STDMETHODCALLTYPE my_dp(IDirect3DDevice9* d, D3DPRIMITIVETYPE p, UINT a, UINT b) { if (!on) return g_dp(d, p, a, b); unsigned t = us(); HRESULT r = g_dp(d, p, a, b); drawn(t); return r; }
static HRESULT STDMETHODCALLTYPE my_dip(IDirect3DDevice9* d, D3DPRIMITIVETYPE p, INT a, UINT b, UINT c, UINT e, UINT f) { if (!on) return g_dip(d, p, a, b, c, e, f); unsigned t = us(); HRESULT r = g_dip(d, p, a, b, c, e, f); drawn(t); return r; }
static HRESULT STDMETHODCALLTYPE my_create(IDirect3D9* o, UINT a, D3DDEVTYPE t, HWND w, DWORD f, D3DPRESENT_PARAMETERS* p, IDirect3DDevice9** d) {
    HRESULT r = g_create(o, a, t, w, f, p, d); FILE* l = fopen("perf.log", "a");
    if (l) { fprintf(l, "device %08lx: %ux%u windowed %d interval %x msaa %d/%lu buffers %u flags %lx\n", r, p->BackBufferWidth, p->BackBufferHeight, p->Windowed, p->PresentationInterval, p->MultiSampleType, p->MultiSampleQuality, p->BackBufferCount, f); fclose(l); }
    if (SUCCEEDED(r)) { void** v = *(void***)*d; if (void* x = swap(v + 17, (void*)my_present)) g_present = (present_t)x; if (void* x = swap(v + 23, (void*)my_tex)) g_tex = (tex_t)x; if (!light) { if (void* x = swap(v + 65, (void*)my_settex)) g_settex = (settex_t)x; if (void* x = swap(v + 81, (void*)my_dp)) g_dp = (dp_t)x; if (void* x = swap(v + 82, (void*)my_dip)) g_dip = (dip_t)x; } }
    return r;
}
static IDirect3D9* WINAPI my_d3d(UINT v) { IDirect3D9* o = g_d3d(v); if (o) if (void* x = swap(*(void***)o + 16, (void*)my_create)) g_create = (create_t)x; return o; }
static BOOL WINAPI my_read(HANDLE h, LPVOID b, DWORD n, LPDWORD got, LPOVERLAPPED ov) {
    unsigned off = on ? (ov ? ov->Offset : SetFilePointer(h, 0, 0, FILE_CURRENT)) : 0; unsigned t = us(); BOOL r = g_read(h, b, n, got, ov); DWORD e = GetLastError(); unsigned d = us() - t;
    if (on) { bool m = GetCurrentThreadId() == mainT; if (m) { InterlockedIncrement(&reads); InterlockedExchangeAdd(&readkb, n / 1024); InterlockedExchangeAdd(&readus, d); } LONG i = InterlockedIncrement(&rn) - 1; if (i < RM) { rd[i].at = t; rd[i].us = d; rd[i].bytes = n; rd[i].main = m; rd[i].off = off; rd[i].file = file_of(h, off); } }
    SetLastError(e); return r;
}
static bool imp(HMODULE m, const char* dll, const char* fn_, void* my, void** old) {
    unsigned char* b = (unsigned char*)m; IMAGE_NT_HEADERS* nt = (IMAGE_NT_HEADERS*)(b + ((IMAGE_DOS_HEADER*)b)->e_lfanew); DWORD rva = nt->OptionalHeader.DataDirectory[1].VirtualAddress; void* real = (void*)GetProcAddress(GetModuleHandleA(dll), fn_);
    if (!real || !rva) return false; bool ok = false;
    for (IMAGE_IMPORT_DESCRIPTOR* d = (IMAGE_IMPORT_DESCRIPTOR*)(b + rva); d->Name; d++) for (void** t = (void**)(b + d->FirstThunk); *t; t++) if (*t == real) { *old = swap(t, my); ok = true; }
    return ok;
}
static bool mute() {      // this copy makes no sound in the room; the game itself plays as always
    IMMDeviceEnumerator* e = 0; IMMDevice* d = 0; IAudioSessionManager* m = 0; ISimpleAudioVolume* v = 0; static const GUID CE = {0xBCDE0395,0xE52F,0x467C,{0x8E,0x3D,0xC4,0x57,0x92,0x91,0x69,0x2E}}, IE = {0xA95664D2,0x9614,0x4F35,{0xA7,0x46,0xDE,0x8D,0xB6,0x36,0x17,0xE6}}, IM = {0xBFA971F1,0x4D5E,0x40BB,{0x93,0x5E,0x96,0x70,0x39,0xBF,0xBE,0xE4}};
    bool ok = SUCCEEDED(CoCreateInstance(CE, 0, CLSCTX_ALL, IE, (void**)&e)) && SUCCEEDED(e->GetDefaultAudioEndpoint(eRender, eConsole, &d)) && SUCCEEDED(d->Activate(IM, CLSCTX_ALL, 0, (void**)&m)) && SUCCEEDED(m->GetSimpleAudioVolume(0, 0, &v)) && SUCCEEDED(v->SetMute(TRUE, 0)); BOOL b = 0; if (v) { v->GetMute(&b); v->Release(); } if (m) m->Release(); if (d) d->Release(); if (e) e->Release(); return ok && b;
}
struct Pr { unsigned at, us; int hi; }; static Pr* pr; static volatile LONG pn; static const int PM = 20000; static volatile LONG wakes[2];
static DWORD WINAPI probe(LPVOID hi) {      // wakes every 10 ms like a sound mixer and notes when it got the CPU late
    SetThreadPriority(GetCurrentThread(), hi ? THREAD_PRIORITY_HIGHEST : THREAD_PRIORITY_NORMAL); unsigned t = us();
    for (;;) { Sleep(10); unsigned n = us(); if (on) { InterlockedIncrement(&wakes[hi ? 1 : 0]); if (n - t > 30000) { LONG i = InterlockedIncrement(&pn) - 1; if (i < PM) { pr[i].at = n; pr[i].us = n - t; pr[i].hi = hi ? 1 : 0; } } } t = n; }
}
typedef BOOL (WINAPI *mem_t)(HANDLE, void*, DWORD); struct MC { DWORD cb, faults; SIZE_T a[8]; };
static void counters(const char* w) {      // everything the whole process has read and every page fault so far
    IO_COUNTERS c; MC m; memset(&m, 0, sizeof m); m.cb = sizeof m; GetProcessIoCounters(GetCurrentProcess(), &c); mem_t f = (mem_t)GetProcAddress(GetModuleHandleA("kernel32.dll"), "K32GetProcessMemoryInfo"); if (f) f(GetCurrentProcess(), &m, sizeof m);
    if (FILE* l = fopen("perf.log", "a")) { fprintf(l, "%s at %u: reads %I64u, %I64u KB, page faults %lu, probe wakes %ld normal %ld high\n", w, us(), c.ReadOperationCount, c.ReadTransferCount / 1024, m.faults, wakes[0], wakes[1]); fclose(l); }
}
static DWORD WINAPI watch(LPVOID) {
    CoInitializeEx(0, COINIT_MULTITHREADED); bool q = mute(); if (FILE* l = fopen("perf.log", "a")) { fprintf(l, "muted %d\n", q); fclose(l); } int k = 0;
    for (;; Sleep(200)) { if (++k % 10 == 0 && k < 600) mute();
        if (!on && GetFileAttributesA("perf.go") != INVALID_FILE_ATTRIBUTES) { DeleteFileA("perf.go"); fn = rn = 0; tex = texkb = reads = readkb = readus = 0; pn = wakes[0] = wakes[1] = 0; un = mn = sn = 0; open1 = -1; modules(); { HMODULE z = GetModuleHandleA("fo2_freelook.asi"); ab = z ? (volatile unsigned*)GetProcAddress(z, "fo2_ab") : 0; cam = z ? (volatile float*)GetProcAddress(z, "fo2_cam") : 0; } if (FILE* l = fopen("perf.log", "a")) { fprintf(l, "used before the start: %u textures, %I64u MB\n", usedn, usedkb / 1024); fclose(l); } counters("start"); on = 1; }
        if (on && GetFileAttributesA("perf.stop") != INVALID_FILE_ATTRIBUTES) { on = 0; counters("stop"); Sleep(100);
            FILE* f = fopen("perf.csv", "w"); if (f) { fputs("at,us,present,cycles,tex,texkb,reads,readkb,readus,race,lap,state,newtex,newkb,maxdraw,drawus,var,hook,nodes,evals,az,height,dist,view,yaw,pitch\n", f); for (int i = 0; i < fn; i++) { Fr& r = fr[i]; fprintf(f, "%u,%u,%u,%I64u,%u,%u,%u,%u,%u,%d,%d,%d,%u,%u,%u,%u,%u,%u,%u,%u,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n", r.at, r.us, r.present, r.cyc, r.tex, r.texkb, r.reads, r.readkb, r.readus, r.race, r.lap, r.state, r.newtex, r.newkb, r.maxdraw, r.drawus, r.var, r.hook, r.nodes, r.evals, r.cam[0], r.cam[1], r.cam[2], r.cam[3], r.cam[4], r.cam[5]); } fclose(f); }
            f = fopen("reads.csv", "w"); if (f) { fputs("at,us,bytes,main,offset,file\n", f); for (int i = 0; i < rn && i < RM; i++) fprintf(f, "%u,%u,%u,%d,%u,%s\n", rd[i].at, rd[i].us, rd[i].bytes, rd[i].main, rd[i].off, fl[rd[i].file].name); fclose(f); }
            f = fopen("probe.csv", "w"); if (f) { fputs("at,us,high\n", f); for (int i = 0; i < pn && i < PM; i++) fprintf(f, "%u,%u,%d\n", pr[i].at, pr[i].us, pr[i].hi); fclose(f); }
            f = fopen("firstuse.csv", "w"); if (f) { fputs("at,frame,kb,drawus,w,h,levels,pool,format,sig\n", f); for (int i = 0; i < un; i++) { Fu& r = fu[i]; char c[5] = {0}; *(unsigned*)c = r.fmt; if (r.fmt < 256) sprintf(c, "%u", r.fmt); fprintf(f, "%u,%u,%u,%u,%u,%u,%u,%u,%s,", r.at, r.frame, r.kb, r.drawus, r.w, r.h, r.lv, r.pool, c); for (int k = 0; k < 32; k++) fprintf(f, "%02x", r.sig[k]); fputs("\n", f); } fclose(f); }
            f = fopen("stack.csv", "w"); if (f) { fputs("at,since,places\n", f); for (int i = 0; i < sn; i++) { Sp& s = sp[i]; fprintf(f, "%u,%u,", s.at, s.since); for (unsigned k = 0; k <= s.n; k++) { unsigned v = k ? s.ret[k - 1] : s.pc; const char* n = "?"; unsigned o = v; for (int m = 0; m < mon; m++) if (v >= mo[m].a && v < mo[m].b) { n = mo[m].name; o = m ? v - mo[m].a : v; break; } fprintf(f, "%s+%x ", n, o); } fputs("\n", f); } fclose(f); }
            f = fopen("mem.csv", "w"); if (f) { fputs("at,commitkb,privatekb,mappedkb,wckb,freekb,largestfreekb,largestwckb,faults,iokb,ios\n", f); for (int i = 0; i < mn; i++) { Mm& m = mm[i]; fprintf(f, "%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u\n", m.at, m.commit, m.priv, m.mapped, m.wc, m.freemb, m.big, m.maxwc, m.faults, m.iokb, m.ios); } fclose(f); }
            DeleteFileA("perf.stop"); }
    }
}
BOOL WINAPI DllMain(HINSTANCE h, DWORD r, LPVOID) {
    if (r != DLL_PROCESS_ATTACH) return TRUE; DisableThreadLibraryCalls(h); QueryPerformanceFrequency(&qf); QueryPerformanceCounter(&q0); DeleteFileA("perf.log"); light = GetFileAttributesA("perf.light") != INVALID_FILE_ATTRIBUTES;
    fr = (Fr*)VirtualAlloc(0, FM * sizeof(Fr), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE); rd = (Rd*)VirtualAlloc(0, RM * sizeof(Rd), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    HMODULE exe = GetModuleHandleA(0), z = GetModuleHandleA("fo2_zoom.dll"); bool a = z && imp(z, "d3d9.dll", "Direct3DCreate9", (void*)my_d3d, (void**)&g_d3d), b = imp(exe, "d3d9.dll", "Direct3DCreate9", (void*)my_d3d, (void**)&g_d3d), c = imp(exe, "kernel32.dll", "ReadFile", (void*)my_read, (void**)&g_read);
    void* dummy; bool d = z && imp(z, "kernel32.dll", "ReadFile", (void*)my_read, &dummy); if (!g_read) g_read = ReadFile;
    FILE* l = fopen("perf.log", "a"); if (l) { fprintf(l, "zoom d3d %d, exe d3d %d, exe read %d, zoom read %d\n", a, b, c, d); fclose(l); } pr = (Pr*)VirtualAlloc(0, PM * sizeof(Pr), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE); fu = (Fu*)VirtualAlloc(0, UM * sizeof(Fu), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE); mm = (Mm*)VirtualAlloc(0, MMAX * sizeof(Mm), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE); seen = (void**)VirtualAlloc(0, HM * sizeof(void*), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE); sp = (Sp*)VirtualAlloc(0, SM * sizeof(Sp), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE); CreateThread(0, 65536, stacks, 0, STACK_SIZE_PARAM_IS_A_RESERVATION, 0); CreateThread(0, 65536, memlog, 0, STACK_SIZE_PARAM_IS_A_RESERVATION, 0); CreateThread(0, 0, watch, 0, 0, 0); CreateThread(0, 65536, probe, 0, STACK_SIZE_PARAM_IS_A_RESERVATION, 0); CreateThread(0, 65536, probe, (void*)1, STACK_SIZE_PARAM_IS_A_RESERVATION, 0); return TRUE;
}
