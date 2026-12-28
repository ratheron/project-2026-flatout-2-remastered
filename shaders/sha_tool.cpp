// Works on the game's shader files with the game's own d3dx9_30.dll (give its path in D3DX):
//   sha_tool asm  file.hlsl entry profile      compiles HLSL and prints the shader assembler (to paste into a .sha)
//   sha_tool check file.sha                    loads a .sha the way the game does and prints the compiler's errors
#include <windows.h>
#include <d3d9.h>
#include <stdio.h>
#include <stdlib.h>
#include <string>
struct Buf : IUnknown { virtual void* STDMETHODCALLTYPE Ptr() = 0; virtual DWORD STDMETHODCALLTYPE Size() = 0; };
typedef HRESULT (WINAPI *compile_t)(const char*, UINT, const void*, void*, const char*, const char*, DWORD, Buf**, Buf**, void**);
typedef HRESULT (WINAPI *dis_t)(const DWORD*, BOOL, const char*, Buf**);
typedef HRESULT (WINAPI *effect_t)(IDirect3DDevice9*, const void*, UINT, const void*, void*, DWORD, void*, IUnknown**, Buf**);
static std::string load(const char* p) { std::string s; FILE* f = fopen(p, "rb"); if (!f) { printf("cannot open %s\n", p); exit(2); } char b[4096]; size_t n; while ((n = fread(b, 1, 4096, f))) s.append(b, n); fclose(f); return s; }
int main(int c, char** v) {
    HMODULE d = LoadLibraryA(getenv("D3DX") ? getenv("D3DX") : "d3dx9_30.dll"); if (!d || c < 3) { printf("no d3dx or arguments\n"); return 2; }
    std::string s = load(v[2]); Buf *out = 0, *err = 0; HRESULT r;
    if (!strcmp(v[1], "asm") && c > 4) {
        r = ((compile_t)(void*)GetProcAddress(d, "D3DXCompileShader"))(s.c_str(), s.size(), 0, 0, v[3], v[4], 0, &out, &err, 0);
        if (err) fprintf(stderr, "%s\n", (char*)err->Ptr()); if (r) { fprintf(stderr, "compile %08lx\n", r); return 1; }
        Buf* t = 0; ((dis_t)(void*)GetProcAddress(d, "D3DXDisassembleShader"))((DWORD*)out->Ptr(), FALSE, 0, &t); printf("%s\n", (char*)t->Ptr()); return 0; }
    HWND h = CreateWindowA("STATIC", "x", WS_POPUP, 0, 0, 16, 16, 0, 0, 0, 0); IDirect3D9* g = Direct3DCreate9(D3D_SDK_VERSION); D3DPRESENT_PARAMETERS p = {}; p.Windowed = TRUE; p.SwapEffect = D3DSWAPEFFECT_DISCARD; p.hDeviceWindow = h; p.BackBufferWidth = p.BackBufferHeight = 16; IDirect3DDevice9* dev = 0;
    r = g->CreateDevice(0, D3DDEVTYPE_HAL, h, D3DCREATE_HARDWARE_VERTEXPROCESSING, &p, &dev); if (r) { printf("device %08lx\n", r); return 1; }
    IUnknown* fx = 0; r = ((effect_t)(void*)GetProcAddress(d, "D3DXCreateEffect"))(dev, s.c_str(), s.size(), 0, 0, 0, 0, &fx, &err);
    if (err) printf("%s\n", (char*)err->Ptr()); printf("%s: %s (%08lx)\n", v[2], r ? "FAILED" : "ok", r); return r != 0;
}
