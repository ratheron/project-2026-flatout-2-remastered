// Runs the vertex shaders of two .sha files over the plants of place files (software vertex processing) and compares place, colour and picture coordinates bit for bit.
// usage: vsame a.sha b.sha lx ly lz lw place.dyn ...      (l = constant 17, the light of the layout). env D3DX = path of d3dx9_30.dll
#include <windows.h>
#include <d3d9.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
struct Buf : IUnknown { virtual void* STDMETHODCALLTYPE Ptr() = 0; virtual DWORD STDMETHODCALLTYPE Size() = 0; };
typedef HRESULT (WINAPI *asm_t)(const char*, UINT, const void*, void*, DWORD, Buf**, Buf**);
static std::string slurp(const char* p) { std::ifstream f(p, std::ios::binary); std::stringstream s; s << f.rdbuf(); return s.str(); }
static std::string part(const std::string& s, const char* what) { size_t a = s.find(what), b = s.find("asm", a), c = s.find('{', b), d = s.find('}', c); return s.substr(c + 1, d - c - 1); }
static std::string bare(const std::string& s) { std::string o; for (char c : s) if (!isspace((unsigned char)c)) o += c; return o; }
struct Out { float p[4]; DWORD c; float u[2]; };
int main(int n, char** v) {
    asm_t as = (asm_t)(void*)GetProcAddress(LoadLibraryA(getenv("D3DX")), "D3DXAssembleShader"); HWND h = CreateWindowA("STATIC", "v", WS_POPUP, 0, 0, 16, 16, 0, 0, 0, 0); IDirect3D9* d9 = Direct3DCreate9(D3D_SDK_VERSION); D3DPRESENT_PARAMETERS pp = {}; pp.Windowed = TRUE; pp.SwapEffect = D3DSWAPEFFECT_DISCARD; pp.hDeviceWindow = h; pp.BackBufferFormat = D3DFMT_X8R8G8B8; IDirect3DDevice9* D = 0;
    if (!as || d9->CreateDevice(0, D3DDEVTYPE_HAL, h, D3DCREATE_SOFTWARE_VERTEXPROCESSING, &pp, &D)) { printf("no device\n"); return 2; }
    D3DVERTEXELEMENT9 el[] = { { 0, 0, D3DDECLTYPE_FLOAT3, 0, D3DDECLUSAGE_POSITION, 0 }, { 0, 12, D3DDECLTYPE_D3DCOLOR, 0, D3DDECLUSAGE_COLOR, 0 }, { 0, 16, D3DDECLTYPE_FLOAT2, 0, D3DDECLUSAGE_TEXCOORD, 0 }, D3DDECL_END() }; IDirect3DVertexDeclaration9* decl; D->CreateVertexDeclaration(el, &decl); D->SetVertexDeclaration(decl);
    IDirect3DVertexShader9* vs[2]; std::string ps[2]; for (int i = 0; i < 2; i++) { std::string s = slurp(v[1 + i]), t = part(s, "vertexshader"); ps[i] = bare(part(s, "pixelshader")); Buf *o = 0, *e = 0; if (as(t.c_str(), t.size(), 0, 0, 0, &o, &e)) { printf("%s: %s\n", v[1 + i], e ? (char*)e->Ptr() : "?"); return 2; } D->CreateVertexShader((DWORD*)o->Ptr(), &vs[i]); }
    printf("pixel shaders the same: %s\n", ps[0] == ps[1] ? "yes" : "NO"); float l[4]; for (int i = 0; i < 4; i++) l[i] = (float)atof(v[3 + i]); int bad = 0;
    for (int f = 7; f < n; f++) { std::string b = slurp(v[f]); const char* q = b.data(); const float* cam = (const float*)q; unsigned m = *(unsigned*)(q + 96); q += 100;
        while (m--) { int k = *(int*)(q + 68); const char* w = q + 136; int all = k; if (!strncmp(q, "plants", 6)) { if (k > 12000) k = 12000; IDirect3DVertexBuffer9 *in, *to[2]; void* p; D->CreateVertexBuffer(k * 24, D3DUSAGE_SOFTWAREPROCESSING, 0, D3DPOOL_SYSTEMMEM, &in, 0); in->Lock(0, 0, &p, 0); memcpy(p, w, k * 24); in->Unlock(); std::vector<Out> r[2];
                for (int i = 0; i < 2; i++) { D->CreateVertexBuffer(k * sizeof(Out), D3DUSAGE_SOFTWAREPROCESSING, D3DFVF_XYZRHW | D3DFVF_DIFFUSE | D3DFVF_TEX1, D3DPOOL_SYSTEMMEM, &to[i], 0); D->SetVertexShader(vs[i]); D->SetVertexShaderConstantF(0, (const float*)(q + 72), 4); D->SetVertexShaderConstantF(8, cam + 16, 1); D->SetVertexShaderConstantF(17, l, 1); D->SetStreamSource(0, in, 0, 24); HRESULT x = D->ProcessVertices(0, 0, k, to[i], 0, 0); if (x) { printf("ProcessVertices %08lx\n", x); return 2; } to[i]->Lock(0, 0, &p, 0); r[i].resize(k); memcpy(r[i].data(), p, k * sizeof(Out)); to[i]->Unlock(); }
                int d = 0; for (int i = 0; i < k; i++) d += memcmp(&r[0][i], &r[1][i], sizeof(Out)) != 0; bad += d; printf("%s: %d corners, different %d   (first: %.3f %.3f %08lx %.3f %.3f)\n", v[f], k, d, r[1][0].p[0], r[1][0].p[1], r[1][0].c, r[1][0].u[0], r[1][0].u[1]); in->Release(); to[0]->Release(); to[1]->Release(); }
            q = w + all * 24; } }
    return bad != 0; }
