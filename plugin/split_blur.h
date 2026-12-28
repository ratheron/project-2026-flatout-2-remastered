// ---- blur at high speed and with nitro ----------------------------------------------
// The game works out how strong it is for every view, but then takes the first one's for the whole screen and leaves only
// the middle of the screen sharp: player 1's nitro made everybody's view blurry, and nobody's car stands in the middle.
// In split screen the game's own is switched off (strength and passes 0) and each view gets its own, made the same way: the
// small soft picture that the glow leaves behind is drawn out from the middle of the view, then laid over it with the game's mask.
#include <d3d9.h>
static const unsigned VA_BLUR_OF = 0x8da468, VA_BLUR_MASK = 0x8da464, VA_BLUR_PASSES = 0x8e83b8, VA_BLUR_ALL = 0x8e83cc, VA_BLUR_ZOOM = 0x8e83bc;
static const unsigned DEV_SCENE = 0x478, DEV_FILTER = 0x488, FILTER_SMALL = 0x8, PIC_W = 0x38, PIC_H = 0x3c, PIC_TEXTURE = 0x50;
struct BlurDot { float x, y, z, w, u, v, mu, mv; };
static IDirect3DTexture9* blur_texture(unsigned char* pic) { return pic ? *(IDirect3DTexture9**)(pic + PIC_TEXTURE) : NULL; }
// one rectangle: where it goes (in points of the target), from where (0 to 1), drawn out towards its middle by `zoom`
static void blur_quad(IDirect3DDevice9* d, const float* to, const float* from, float zoom) {
    BlurDot v[4]; float cx = (from[0] + from[2]) / 2, cy = (from[1] + from[3]) / 2;
    for (int i = 0; i < 4; i++) {
        int a = (i & 1) * 2, b = (i & 2) + 1;
        v[i] = { to[a] - 0.5f, to[b] - 0.5f, 0, 1, cx + (from[a] - cx) * zoom, cy + (from[b] - cy) * zoom, (float)(i & 1), (float)(i >> 1) };
    }
    d->DrawPrimitiveUP(D3DPT_TRIANGLESTRIP, 2, v, sizeof v[0]);
}
static void blur_views(unsigned char* dev, int views) {
    static const int TAPS = 4, PASSES = 2; static const float LITTLE = 0.02f;
    const unsigned char* host = *(unsigned char**)(*(unsigned char**)va(VA_GAME) + GAME_HOST); const float* strength = (const float*)va(VA_BLUR_OF);
    unsigned char* filter = *(unsigned char**)(dev + DEV_FILTER); IDirect3DDevice9* d = *(IDirect3DDevice9**)va(VA_D3D); bool any = false;
    for (int i = 0; i < views; i++) any |= strength[i] > LITTLE;
    if (!any || !host || !filter || !d || !*(void**)(dev + DEV_SCENE)) return;      // no scene: the effects are switched off
    unsigned char** pic = (unsigned char**)(filter + FILTER_SMALL); IDirect3DTexture9 *small[2] = { blur_texture(pic[0]), blur_texture(pic[1]) }, *mask = blur_texture(*(unsigned char**)va(VA_BLUR_MASK));
    if (!small[0] || !small[1] || !mask) return;
    IDirect3DSurface9 *screen = NULL, *depth = NULL, *level[2] = {}; IDirect3DStateBlock9* was = NULL;
    if (FAILED(d->CreateStateBlock(D3DSBT_ALL, &was))) return;
    d->GetRenderTarget(0, &screen); d->GetDepthStencilSurface(&depth); small[0]->GetSurfaceLevel(0, &level[0]); small[1]->GetSurfaceLevel(0, &level[1]);
    if (screen && level[0] && level[1]) {
        d->SetVertexShader(NULL); d->SetPixelShader(NULL); d->SetFVF(D3DFVF_XYZRHW | D3DFVF_TEX2);
        static const DWORD STATE[][2] = { { D3DRS_ZENABLE, 0 }, { D3DRS_ZWRITEENABLE, 0 }, { D3DRS_ALPHATESTENABLE, 0 }, { D3DRS_CULLMODE, D3DCULL_NONE }, { D3DRS_FOGENABLE, 0 }, { D3DRS_STENCILENABLE, 0 }, { D3DRS_SCISSORTESTENABLE, 0 },
            { D3DRS_FILLMODE, D3DFILL_SOLID }, { D3DRS_LIGHTING, 0 }, { D3DRS_SRGBWRITEENABLE, 0 }, { D3DRS_COLORWRITEENABLE, 7 }, { D3DRS_ALPHABLENDENABLE, 1 }, { D3DRS_BLENDOP, D3DBLENDOP_ADD }, { D3DRS_SRCBLEND, D3DBLEND_SRCALPHA },
            { D3DRS_DESTBLEND, D3DBLEND_INVSRCALPHA }, { D3DRS_SEPARATEALPHABLENDENABLE, 0 }, { D3DRS_CLIPPLANEENABLE, 0 }, { D3DRS_WRAP0, 0 }, { D3DRS_WRAP1, 0 } };
        for (auto& s : STATE) d->SetRenderState((D3DRENDERSTATETYPE)s[0], s[1]);
        for (DWORD t = 0; t < 2; t++) {
            d->SetTextureStageState(t, D3DTSS_COLOROP, D3DTOP_SELECTARG1); d->SetTextureStageState(t, D3DTSS_COLORARG1, t ? D3DTA_CURRENT : D3DTA_TEXTURE);
            d->SetTextureStageState(t, D3DTSS_ALPHAOP, t ? D3DTOP_MODULATE : D3DTOP_SELECTARG1); d->SetTextureStageState(t, D3DTSS_ALPHAARG1, t ? D3DTA_TEXTURE : D3DTA_TFACTOR); d->SetTextureStageState(t, D3DTSS_ALPHAARG2, D3DTA_CURRENT);
            d->SetTextureStageState(t, D3DTSS_TEXCOORDINDEX, t); d->SetTextureStageState(t, D3DTSS_TEXTURETRANSFORMFLAGS, D3DTTFF_DISABLE); d->SetTextureStageState(t, D3DTSS_RESULTARG, D3DTA_CURRENT);
            d->SetSamplerState(t, D3DSAMP_ADDRESSU, D3DTADDRESS_CLAMP); d->SetSamplerState(t, D3DSAMP_ADDRESSV, D3DTADDRESS_CLAMP); d->SetSamplerState(t, D3DSAMP_SRGBTEXTURE, 0);
            d->SetSamplerState(t, D3DSAMP_MINFILTER, D3DTEXF_LINEAR); d->SetSamplerState(t, D3DSAMP_MAGFILTER, D3DTEXF_LINEAR); d->SetSamplerState(t, D3DSAMP_MIPFILTER, D3DTEXF_NONE);
        }
        d->SetTextureStageState(2, D3DTSS_COLOROP, D3DTOP_DISABLE); d->SetTextureStageState(2, D3DTSS_ALPHAOP, D3DTOP_DISABLE);
        float W = (float)*(int*)(dev + DEV_W), H = (float)*(int*)(dev + DEV_H), w = (float)*(int*)(pic[0] + PIC_W), h = (float)*(int*)(pic[0] + PIC_H), step = 1 - *(const float*)va(VA_BLUR_ZOOM);
        float part[PLAYERS][4], place[PLAYERS][4];                 // of each view: 0 to 1, and in points of the small pictures
        for (int i = 0; i < views; i++) {
            const int* r = (const int*)(host + HOST_VIEW + i * VIEW_SIZE); float e[4] = { r[0] / W, r[1] / H, (r[0] + r[2]) / W, (r[1] + r[3]) / H };
            for (int k = 0; k < 4; k++) { float in = (k < 2 ? 0.5f : -0.5f) / (k & 1 ? h : w); part[i][k] = e[k] + in; place[i][k] = e[k] * (k & 1 ? h : w); }
        }
        d->SetDepthStencilSurface(NULL); d->SetTextureStageState(1, D3DTSS_COLOROP, D3DTOP_DISABLE); d->SetTextureStageState(1, D3DTSS_ALPHAOP, D3DTOP_DISABLE); d->SetTexture(1, NULL);
        for (int pass = 0; pass < PASSES; pass++) {                // the soft picture is in the second one: there and back
            d->SetTexture(0, NULL); d->SetRenderTarget(0, level[pass & 1]); d->SetTexture(0, small[~pass & 1]);
            for (int i = 0; i < views; i++) if (strength[i] > LITTLE) for (int t = 0; t < TAPS; t++) {
                d->SetRenderState(D3DRS_TEXTUREFACTOR, (DWORD)(255 / (t + 1)) << 24); blur_quad(d, place[i], part[i], 1 - step * (pass + 1) * t / TAPS);      // the mean of all
            }
        }
        d->SetTexture(0, NULL); d->SetRenderTarget(0, screen); d->SetDepthStencilSurface(depth);
        d->SetTexture(0, small[1]); d->SetTexture(1, mask); d->SetTextureStageState(1, D3DTSS_COLOROP, D3DTOP_SELECTARG1); d->SetTextureStageState(1, D3DTSS_ALPHAOP, D3DTOP_MODULATE);
        for (int i = 0; i < views; i++) if (strength[i] > LITTLE) {
            const int* r = (const int*)(host + HOST_VIEW + i * VIEW_SIZE); float to[4] = { (float)r[0], (float)r[1], (float)(r[0] + r[2]), (float)(r[1] + r[3]) }, a = strength[i] > 1 ? 1 : strength[i];
            d->SetRenderState(D3DRS_TEXTUREFACTOR, (DWORD)(a * 255) << 24); blur_quad(d, to, part[i], 1);
        }
        d->SetTexture(0, NULL); d->SetTexture(1, NULL);
    }
    was->Apply(); was->Release(); for (IDirect3DSurface9* s : { screen, depth, level[0], level[1] }) if (s) s->Release();
}
