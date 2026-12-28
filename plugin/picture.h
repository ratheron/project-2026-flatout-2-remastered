// Reads a JPEG or PNG picture, cuts the middle out of it in the screen's shape and scales that to
// the screen: one wide picture serves every screen. Used by fo2_menu.cpp.
#pragma once
#include <windows.h>
#pragma GCC push_options
#pragma GCC target("sse2")              // Zoom's DLL needs it anyway; only here, where the stack is aligned for it
#include <emmintrin.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_STATIC
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_NO_STDIO
#define STBI_NO_LINEAR
#define STBI_NO_HDR
#define STBI_MINGW_ENABLE_SSE2          // the callers below align the stack themselves
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "stb_image.h"                  // public domain, https://github.com/nothings/stb
#pragma GCC diagnostic pop

struct Picture { int w, h; unsigned char* px; };   // rows from top to bottom, 4 bytes per pixel: blue, green, red, 255

// The screen shapes the menus are laid out for. A screen close to one of them gets exactly that cut,
// so that whatever a menu places on its background fits (3440x1440 is not quite 64:27).
static const struct { const char* suffix; double aspect; } SHAPES[] = {
    { "_43", 4.0 / 3 }, { "_1610", 16.0 / 10 }, { "_169", 16.0 / 9 }, { "_219", 64.0 / 27 } };
static const int SHAPE_COUNT = sizeof SHAPES / sizeof *SHAPES;
static int nearest_shape(double aspect) {
    int best = 0; for (int i = 1; i < SHAPE_COUNT; i++) if (fabs(log(aspect / SHAPES[i].aspect)) < fabs(log(aspect / SHAPES[best].aspect))) best = i;
    return best;
}

static unsigned char* read_file(const char* path, int* size) {
    FILE* f = fopen(path, "rb"); if (!f) return NULL;
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char* b = n > 0 ? (unsigned char*)malloc(n) : NULL;
    if (b && fread(b, 1, n, f) != (size_t)n) { free(b); b = NULL; }
    fclose(f); *size = (int)n; return b;
}

static double cubic(double x) {         // Catmull-Rom: keeps edges sharp
    x = fabs(x); return x < 1 ? 1 + x * x * (1.5 * x - 2.5) : x < 2 ? 2 + x * (-4 + x * (2.5 - 0.5 * x)) : 0;
}
struct Taps { int n; int* first; float* w; };
static bool make_taps(Taps& t, int from, int to) {     // for every new pixel: its first old pixel and n weights
    double step = (double)from / to, wide = step > 1 ? step : 1;
    t.n = (int)ceil(2 * wide) * 2 + 1; t.first = (int*)malloc(to * sizeof(int)); t.w = (float*)malloc(to * t.n * sizeof(float));
    if (!t.first || !t.w || t.n > 64) return false;
    for (int i = 0; i < to; i++) {
        double at = (i + 0.5) * step - 0.5, sum = 0; int lo = (int)floor(at) - t.n / 2; float* w = t.w + i * t.n;
        for (int k = 0; k < t.n; k++) sum += w[k] = (float)cubic((lo + k - at) / wide);
        for (int k = 0; k < t.n; k++) w[k] /= (float)sum;
        t.first[i] = lo;
    }
    return true;
}
static int inside(int v, int n) { return v < 0 ? 0 : v >= n ? n - 1 : v; }

// src: 4 bytes per pixel (red, green, blue, any), rows of `pitch` bytes. out: w x h pixels, blue first.
static bool scale_to(const unsigned char* src, int pitch, int sw, int sh, unsigned char* out, int w, int h) {
    if (sw == w && sh == h) {
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            unsigned p; memcpy(&p, src + y * pitch + x * 4, 4);
            p = 0xff000000u | (p & 0xff) << 16 | (p & 0xff00) | (p >> 16 & 0xff); memcpy(out + (y * w + x) * 4, &p, 4);
        }
        return true;
    }
    Taps tx = {}, ty = {}; bool ok = make_taps(tx, sw, w) && make_taps(ty, sh, h);
    int keep = ty.n; __m128* rows = ok ? (__m128*)_mm_malloc((size_t)keep * w * 16, 16) : NULL; int* have = ok ? (int*)malloc(keep * sizeof(int)) : NULL;
    __m128* wide = ok ? (__m128*)_mm_malloc((size_t)(sw + 2 * tx.n) * 16, 16) : NULL;      // one old row with its edge pixels repeated
    ok = ok && rows && have && wide;
    if (ok) {
        const __m128i zero = _mm_setzero_si128();
        for (int i = 0; i < keep; i++) have[i] = -1;
        for (int y = 0; y < h; y++) {
            const __m128* line[64];
            for (int k = 0; k < keep; k++) {
                int r = inside(ty.first[y] + k, sh); __m128* row = rows + (size_t)(r % keep) * w; line[k] = row;
                if (have[r % keep] == r) continue;
                have[r % keep] = r; const unsigned char* s = src + (size_t)r * pitch;
                for (int x = -tx.n; x < sw + tx.n; x++) {
                    int p; memcpy(&p, s + inside(x, sw) * 4, 4);
                    wide[x + tx.n] = _mm_cvtepi32_ps(_mm_unpacklo_epi16(_mm_unpacklo_epi8(_mm_cvtsi32_si128(p), zero), zero));
                }
                for (int x = 0; x < w; x++) {
                    const __m128* a = wide + tx.first[x] + tx.n; const float* f = tx.w + x * tx.n; __m128 sum = _mm_setzero_ps();
                    for (int i = 0; i < tx.n; i++) sum = _mm_add_ps(sum, _mm_mul_ps(a[i], _mm_set1_ps(f[i])));
                    row[x] = sum;
                }
            }
            const float* f = ty.w + y * keep;
            for (int x = 0; x < w; x++) {
                __m128 sum = _mm_setzero_ps();
                for (int k = 0; k < keep; k++) sum = _mm_add_ps(sum, _mm_mul_ps(line[k][x], _mm_set1_ps(f[k])));
                __m128i v = _mm_cvtps_epi32(sum); v = _mm_packs_epi32(v, v); v = _mm_packus_epi16(v, v);     // rounded, kept in 0..255
                unsigned p = (unsigned)_mm_cvtsi128_si32(v);
                p = 0xff000000u | (p & 0xff) << 16 | (p & 0xff00) | (p >> 16 & 0xff); memcpy(out + ((size_t)y * w + x) * 4, &p, 4);
            }
        }
    }
    _mm_free(rows); _mm_free(wide); free(have); free(tx.first); free(tx.w); free(ty.first); free(ty.w);
    return ok;
}

// The picture for a screen of w x h pixels, in memory from `get`. whole: the file already has the
// screen's shape and only has to be scaled; else the middle is cut out. Never larger than the file's
// own pixels: the game stretches a smaller picture itself. NULL in px: it did not work, see why.
__attribute__((force_align_arg_pointer))
static Picture load_picture(const char* path, int w, int h, bool whole, void* (__cdecl *get)(size_t), const char** why) {
    Picture out = {}; int size = 0; *why = "cannot be read";
    unsigned char* file = read_file(path, &size); if (!file) return out;
    int fw, fh, n; unsigned char* px = stbi_load_from_memory(file, size, &fw, &fh, &n, 4); free(file);
    if (!px) { *why = stbi_failure_reason(); return out; }
    int cw = fw, ch = fh;
    if (!whole) {
        double a = (double)w / h, s = SHAPES[nearest_shape(a)].aspect; if (fabs(a / s - 1) < 0.02) a = s;
        if ((double)fw / fh >= a) cw = (int)(fh * a + 0.5); else ch = (int)(fw / a + 0.5);
    }
    out.w = w < cw ? w : cw; out.h = h < ch ? h : ch;
    out.px = (unsigned char*)get((size_t)out.w * out.h * 4);
    if (out.px) {
        const unsigned char* from = px + ((size_t)((fh - ch) / 2) * fw + (fw - cw) / 2) * 4;
        // the game's memory is taken for good only when the picture is complete
        if (!scale_to(from, fw * 4, cw, ch, out.px, out.w, out.h)) { memset(out.px, 0, (size_t)out.w * out.h * 4); *why = "not enough memory"; out.w = 0; }
    } else *why = "not enough memory";
    stbi_image_free(px);
    return out;
}
#pragma GCC pop_options
