/* vp31enc: writes VP3.1 AVI files the way FlatOut 2 plays them (decoder "ON2 VP31D 1.0.0.3" inside the game).
 *
 * No current program writes VP3.1, but libtheora can restrict itself to what VP3.1 knows (its quantiser and Huffman
 * tables, one quantiser per frame, four vectors only for fully coded blocks). Such frames differ from VP3.1 only in
 * the bits of the frame header, so the header is replaced and the rest is shifted into place, without any loss.
 *
 *   ffmpeg -i in.mkv -f rawvideo -pix_fmt yuv420p - | vp31enc out.avi width height fps quality(0-63) [key interval] [audio.wav-pcm]
 *
 * width and height must be multiples of 16. Build: gcc -O2 vp31enc.c -ltheoraenc -ltheoradec -logg -lm -o vp31enc */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <theora/theoraenc.h>

static FILE *o; static unsigned *ix, nix, cix;                         /* index entries: id, flags, offset, size */
static long movi;
static void u32(unsigned v) { fputc(v, o); fputc(v >> 8, o); fputc(v >> 16, o); fputc(v >> 24, o); }
static void u16(unsigned v) { fputc(v, o); fputc(v >> 8, o); }
static void chunk(const char *id, const unsigned char *d, unsigned n, int key)
{
    if (nix == cix) ix = realloc(ix, (cix = cix * 2 + 1024) * 16);
    memcpy(ix + 4 * nix, id, 4); ix[4 * nix + 1] = key ? 16 : 0; ix[4 * nix + 2] = (unsigned)(ftell(o) - movi); ix[4 * nix + 3] = n; nix++;
    fwrite(id, 1, 4, o); u32(n); fwrite(d, 1, n, o); if (n & 1) fputc(0, o);
}
/* bits are stored from the top; copies them from bit `from` of s to bit `to` of d */
static unsigned shift(const unsigned char *s, unsigned n, unsigned from, unsigned char *d, unsigned to)
{
    unsigned bits = n * 8 - from, i;
    for (i = 0; i < bits; i++, from++, to++) if (s[from >> 3] >> (7 - (from & 7)) & 1) d[to >> 3] |= 128 >> (to & 7);
    return (to + 7) >> 3;
}
static unsigned header(int w, int h, int fps, unsigned frames, unsigned maxf, unsigned rate, unsigned abytes)
{
    unsigned a = abytes ? 12 + 56 + 8 + 16 + 8 : 0, hdrl = 4 + 8 + 56 + 12 + 56 + 8 + 40 + 8 + a;
    rewind(o); fwrite("RIFF", 1, 4, o); u32(0); fwrite("AVI LIST", 1, 8, o); u32(hdrl); fwrite("hdrlavih", 1, 8, o); u32(56);
    u32(1000000 / fps); u32(maxf * fps + rate * 4); u32(0); u32(0x10 | 0x100); u32(frames); u32(0); u32(abytes ? 2 : 1); u32(maxf); u32(w); u32(h); u32(0); u32(0); u32(0); u32(0);
    fwrite("LIST", 1, 4, o); u32(4 + 8 + 56 + 8 + 40); fwrite("strlstrh", 1, 8, o); u32(56); fwrite("vidsVP31", 1, 8, o); u32(0); u32(0); u32(0); u32(1); u32(fps); u32(0); u32(frames); u32(maxf); u32(0xFFFFFFFF); u32(0); u16(0); u16(0); u16(w); u16(h);
    fwrite("strf", 1, 4, o); u32(40); u32(40); u32(w); u32(h); u16(1); u16(24); fwrite("VP31", 1, 4, o); u32(w * h * 3); u32(0); u32(0); u32(0); u32(0);
    if (abytes) {
        fwrite("LIST", 1, 4, o); u32(4 + 8 + 56 + 8 + 16); fwrite("strlstrh", 1, 8, o); u32(56); fwrite("auds", 1, 4, o); u32(0); u32(0); u32(0); u32(0); u32(4); u32(rate * 4); u32(0); u32(abytes / 4); u32(rate * 2); u32(0xFFFFFFFF); u32(4); u32(0); u32(0);
        fwrite("strf", 1, 4, o); u32(16); u16(1); u16(2); u32(rate); u32(rate * 4); u16(4); u16(16);
    }
    fwrite("LIST", 1, 4, o); u32(0); movi = ftell(o); fwrite("movi", 1, 4, o); return 0;
}
int main(int c, char **v)
{
    if (c < 6) { fputs("vp31enc out.avi width height fps quality [key interval] [audio.raw rate]\n", stderr); return 2; }
    int w = atoi(v[2]), h = atoi(v[3]), fps = atoi(v[4]), q = atoi(v[5]), ki = c > 6 ? atoi(v[6]) : 15, on = 1, sp = 0, r; unsigned rate = c > 8 ? atoi(v[8]) : 44100;
    FILE *au = c > 7 ? fopen(v[7], "rb") : 0; unsigned abytes = 0, adone = 0; unsigned char *ab = 0;
    if (w % 16 || h % 16) { fputs("width and height must be multiples of 16\n", stderr); return 2; }
    if (au) { fseek(au, 0, SEEK_END); abytes = ftell(au) & ~3u; rewind(au); ab = malloc(abytes); if (fread(ab, 1, abytes, au) != abytes) return 3; }
    th_info ti; th_info_init(&ti); ti.frame_width = ti.pic_width = w; ti.frame_height = ti.pic_height = h; ti.fps_numerator = fps; ti.fps_denominator = 1; ti.pixel_fmt = TH_PF_420; ti.quality = q; ti.keyframe_granule_shift = 6;
    th_enc_ctx *e = th_encode_alloc(&ti); if (!e) { fputs("encoder refused the format\n", stderr); return 3; }
    ogg_uint32_t k = ki; r = th_encode_ctl(e, TH_ENCCTL_SET_KEYFRAME_FREQUENCY_FORCE, &k, sizeof k); if (r) return 4;
    r = th_encode_ctl(e, TH_ENCCTL_SET_VP3_COMPATIBLE, &on, sizeof on); if (r || !on) { fputs("no VP3 mode\n", stderr); return 4; }
    th_encode_ctl(e, TH_ENCCTL_SET_SPLEVEL, &sp, sizeof sp);
    size_t n = (size_t)w * h * 3 / 2; unsigned char *f = malloc(n), *b = malloc(n + 64); th_ycbcr_buffer y; ogg_packet p; unsigned frames = 0, maxf = 0, bad = 0, empty = 0; unsigned long long tot = 0;
    y[0] = (th_img_plane){w, h, w, f}; y[1] = (th_img_plane){w / 2, h / 2, w / 2, f + (size_t)w * h}; y[2] = (th_img_plane){w / 2, h / 2, w / 2, f + (size_t)w * h * 5 / 4};
    o = fopen(v[1], "wb+"); if (!o) return 5; header(w, h, fps, 0, 0, rate, abytes);
    while (fread(f, 1, n, stdin) == n) {
        if (th_encode_ycbcr_in(e, y)) return 6;
        while (th_encode_packetout(e, 0, &p) > 0) {
            unsigned need = (unsigned)((unsigned long long)(frames + 1) * rate / fps) * 4;               /* sound first, one frame at a time */
            if (need > abytes) need = abytes;
            if (need > adone) { chunk("01wb", ab + adone, need - adone, 1); adone = need; }
            if (!p.bytes) { chunk("00dc", f, 0, 0); empty++; frames++; continue; }
            const unsigned char *s = p.packet; int inter = s[0] >> 6 & 1, qi = s[0] & 63; if (s[0] & 128 || s[1] & 128) bad++;   /* bit 8 = more quantisers: must not happen */
            memset(b, 0, p.bytes + 8); b[0] = (inter ? 0x80 : 0) | qi; if (!inter) { b[1] = 0; b[2] = 8; }
            unsigned m = shift(s, p.bytes, inter ? 9 : 12, b, inter ? 8 : 24); chunk("00dc", b, m, !inter); if (m > maxf) maxf = m; tot += m; frames++;
        }
    }
    long end = ftell(o); fwrite("idx1", 1, 4, o); u32(nix * 16); fwrite(ix, 16, nix, o); long all = ftell(o);
    header(w, h, fps, frames, maxf, rate, abytes); fseek(o, movi - 4, SEEK_SET); u32((unsigned)(end - movi)); fseek(o, 4, SEEK_SET); u32((unsigned)(all - 8)); fclose(o);
    fprintf(stderr, "%u frames %dx%d, %.1f MB, %.1f Mbit/s, largest %u kB, %u empty, %u unusable\n", frames, w, h, all / 1e6, frames ? tot * 8. * fps / frames / 1e6 : 0, maxf / 1024, empty, bad); return bad ? 7 : 0;
}
