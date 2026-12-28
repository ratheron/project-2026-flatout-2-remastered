// "NAME IS WRECKED" once for everybody, at the top of the whole screen: part of fo2_split.asi, included in the middle of it.
//
// When a car is destroyed, or runs out of time, the game writes that into the display of every other player: with split
// screen the same words stand in up to four views. Here they are kept back, drawn once over all views, one after the
// other if several come at a time. What the game says to the driver itself ("YOU'RE WRECKED!") stays in that view, as do
// all other messages.
//
// Two views: one line, in the first row of the upper view, between position and lap. While it is there, the upper view's
// own messages stand one row lower. Three or four views: two lines on the line between the upper views, below their
// position and lap, where the views' own messages are also moved to.

static const unsigned VA_SAY = 0x4c0e70, VA_CALL_SAY[] = { 0x47a5f4, 0x47a70d };              // "show this in that display": out of time, wrecked; both in a loop over the others
static const unsigned VA_CALL_RECT = 0x4b8c23, VA_RECT = 0x478040;                            // asked once for every view's display (eax = player), before its messages
static const unsigned VA_ROWS = 0x8dc6fc, VA_MARGIN = 0x8dc490, VA_SAY_TIME = 0x8dc7c8, VA_COLOUR = 0x8dd0dc, VA_RENDERER = 0x8da560;
static const unsigned VA_FONTS = 0x8e8434, VA_FONT = 0x451840, VA_TEXT_BEGIN = 0x462d30, VA_TEXT_END = 0x462cd0, VA_TEXT = 0x54f050, VA_TEXT_SIZE = 0x54f870;
static const unsigned PLAYER_DISPLAY = 0x2d8, DISPLAY_SCALE = 0xe00;                           // of 640 by 480 units; two numbers
static const int NOTES = 16, NOTE_FADE = 200, NOTE_SHORT = 1500;                               // milliseconds; short: others are waiting
static struct { wchar_t name[64], text[64]; } g_notes[NOTES];
static int g_noteN, g_noteAt, g_noteEnd; static DWORD g_noteSaid;
static bool g_displayed;                                                                       // at least one view has its display in this frame

static float* message_rows() { return (float*)va(VA_ROWS); }
static void clear_notes() { g_noteN = g_noteAt = 0; g_noteIn = 0; }
extern "C" int __cdecl split_note(const wchar_t* name, const wchar_t* text) {                  // 1: the game must not show it
    const unsigned char* game = *(unsigned char**)va(VA_GAME); if (g_views < 2 || !game || *(const unsigned*)(game + GAME_MODE) != MODE_SPLIT) return 0;
    if (!name) name = L""; if (!text) text = L"";
    DWORD now = GetTickCount(); wchar_t a[64], b[64]; lstrcpynW(a, name, 64); lstrcpynW(b, text, 64);
    static wchar_t lastA[64], lastB[64];                                                       // the loop comes here once for every other player
    if (now - g_noteSaid < 100 && !lstrcmpW(a, lastA) && !lstrcmpW(b, lastB)) return 1;
    g_noteSaid = now; lstrcpyW(lastA, a); lstrcpyW(lastB, b);
    if (g_noteN == NOTES) { memmove(g_notes + 1, g_notes + 2, (NOTES - 2) * sizeof g_notes[0]); g_noteN--; }
    lstrcpyW(g_notes[g_noteN].name, a); lstrcpyW(g_notes[g_noteN].text, b); g_noteN++;
    return 1;
}
extern "C" { void *g_say, *g_rect; void say_note(); void view_rows(); }
asm(".globl _say_note\n_say_note:\n"                                                           // stands in for 0x4c0e70: eax = name, ecx = text, four arguments
    "  pushl %eax\n  pushl %ecx\n  pushl %ecx\n  pushl %eax\n  call _split_note\n  addl $8, %esp\n  testl %eax, %eax\n"
    "  popl %ecx\n  popl %eax\n  jne 1f\n  jmp *_g_say\n1:\n  ret $0x10\n"
    ".globl _view_rows\n_view_rows:\n  pushal\n  pushl %eax\n  call _split_rows\n  popl %eax\n  popal\n  jmp *_g_rect\n");
extern "C" void __cdecl split_rows(const unsigned char* player) {
    g_displayed = true; if (g_views < 2) return;
    const unsigned char* host = *(unsigned char* const*)(*(unsigned char**)va(VA_GAME) + GAME_HOST);
    bool upper = g_views == 2 && host && *(const unsigned char* const*)(host + HOST_VIEW + VIEW_PLAYER) == player;
    g_rowDown = upper ? g_noteIn * (message_rows()[1] - message_rows()[0]) : 0;
    for (int i = 0; i < 2; i++) g_place[i] = *(float*)va(PLACES[i].var) + PLACES[i].move[g_views] + g_rowDown;
}

// The game's functions for text and bars, which take some of their arguments in registers: esi 1 = around the middle
extern "C" { void *g_textBegin, *g_textSize, *g_middleBar;
void __cdecl text_begin(void* font, unsigned* keep, float x, float y, unsigned colour);
void __cdecl text_size(void* font, const wchar_t* text, float* wide, float* high);
void __cdecl middle_bar(void* display, float x, float y, float wide, float strength); }
asm(".globl _text_begin\n_text_begin:\n  pushl %esi\n  movl 8(%esp), %ecx\n  movl 12(%esp), %edx\n  movl $1, %esi\n"
    "  pushl 24(%esp)\n  pushl 24(%esp)\n  pushl 24(%esp)\n  call *_g_textBegin\n  popl %esi\n  ret\n"
    ".globl _text_size\n_text_size:\n  pushl %edi\n  movl 8(%esp), %edx\n  movl 12(%esp), %ecx\n  movl 16(%esp), %edi\n  movl 20(%esp), %eax\n"
    "  pushl $0\n  pushl $0\n  pushl %eax\n  call *_g_textSize\n  popl %edi\n  ret\n"
    ".globl _middle_bar\n_middle_bar:\n  movl 4(%esp), %ecx\n  movl $1, %eax\n"
    "  pushl 20(%esp)\n  pushl 20(%esp)\n  pushl 20(%esp)\n  pushl 20(%esp)\n  call *_g_middleBar\n  ret\n");
static void note_line(unsigned char* display, float x, float y, float room, const wchar_t* text) {     // in units, x is the middle
    const float* scale = (const float*)(display + DISPLAY_SCALE); unsigned colour = *(unsigned*)va(VA_COLOUR), keep[0x40 / 4]; float wide = 0, high = 0;
    void* font = *text ? ((void*(__stdcall*)(void*, const char*))va(VA_FONT))(*(void**)va(VA_FONTS), "Title") : NULL; if (!font) return;
    auto end = (void(__fastcall*)(void*))va(VA_TEXT_END);
    text_begin(font, keep, scale[0], scale[1], colour); text_size(font, text, &wide, &high); end(keep); wide /= scale[0];
    float fit = wide > room ? room / wide : 1;                                                 // a long name: smaller
    middle_bar(display, x - wide * fit / 2 - 20, y, wide * fit + 40, g_noteIn);
    text_begin(font, keep, scale[0] * fit, scale[1] * fit, (colour & 0xffffff) | (unsigned)((colour >> 24) * g_noteIn) << 24);
    ((void(__thiscall*)(void*, float, float, int, int, const wchar_t*))va(VA_TEXT))(font, x * scale[0], (y - 2) * scale[1], 0, 0, text);
    end(keep);
}
static void draw_notes(const unsigned char* host) {                                            // every frame, after all views
    static DWORD before; DWORD now = GetTickCount(); int passed = now - before < 100 ? now - before : 100; before = now;
    bool there = g_displayed; g_displayed = false;
    if (!g_noteN || g_views < 2) { g_noteIn = 0; return; }
    if (!there) return;                                                                        // no display at the moment: it waits
    if (!g_noteAt) { g_noteEnd = *(int*)va(VA_SAY_TIME); if (g_noteEnd < 2 * NOTE_SHORT || g_noteEnd > 8 * NOTE_SHORT) g_noteEnd = 2 * NOTE_SHORT; }
    if (!*(int*)va(VA_PAUSE_OPEN)) g_noteAt += passed ? passed : 1;
    if (g_noteN > 1) { int soon = g_noteAt + NOTE_FADE > NOTE_SHORT ? g_noteAt + NOTE_FADE : NOTE_SHORT; if (g_noteEnd > soon) g_noteEnd = soon; }
    if (g_noteAt >= g_noteEnd) { memmove(g_notes, g_notes + 1, --g_noteN * sizeof g_notes[0]); g_noteAt = 0; g_noteIn = 0; return; }
    int edge = g_noteAt < g_noteEnd - g_noteAt ? g_noteAt : g_noteEnd - g_noteAt; g_noteIn = edge < NOTE_FADE ? (float)edge / NOTE_FADE : 1;
    unsigned char* display = NULL;
    for (int i = 0; i < g_views && !display; i++) if (unsigned char* p = *(unsigned char* const*)(host + HOST_VIEW + i * VIEW_SIZE + VIEW_PLAYER)) display = *(unsigned char**)(p + PLAYER_DISPLAY);
    if (!display || *(float*)(display + DISPLAY_SCALE) <= 0 || *(float*)(display + DISPLAY_SCALE + 4) <= 0) return;
    const float* scale = (const float*)(display + DISPLAY_SCALE); unsigned char *dev = *(unsigned char**)va(VA_SCREEN), *r = *(unsigned char**)va(VA_RENDERER); void** vt = *(void***)r;
    ((void(__thiscall*)(void*))vt[0x4c / 4])(r);                                               // closes what the game has open and draws it; begin and end (0x48) are counted
    ((void(__thiscall*)(void*, int, int, int, int, int))*(void**)(*(unsigned char**)dev + VT_VIEWPORT))(dev, 0, 0, *(int*)(dev + DEV_W), *(int*)(dev + DEV_H), -1);
    ((void(__thiscall*)(void*, int, int))vt[0x68 / 4])(r, 2, 0); ((void(__thiscall*)(void*, int, int))vt[0x68 / 4])(r, 3, 8);     // as the game does before the displays
    ((void(__thiscall*)(void*))vt[0xa4 / 4])(r); ((void(__thiscall*)(void*))vt[0x48 / 4])(r); ((void(__thiscall*)(void*, int))vt[0x8c / 4])(r, 0);
    float middle = *(int*)(dev + DEV_W) * 0.5f / scale[0], top = *(int*)va(VA_MARGIN) / scale[1] + PLACES[0].move[g_views]; const float* row = message_rows();
    if (g_views == 2) {
        wchar_t line[130]; lstrcpyW(line, g_notes[0].name); if (*line) lstrcatW(line, L" "); lstrcatW(line, g_notes[0].text);
        note_line(display, middle, top + row[0], 480, line);
    } else { note_line(display, middle, top + 4 + row[0], 210, g_notes[0].name); note_line(display, middle, top + 4 + row[1], 210, g_notes[0].text); }   // 4: a long name reaches below the digits
}
static bool own_notes() {
    for (unsigned a : VA_CALL_SAY) if (!is_call(a, VA_SAY)) return false;
    if (!is_call(VA_CALL_RECT, VA_RECT)) return false;
    g_say = va(VA_SAY); g_rect = va(VA_RECT); g_textBegin = va(VA_TEXT_BEGIN); g_textSize = va(VA_TEXT_SIZE); g_middleBar = va(VA_BAR[2]);
    return put_call(VA_CALL_RECT, (void*)view_rows) && put_call(VA_CALL_SAY[0], (void*)say_note) && put_call(VA_CALL_SAY[1], (void*)say_note);
}
