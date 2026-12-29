// Runs a plugin's own Lua right after the game has loaded its menu scripts (main.bed): at the start
// and again after every race. Several plugins can do that: each one takes over the call at 0x4a769c
// and passes it on to whoever had it before. Also: small helpers to change the game's code.
#pragma once
#include <windows.h>
#include <stdint.h>
#include <string.h>

static const unsigned VA_CALL_MAIN = 0x4a769c, VA_RUN_FILE = 0x525030;   // the call and the game's own "run a script file"
// The game's Lua 5.1 (all cdecl)
static const unsigned VA_LUA_LOAD = 0x5b53b0, VA_LUA_PCALL = 0x5b52d0, VA_LUA_TOLSTRING = 0x5b4400, VA_LUA_PUSHSTRING = 0x5b4790,
                      VA_LUA_PUSHCCLOSURE = 0x5b48a0, VA_LUA_SETFIELD = 0x5b4e70, VA_LUA_GETTOP = 0x5b3c70, VA_LUA_SETTOP = 0x5b3c90;

static unsigned char* const g_exe = (unsigned char*)GetModuleHandleA(NULL);
static unsigned char* va(unsigned a) { return g_exe + (a - 0x400000); }   // address in FlatOut2.exe (ImageBase 0x400000)

typedef struct lua_State lua_State;
typedef int (__cdecl *lua_CFunction)(lua_State*);
typedef const char* (__cdecl *lua_reader_t)(lua_State*, void*, size_t*);
static int lua_pcall(lua_State* L, int a, int r, int e) { return ((int(__cdecl*)(lua_State*, int, int, int))va(VA_LUA_PCALL))(L, a, r, e); }
static const char* lua_tostring(lua_State* L, int i) { return ((const char*(__cdecl*)(lua_State*, int, size_t*))va(VA_LUA_TOLSTRING))(L, i, NULL); }
static void lua_pushstring(lua_State* L, const char* s) { ((void(__cdecl*)(lua_State*, const char*))va(VA_LUA_PUSHSTRING))(L, s); }
static int lua_gettop(lua_State* L) { return ((int(__cdecl*)(lua_State*))va(VA_LUA_GETTOP))(L); }
static void lua_settop(lua_State* L, int n) { ((void(__cdecl*)(lua_State*, int))va(VA_LUA_SETTOP))(L, n); }
static void lua_register(lua_State* L, const char* n, lua_CFunction f) {
    ((void(__cdecl*)(lua_State*, lua_CFunction, int))va(VA_LUA_PUSHCCLOSURE))(L, f, 0);
    ((void(__cdecl*)(lua_State*, int, const char*))va(VA_LUA_SETFIELD))(L, -10002, n);          // a global
}
struct ScriptText { const char* s[2]; int at; };
static const char* __cdecl script_reader(lua_State*, void* d, size_t* n) {
    ScriptText* t = (ScriptText*)d; const char* s = NULL; while (t->at < 2 && !(s && *s)) s = t->s[t->at++];
    *n = s ? strlen(s) : 0; return *n ? s : NULL;
}
// Runs a piece of Lua. false: it failed, and the reason is in err. first: goes in front of it, so that its locals can be used
static bool lua_run(lua_State* L, const char* name, const char* text, char* err, size_t en, const char* first = NULL) {
    int top = lua_gettop(L); ScriptText t = { { first, text }, 0 };
    bool ok = !((int(__cdecl*)(lua_State*, lua_reader_t, void*, const char*))va(VA_LUA_LOAD))(L, script_reader, &t, name) && !lua_pcall(L, 0, 0, 0);
    if (!ok) { const char* e = lua_tostring(L, -1); strncpy(err, e ? e : "?", en - 1); err[en - 1] = 0; }
    lua_settop(L, top); return ok;
}

// ---- changing the game's code ----------------------------------------------------
static bool put(unsigned at, const void* was, const void* is, int n) {
    DWORD old; if (memcmp(va(at), was, n) || !VirtualProtect(va(at), n, PAGE_EXECUTE_READWRITE, &old)) return false;
    memcpy(va(at), is, n); VirtualProtect(va(at), n, old, &old); FlushInstructionCache(GetCurrentProcess(), va(at), n); return true;
}
static bool is_call(unsigned at, unsigned to) { return *va(at) == 0xE8 && *(int32_t*)va(at + 1) == (int32_t)(to - (at + 5)); }
static bool put_call(unsigned at, void* to) {
    int32_t was = *(int32_t*)va(at + 1), is = (int32_t)((unsigned char*)to - va(at + 5)); return put(at + 1, &was, &is, 4);
}
// Where a call leads now: to the game's own function, or into the DLL of a plugin that took it over before. NULL: neither.
static void* call_now(unsigned at, unsigned own) {
    if (*va(at) != 0xE8) return NULL;
    void* to = va(at + 5) + *(int32_t*)va(at + 1); MEMORY_BASIC_INFORMATION m;
    return to == va(own) || (VirtualQuery(to, &m, sizeof m) && m.State == MEM_COMMIT && m.AllocationBase != (void*)va(0x400000)) ? to : NULL;
}

// ---- the call that runs main.bed ----------------------------------------------------
static void (*g_menuBefore)(); static void (*g_menuAfter)(lua_State*); static lua_State* g_menuLua;   // g_menuLua: for the one before
extern "C" { void* g_runFile; }
static lua_State* menu_lua(unsigned char* scripts) { return *(lua_State**)(*(unsigned char**)(scripts + 8) + 4); }   // where 0x525030 takes it from
extern "C" void __cdecl menu_before(unsigned char* scripts) { g_menuLua = menu_lua(scripts); if (g_menuBefore) g_menuBefore(); }
extern "C" void __cdecl menu_after(unsigned char* scripts) { if (g_menuAfter) g_menuAfter(menu_lua(scripts)); }
extern "C" void run_main();                                     // stands in for 0x525030: esi = scripts, one argument
asm(".globl _run_main\n_run_main:\n"
    "  pushal\n  pushl %esi\n  call _menu_before\n  addl $4, %esp\n  popal\n"
    "  pushl 4(%esp)\n  call *_g_runFile\n"                      // takes its argument off the stack
    "  pushal\n  pushl %esi\n  call _menu_after\n  addl $4, %esp\n  popal\n"
    "  ret $4\n");

static bool take_main(void (*before)(), void (*after)(lua_State*)) {
    g_runFile = call_now(VA_CALL_MAIN, VA_RUN_FILE); if (!g_runFile) return false;
    g_menuBefore = before; g_menuAfter = after;
    return put_call(VA_CALL_MAIN, (void*)run_main);
}
