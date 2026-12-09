// FreeAiMatte - free AI matte OFX plugin (Resolve, Nuke, Natron, Fusion).
//
// Thin OFX client: sends the source frame and a "scene" of objects (boxes, click points,
// text prompts) to a local Python server (SAM + ViTMatte) on 127.0.0.1 and writes the
// returned alpha. Objects are drawn and edited in the viewer with an overlay interact.
//
// Wire protocol (little-endian), one request per TCP connection:
//   request : "FAM1" u32 jsonLen json u32 width u32 height  width*height*3 bytes RGB8 (rows top->bottom)
//             then one width*height uint8 plane per name in json "planes"
//   response: "FAM1" i32 status u32 msgLen msg
//             [status==0: width*height float32 alpha, then width*height uint8 trimap if json "want_trimap"]

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <GL/gl.h>
#include <shellapi.h>
#include <shlobj.h>
#include <wincodec.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cctype>
#include <cstdarg>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <locale>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "ofxCore.h"
#include "ofxDrawSuite.h"
#include "ofxImageEffect.h"
#include "ofxInteract.h"
#include "ofxKeySyms.h"
#include "ofxMessage.h"
#include "ofxParam.h"
#include "ofxProperty.h"
#include "ofxTimeLine.h"

// ---------------------------------------------------------------------------
// Branding: change these to rename the plugin.
#define PLUGIN_NAME       "FreeAiMatte"
#define PLUGIN_LABEL      "AI MATTE"
#define PLUGIN_GROUPING   "AI"
#define PLUGIN_IDENTIFIER "org.freeaimatte.FreeAiMatte"
#define PLUGIN_VERSION_MAJOR 0
#define PLUGIN_VERSION_MINOR 15
#define PLUGIN_VERSION_LABEL "2.3.0"   // shown in Help and Diagnostics > Version
#define SERVER_DIR_NAME   "FreeAiMatte"   // %USERPROFILE%\<this>\server\start_server.bat
#define DEFAULT_PORT      50551
// ---------------------------------------------------------------------------

#define CLIP_MASK_PROMPT  "MaskPrompt"
#define CLIP_DIRECT       "RefinerDirect"
#define CLIP_DETAIL       "DetailMask"
#define CLIP_CK_HINT      "CKHint"   // CorridorKey tab: hint matte

static OfxHost*               gHost     = nullptr;
static OfxPropertySuiteV1*    gProp     = nullptr;
static OfxImageEffectSuiteV1* gEffect   = nullptr;
static OfxParameterSuiteV1*   gParam    = nullptr;
static OfxMessageSuiteV2*     gMsg2     = nullptr;  // optional (persistent messages)
static OfxMessageSuiteV1*     gMsg1     = nullptr;  // optional
static OfxInteractSuiteV1*    gInteract = nullptr;  // optional (viewer overlay)
static OfxDrawSuiteV1*        gDraw     = nullptr;  // optional (overlay without OpenGL)
static OfxTimeLineSuiteV1*    gTime     = nullptr;  // optional (Go to Init Frame)

enum DisplayMode { kDispOverlay = 0, kDispAlpha = 1, kDispPremult = 2, kDispStraight = 3, kDispColour = 4 };
enum TrackMode { kTrackLocked = 0, kTrackDynamic = 1, kTrackNone = 2, kTrackManual = 3 };

// Object colours, by position in the object list: red, blue, green, then more.
static const int kNumObjCol = 8;
static const float kObjCol[kNumObjCol][3] = {
    {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 1.0f, 0.0f}, {1.0f, 1.0f, 0.0f},  // objects 1-3: pure R, B, G
    {1.0f, 0.20f, 0.90f}, {0.10f, 0.90f, 1.0f}, {1.0f, 0.50f, 0.05f}, {0.55f, 0.30f, 1.0f}};
enum LutMode { kLutAuto = 0, kLutOn = 1, kLutOff = 2 };
enum Tool { kToolSelect = 0, kToolBox = 1, kToolPoint = 2, kToolRefine = 3 };
enum ObjType { kObjBox = 0, kObjPoint = 1, kObjText = 2 };

static bool gHostIsLinear = true;  // set on load: Nuke/Fusion/Natron work in scene-linear, Resolve in display

// 8-bit sRGB encode of linear [0,1], via a 4096-entry table.
static const uint8_t* linearToSrgbLut() {
    static uint8_t lut[4096];
    static bool init = [] {
        for (int i = 0; i < 4096; ++i) {
            double v = i / 4095.0;
            double s = v <= 0.0031308 ? 12.92 * v : 1.055 * std::pow(v, 1.0 / 2.4) - 0.055;
            lut[i] = static_cast<uint8_t>(std::lround(std::min(1.0, std::max(0.0, s)) * 255.0));
        }
        return true;
    }();
    (void)init;
    return lut;
}

// ---------------------------------------------------------------- scene (objects)
// Stored in the hidden string param "scene", coordinates in canonical space.

struct Pt { double x = 0, y = 0; int fg = 1; };
struct Obj {
    int id = 0, type = kObjBox, vis = 1;
    double x0 = 0, y0 = 0, x1 = 0, y1 = 0;  // box (x0<x1, y0<y1), canonical
    std::vector<Pt> pts;                    // click / refine points
    std::string text;                       // text objects
    std::map<int, std::array<double, 4>> keys;  // correction keys: frame -> box (canonical) set on a tracked frame
};
struct Scene {
    int init = 0, next = 0;
    std::vector<Obj> objs;
    Obj* find(int id) { for (auto& o : objs) if (o.id == id) return &o; return nullptr; }
    void remove(int id) {
        objs.erase(std::remove_if(objs.begin(), objs.end(), [&](const Obj& o) { return o.id == id; }), objs.end());
    }
};

static std::string objLetter(int id) {
    std::string n(1, static_cast<char>('A' + id % 26));
    if (id >= 26) n += std::to_string(id / 26);
    return n;
}

static std::string objName(const Obj& o) {
    const char* t = o.type == kObjBox ? "BOX " : (o.type == kObjPoint ? "POINT " : "TEXT ");
    return t + objLetter(o.id);
}

static std::string sceneToString(const Scene& s) {
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os.precision(10);
    os << "FAMSCENE 1 " << s.init << " " << s.next << "\n";
    for (const auto& o : s.objs) {
        os << o.id << " " << o.type << " " << o.vis << " " << o.x0 << " " << o.y0 << " " << o.x1 << " " << o.y1
           << " " << o.pts.size();
        for (const auto& p : o.pts) os << " " << p.x << " " << p.y << " " << p.fg;
        std::string t = o.text;
        for (char& c : t) if (c == '\n' || c == '\r') c = ' ';
        os << " |" << t << "\n";
        for (const auto& k : o.keys)
            os << "K " << o.id << " " << k.first << " " << k.second[0] << " " << k.second[1] << " " << k.second[2]
               << " " << k.second[3] << "\n";
    }
    return os.str();
}

static Scene parseScene(const char* str) {
    Scene s;
    if (!str || !*str) return s;
    std::istringstream is{std::string(str)};
    std::string line;
    if (!std::getline(is, line)) return s;
    {
        std::istringstream hs(line);
        hs.imbue(std::locale::classic());
        std::string tag; int ver = 0;
        hs >> tag >> ver >> s.init >> s.next;
        if (tag != "FAMSCENE") return Scene();
    }
    while (std::getline(is, line)) {
        if (line.size() > 2 && line[0] == 'K' && line[1] == ' ') {  // correction key of an object above
            std::istringstream ks(line.substr(2));
            ks.imbue(std::locale::classic());
            int id = 0, fr = 0; std::array<double, 4> b{};
            if (ks >> id >> fr >> b[0] >> b[1] >> b[2] >> b[3])
                if (Obj* o = s.find(id)) o->keys[fr] = b;
            continue;
        }
        size_t bar = line.find('|');
        std::istringstream ls(line.substr(0, bar));
        ls.imbue(std::locale::classic());
        Obj o; size_t n = 0;
        if (!(ls >> o.id >> o.type >> o.vis >> o.x0 >> o.y0 >> o.x1 >> o.y1 >> n)) continue;
        for (size_t i = 0; i < n && i < 4096; ++i) {
            Pt p;
            if (!(ls >> p.x >> p.y >> p.fg)) break;
            o.pts.push_back(p);
        }
        if (bar != std::string::npos) o.text = line.substr(bar + 1);
        s.next = std::max(s.next, o.id + 1);
        s.objs.push_back(o);
    }
    return s;
}

// ---------------------------------------------------------------- instance data

enum DragKind { kDragNone = 0, kDragNewBox, kDragMove, kDragCorner, kDragPoint };

struct TrackedBox { int id = 0; bool valid = false; double x0 = 0, y0 = 0, x1 = 0, y1 = 0; };

// CorridorKey tab: one job per node (see corridorkey_tab.inc).
enum CkState { kCkIdle = 0, kCkArmed = 1, kCkRunning = 2 };  // Armed: Run pressed, the next render caches the plate

struct CkJob {
    std::mutex  m;
    int         state = kCkIdle;
    // settings taken when Run was pressed
    int         first = 1, last = 1, next = 1, hintMode = 0, hintChannel = 0, lowVram = 0, window = 0;
    double      hintQuality = 0.95, despill = 0.5, fps = 24.0;
    bool        linearIn = true;
    std::string cache, backend, python, ffmpeg;
    int         canvas[4] = {0, 0, 0, 0};  // plate size (the first cached frame)
    // progress, shown in Status by the UI timer
    std::string status;
    bool        statusDirty = false, finished = false, cancel = false, failed = false, success = false;
    bool        keepStart = false;
    int         keyedFirst = 1, keyedCount = 0;
    HANDLE      proc = nullptr;
    std::thread worker;
    UINT_PTR    timer = 0;
    // last key frame read from disk (render)
    std::mutex   readLock;
    std::wstring readPath;
    int          readRefresh = -1, readW = 0, readH = 0;
    std::vector<float> readRgba;
};

struct InstanceData {
    std::mutex             lock;     // render cache
    uint64_t               cacheKey = 0;
    int                    cacheW = 0, cacheH = 0;
    std::vector<float>     cacheAlpha;  // top->bottom
    std::vector<uint8_t>   cacheTri;    // top->bottom, may be empty
    std::vector<uint8_t>   cacheLab;    // top->bottom, object label per pixel, may be empty

    // Viewer interaction (UI thread only)
    int    sel = -1;                 // selected object id
    int    drag = kDragNone, corner = 0, ptIdx = -1;
    double sx = 0, sy = 0, cx = 0, cy = 0;  // drag start / current (canonical)
    bool   moved = false, editing = false, shift = false, ctrl = false;
    Scene  edit;                     // scene being dragged (committed on pen up)
    Obj    orig;                     // object before the drag
    double ob[4] = {0, 0, 0, 0};     // box being transformed, before the drag
    int    keyFrame = INT_MIN;       // != INT_MIN: the drag sets a correction key on this frame
    double pinX = 0, pinY = 0;       // Pin Object Panel On Screen: viewer top-left (canonical), from the last draw
    bool   pinValid = false;
    std::vector<std::string> undo, redo;  // object edits (scene strings), see Memory and Undo

    // Tracking results for the overlay (written by render, read by the overlay).
    std::mutex             trackLock;
    uint64_t               trackSession = 0;
    std::map<int, std::vector<TrackedBox>> tracked;  // frame -> boxes (canonical)
    std::map<int, std::vector<std::array<double, 4>>> crops;  // frame -> AI crop windows (canonical)
    int                    trackLo = 0, trackHi = 0;
    bool                   haveRange = false;

    CkJob                  ck;  // CorridorKey tab
};

// ---------------------------------------------------------------- utilities

static uint64_t fnv1a(const void* data, size_t n, uint64_t h = 1469598103934665603ULL) {
    const unsigned char* p = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

static std::string jsonEscape(const std::string& s) {
    std::string out;
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); out += b; }
                else out += static_cast<char>(c);  // UTF-8 passes through
        }
    }
    return out;
}

static std::string fmt(const char* f, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof buf, f, ap);
    va_end(ap);
    return buf;
}

// %USERPROFILE%\FreeAiMatte\logs (created on first use). plugin.log: errors, and every frame with Detailed Logging.
static std::wstring logFolder() {
    wchar_t buf[32768];
    DWORD n = GetEnvironmentVariableW(L"USERPROFILE", buf, 32768);
    if (n == 0 || n >= 32768) return L"";
    const std::wstring base = std::wstring(buf) + L"\\" + L"" SERVER_DIR_NAME;
    CreateDirectoryW(base.c_str(), nullptr);
    const std::wstring dir = base + L"\\logs";
    CreateDirectoryW(dir.c_str(), nullptr);
    return dir;
}

static void logLine(const std::string& text) {
    static std::mutex m;
    std::lock_guard<std::mutex> g(m);
    const std::wstring dir = logFolder();
    if (dir.empty()) return;
    FILE* f = _wfopen((dir + L"\\plugin.log").c_str(), L"ab");
    if (!f) return;
    SYSTEMTIME st;
    GetLocalTime(&st);
    std::fprintf(f, "%04d-%02d-%02d %02d:%02d:%02d %s\r\n", st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute,
                 st.wSecond, text.c_str());
    std::fclose(f);
}

// Folder of this bundle's Resources (…\FreeAiMatte.ofx.bundle\Contents\Resources).
static std::wstring bundleResources() {
    HMODULE hm = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCWSTR>(&bundleResources), &hm))
        return L"";
    wchar_t buf[32768];
    DWORD n = GetModuleFileNameW(hm, buf, 32768);
    if (n == 0 || n >= 32768) return L"";
    std::wstring path(buf, n);
    for (int i = 0; i < 2; ++i) {
        size_t k = path.find_last_of(L"\\/");
        if (k == std::wstring::npos) return L"";
        path.resize(k);
    }
    return path + L"\\Resources";
}

static void setError(OfxImageEffectHandle effect, const std::string& text) {
    logLine("ERROR " + text);
    if (gMsg2 && gMsg2->setPersistentMessage)
        gMsg2->setPersistentMessage(effect, kOfxMessageError, "", "%s", text.c_str());
    else if (gMsg1 && gMsg1->message)
        gMsg1->message(effect, kOfxMessageError, "", "%s", text.c_str());
}

static void setWarning(OfxImageEffectHandle effect, const std::string& text) {
    if (gMsg2 && gMsg2->setPersistentMessage)
        gMsg2->setPersistentMessage(effect, kOfxMessageWarning, "", "%s", text.c_str());
}

static void clearError(OfxImageEffectHandle effect) {
    if (gMsg2 && gMsg2->clearPersistentMessage) gMsg2->clearPersistentMessage(effect);
}

static void showMessage(OfxImageEffectHandle effect, const std::string& text) {
    if (gMsg1 && gMsg1->message) gMsg1->message(effect, kOfxMessageMessage, "", "%s", text.c_str());
}

// ---------------------------------------------------------------- networking

static bool sendAll(SOCKET s, const void* buf, size_t n) {
    const char* p = static_cast<const char*>(buf);
    while (n > 0) {
        int chunk = static_cast<int>(std::min<size_t>(n, 1 << 20));
        int r = send(s, p, chunk, 0);
        if (r <= 0) return false;
        p += r; n -= static_cast<size_t>(r);
    }
    return true;
}

static bool recvAll(SOCKET s, void* buf, size_t n) {
    char* p = static_cast<char*>(buf);
    while (n > 0) {
        int chunk = static_cast<int>(std::min<size_t>(n, 1 << 20));
        int r = recv(s, p, chunk, 0);
        if (r <= 0) return false;
        p += r; n -= static_cast<size_t>(r);
    }
    return true;
}

// Connect to 127.0.0.1:port with a short timeout. Returns INVALID_SOCKET on failure.
static SOCKET connectLocal(int port, int timeoutMs) {
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return s;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<u_short>(port));
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);

    u_long nonBlocking = 1;
    ioctlsocket(s, FIONBIO, &nonBlocking);
    connect(s, reinterpret_cast<sockaddr*>(&addr), sizeof addr);
    fd_set wr, ex; FD_ZERO(&wr); FD_ZERO(&ex); FD_SET(s, &wr); FD_SET(s, &ex);
    timeval tv{ timeoutMs / 1000, (timeoutMs % 1000) * 1000 };
    int r = select(0, nullptr, &wr, &ex, &tv);
    if (r <= 0 || FD_ISSET(s, &ex)) { closesocket(s); return INVALID_SOCKET; }
    nonBlocking = 0;
    ioctlsocket(s, FIONBIO, &nonBlocking);

    DWORD ioTimeout = 300000;  // 5 min: the first request loads the models
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&ioTimeout), sizeof ioTimeout);
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&ioTimeout), sizeof ioTimeout);
    int noDelay = 1;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&noDelay), sizeof noDelay);
    return s;
}

static std::wstring serverLauncherPath() {
    wchar_t buf[32768];
    DWORD n = GetEnvironmentVariableW(L"FREEAIMATTE_SERVER", buf, 32768);
    if (n > 0 && n < 32768) return buf;
    n = GetEnvironmentVariableW(L"USERPROFILE", buf, 32768);
    if (n == 0 || n >= 32768) return L"";
    return std::wstring(buf) + L"\\" + L"" SERVER_DIR_NAME L"\\server\\start_server.bat";
}

// Start the server once per host session (retry allowed after 3 minutes).
static void launchServerOnce() {
    static std::mutex m;
    static std::chrono::steady_clock::time_point last{};
    static bool launched = false;
    std::lock_guard<std::mutex> g(m);
    auto now = std::chrono::steady_clock::now();
    if (launched && now - last < std::chrono::minutes(3)) return;

    std::wstring bat = serverLauncherPath();
    if (bat.empty() || GetFileAttributesW(bat.c_str()) == INVALID_FILE_ATTRIBUTES) return;

    std::wstring cmd = L"cmd.exe /c \"\"" + bat + L"\"\"";
    std::vector<wchar_t> cmdBuf(cmd.begin(), cmd.end()); cmdBuf.push_back(0);
    STARTUPINFOW si{}; si.cb = sizeof si;
    si.dwFlags = STARTF_USESHOWWINDOW; si.wShowWindow = SW_SHOWMINNOACTIVE;
    PROCESS_INFORMATION pi{};
    if (CreateProcessW(nullptr, cmdBuf.data(), nullptr, nullptr, FALSE,
                       CREATE_NEW_CONSOLE, nullptr, nullptr, &si, &pi)) {
        CloseHandle(pi.hThread); CloseHandle(pi.hProcess);
        launched = true; last = now;
    }
}

static const char* kAborted = "\x01" "aborted";  // runServer result when the host cancelled the render
static const int kStatusNeed = 3;     // track: msg {"need": frame} -> send that frame first
static const int kStatusStepped = 5;  // track step done, no image in the reply

static bool hostAborted(OfxImageEffectHandle effect) {
    return effect && gEffect->abort && gEffect->abort(effect) != 0;
}

// Number parsing for server replies, independent of the host's C locale.
static bool readNumber(const std::string& s, size_t& i, double& v) {
    while (i < s.size() && (s[i] == ' ' || s[i] == ',')) ++i;
    size_t j = i;
    while (j < s.size() && (std::isdigit(static_cast<unsigned char>(s[j])) || s[j] == '-' || s[j] == '+' ||
                            s[j] == '.' || s[j] == 'e' || s[j] == 'E')) ++j;
    if (j == i) return false;
    std::istringstream in(s.substr(i, j - i));
    in.imbue(std::locale::classic());
    in >> v;
    i = j;
    return !in.fail();
}

// {"need": 12} -> 12 (fallback if missing).
static int parseNeed(const std::string& msg, int fallback) {
    size_t i = msg.find("\"need\"");
    if (i == std::string::npos || (i = msg.find(':', i)) == std::string::npos) return fallback;
    ++i;
    double v = 0;
    return readNumber(msg, i, v) ? static_cast<int>(std::lround(v)) : fallback;
}

// {"boxes": {"0": [x0,y0,x1,y1], "1": null}, "range": [lo, hi], "frame": f}, image pixel coords.
static void parseMeta(const std::string& msg, int& lo, int& hi, std::vector<TrackedBox>& boxes) {
    boxes.clear();
    size_t i = msg.find("\"range\"");
    if (i != std::string::npos && (i = msg.find('[', i)) != std::string::npos) {
        ++i;
        double a = 0, b = 0;
        if (readNumber(msg, i, a) && readNumber(msg, i, b)) { lo = static_cast<int>(a); hi = static_cast<int>(b); }
    }
    i = msg.find("\"boxes\"");
    if (i == std::string::npos || (i = msg.find('{', i)) == std::string::npos) return;
    ++i;
    while (i < msg.size()) {
        size_t q = msg.find_first_of("\"}", i);
        if (q == std::string::npos || msg[q] == '}') break;
        size_t q2 = msg.find('"', q + 1);
        if (q2 == std::string::npos) break;
        TrackedBox b;
        b.id = std::atoi(msg.substr(q + 1, q2 - q - 1).c_str());
        i = msg.find(':', q2);
        if (i == std::string::npos) break;
        ++i;
        while (i < msg.size() && msg[i] == ' ') ++i;
        if (msg.compare(i, 4, "null") == 0) {
            i += 4;
        } else if (i < msg.size() && msg[i] == '[') {
            ++i;
            double v[4];
            b.valid = readNumber(msg, i, v[0]) && readNumber(msg, i, v[1]) && readNumber(msg, i, v[2]) &&
                      readNumber(msg, i, v[3]);
            if (b.valid) { b.x0 = v[0]; b.y0 = v[1]; b.x1 = v[2]; b.y1 = v[3]; }
            size_t e = msg.find(']', i);
            if (e == std::string::npos) break;
            i = e + 1;
        } else {
            break;
        }
        boxes.push_back(b);
    }
}

// {"crops": [[x0,y0,x1,y1], ...]} (image pixel coords): the tracker's crop windows for this frame.
static void parseCrops(const std::string& msg, std::vector<std::array<double, 4>>& crops) {
    crops.clear();
    size_t i = msg.find("\"crops\"");
    if (i == std::string::npos || (i = msg.find('[', i)) == std::string::npos) return;
    ++i;
    while (i < msg.size()) {
        size_t open = msg.find_first_of("[]", i);
        if (open == std::string::npos || msg[open] == ']') break;
        i = open + 1;
        std::array<double, 4> c{};
        if (!(readNumber(msg, i, c[0]) && readNumber(msg, i, c[1]) && readNumber(msg, i, c[2]) && readNumber(msg, i, c[3])))
            break;
        crops.push_back(c);
        size_t close = msg.find(']', i);
        if (close == std::string::npos) break;
        i = close + 1;
    }
}

// Wait until the socket has data, checking every 100 ms whether the host cancelled
// the render (scrubbing/playback). Returns false on cancel or after timeoutMs.
static bool waitReadable(SOCKET s, OfxImageEffectHandle effect, int timeoutMs, bool& aborted) {
    aborted = false;
    for (int waited = 0; waited < timeoutMs; waited += 100) {
        fd_set rd; FD_ZERO(&rd); FD_SET(s, &rd);
        timeval tv{0, 100000};
        int r = select(0, &rd, nullptr, nullptr, &tv);
        if (r > 0) return true;
        if (r < 0) return false;
        if (hostAborted(effect)) { aborted = true; return false; }
    }
    return false;
}

// Send one frame, receive alpha (+ trimap). Returns empty string on success, kAborted if the
// host cancelled, error text otherwise. Closing the socket on cancel tells the server to skip.
static std::string runServer(OfxImageEffectHandle effect, int port, const std::string& json, int w, int h,
                             const std::vector<uint8_t>& rgb, const std::vector<uint8_t>& extra,
                             std::vector<float>& alpha, std::vector<uint8_t>* trimap, std::string* msgOut = nullptr,
                             int* statusOut = nullptr, std::vector<uint8_t>* labels = nullptr) {
    if (statusOut) *statusOut = -1;
    SOCKET s = connectLocal(port, 500);
    if (s == INVALID_SOCKET) {
        launchServerOnce();
        // Give a freshly started server a few seconds; don't hold the host longer than that.
        for (int i = 0; i < 16 && s == INVALID_SOCKET; ++i) {
            if (hostAborted(effect)) return kAborted;
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
            s = connectLocal(port, 250);
        }
        if (s == INVALID_SOCKET)
            return "AI server is starting (the first start loads the models, about 1-2 minutes). "
                   "Render this frame again shortly. Port " + std::to_string(port) + ".";
    }

    std::string err;
    uint32_t jlen = static_cast<uint32_t>(json.size());
    uint32_t uw = static_cast<uint32_t>(w), uh = static_cast<uint32_t>(h);
    bool ok = sendAll(s, "FAM1", 4) && sendAll(s, &jlen, 4) && sendAll(s, json.data(), jlen) &&
              sendAll(s, &uw, 4) && sendAll(s, &uh, 4) && sendAll(s, rgb.data(), rgb.size()) &&
              (extra.empty() || sendAll(s, extra.data(), extra.size()));
    if (!ok) { closesocket(s); return "Lost connection to the AI server while sending the frame."; }

    bool aborted = false;
    if (!waitReadable(s, effect, 300000, aborted)) {
        closesocket(s);
        return aborted ? std::string(kAborted) : "The AI server took too long to answer.";
    }
    char magic[4]; int32_t status = -1; uint32_t mlen = 0;
    if (!recvAll(s, magic, 4) || std::memcmp(magic, "FAM1", 4) != 0 ||
        !recvAll(s, &status, 4) || !recvAll(s, &mlen, 4) || mlen > (1u << 20)) {
        closesocket(s); return "Bad or no reply from the AI server (timeout?).";
    }
    std::string msg(mlen, '\0');
    if (mlen && !recvAll(s, &msg[0], mlen)) { closesocket(s); return "Lost connection to the AI server."; }
    if (msgOut) *msgOut = msg;
    if (statusOut) *statusOut = status;
    if (status == kStatusNeed || status == kStatusStepped) { closesocket(s); return ""; }  // tracking replies
    if (status != 0) { closesocket(s); return "AI server: " + msg; }

    alpha.resize(static_cast<size_t>(w) * h);
    if (!recvAll(s, alpha.data(), alpha.size() * sizeof(float)))
        err = "Lost connection to the AI server while receiving the matte.";
    else if (trimap) {
        trimap->resize(static_cast<size_t>(w) * h);
        if (!recvAll(s, trimap->data(), trimap->size()))
            err = "Lost connection to the AI server while receiving the trimap.";
    }
    if (err.empty() && labels) {
        labels->resize(static_cast<size_t>(w) * h);
        if (!recvAll(s, labels->data(), labels->size()))
            err = "Lost connection to the AI server while receiving the object labels.";
    }
    closesocket(s);
    return err;
}

// ---------------------------------------------------------------- bake cache (PNG via WIC, EXR built in)

enum BakeFormat { kBakePng8 = 0, kBakePng16 = 1, kBakeExr = 2 };

static std::wstring widen(const std::string& s) {
    if (s.empty()) return std::wstring();
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), &w[0], n);
    return w;
}

static std::string defaultCacheFolder() {
    const char* home = std::getenv("USERPROFILE");
    return std::string(home ? home : "C:") + "\\FreeAiMatte\\cache";
}

static std::string cacheFolder(const std::string& folder) {
    std::string f = folder;
    while (!f.empty() && (f.back() == '\\' || f.back() == '/' || f.back() == ' ')) f.pop_back();
    return f.empty() ? defaultCacheFolder() : f;
}

// "name.####" -> "name.0012.png"; no '#' -> ".####" is added.
static std::string bakePath(const std::string& folder, const std::string& prefix, int frame, int format) {
    std::string pre = prefix.empty() ? "freeaimatte.####" : prefix;
    size_t a = pre.find('#');
    if (a == std::string::npos) { if (pre.back() != '.' && pre.back() != '_') pre += "."; a = pre.size(); pre += "####"; }
    size_t b = pre.find_first_not_of('#', a);
    if (b == std::string::npos) b = pre.size();
    char num[32];
    std::snprintf(num, sizeof num, "%0*d", static_cast<int>(b - a), frame);
    std::string name = pre.substr(0, a) + num + pre.substr(b);
    const std::string ext = format == kBakeExr ? ".exr" : ".png";
    if (name.size() < 4 || _stricmp(name.c_str() + name.size() - 4, ext.c_str()) != 0) name += ext;
    return cacheFolder(folder) + "\\" + name;
}

static bool fileExists(const std::wstring& p) {
    DWORD a = GetFileAttributesW(p.c_str());
    return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY);
}

static bool ensureFolder(const std::string& folder) {
    int r = SHCreateDirectoryExW(nullptr, widen(folder).c_str(), nullptr);
    return r == ERROR_SUCCESS || r == ERROR_ALREADY_EXISTS || r == ERROR_FILE_EXISTS;
}

struct ComScope {
    bool uninit = false;
    ComScope() { uninit = SUCCEEDED(CoInitializeEx(nullptr, COINIT_MULTITHREADED)); }
    ~ComScope() { if (uninit) CoUninitialize(); }
};
template <class T> struct ComRef {
    T* p = nullptr;
    ~ComRef() { if (p) p->Release(); }
    T** operator&() { return &p; }
    T* operator->() const { return p; }
};

static bool writePng(const std::wstring& path, const std::vector<float>& a, int w, int h, bool sixteen) {
    ComScope com;
    bool ok = false;
    {
        ComRef<IWICImagingFactory> fac;
        ComRef<IWICStream> st;
        ComRef<IWICBitmapEncoder> enc;
        ComRef<IWICBitmapFrameEncode> fr;
        ComRef<IPropertyBag2> bag;
        WICPixelFormatGUID want = sixteen ? GUID_WICPixelFormat16bppGray : GUID_WICPixelFormat32bppBGRA, fmt = want;
        if (SUCCEEDED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&fac.p))) &&
            SUCCEEDED(fac->CreateStream(&st)) && SUCCEEDED(st->InitializeFromFilename(path.c_str(), GENERIC_WRITE)) &&
            SUCCEEDED(fac->CreateEncoder(GUID_ContainerFormatPng, nullptr, &enc)) &&
            SUCCEEDED(enc->Initialize(st.p, WICBitmapEncoderNoCache)) && SUCCEEDED(enc->CreateNewFrame(&fr, &bag)) &&
            SUCCEEDED(fr->Initialize(bag.p)) && SUCCEEDED(fr->SetSize(w, h)) && SUCCEEDED(fr->SetPixelFormat(&fmt)) &&
            IsEqualGUID(fmt, want)) {
            const UINT stride = static_cast<UINT>(w) * (sixteen ? 2u : 4u);
            std::vector<uint8_t> buf(static_cast<size_t>(stride) * h);
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x) {
                    float v = a[static_cast<size_t>(y) * w + x];
                    v = v < 0.f ? 0.f : (v > 1.f ? 1.f : v);
                    uint8_t* d = &buf[static_cast<size_t>(y) * stride + static_cast<size_t>(x) * (sixteen ? 2 : 4)];
                    if (sixteen) { uint16_t q = static_cast<uint16_t>(v * 65535.f + 0.5f); std::memcpy(d, &q, 2); }
                    else { uint8_t q = static_cast<uint8_t>(v * 255.f + 0.5f); d[0] = d[1] = d[2] = d[3] = q; }  // luma + alpha
                }
            ok = SUCCEEDED(fr->WritePixels(h, stride, static_cast<UINT>(buf.size()), buf.data())) &&
                 SUCCEEDED(fr->Commit()) && SUCCEEDED(enc->Commit());
        }
    }
    if (!ok) DeleteFileW(path.c_str());
    return ok;
}

static bool readPng(const std::wstring& path, std::vector<float>& out, int& w, int& h) {
    ComScope com;
    ComRef<IWICImagingFactory> fac;
    ComRef<IWICBitmapDecoder> dec;
    ComRef<IWICBitmapFrameDecode> fr;
    if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&fac.p))) ||
        FAILED(fac->CreateDecoderFromFilename(path.c_str(), nullptr, GENERIC_READ, WICDecodeMetadataCacheOnDemand, &dec)) ||
        FAILED(dec->GetFrame(0, &fr)))
        return false;
    UINT iw = 0, ih = 0;
    WICPixelFormatGUID src;
    if (FAILED(fr->GetSize(&iw, &ih)) || FAILED(fr->GetPixelFormat(&src)) || !iw || !ih) return false;
    w = static_cast<int>(iw); h = static_cast<int>(ih);
    out.resize(static_cast<size_t>(iw) * ih);
    if (IsEqualGUID(src, GUID_WICPixelFormat16bppGray)) {  // our 16-bit files: no conversion
        std::vector<uint16_t> px(out.size());
        if (FAILED(fr->CopyPixels(nullptr, iw * 2, static_cast<UINT>(px.size() * 2), reinterpret_cast<BYTE*>(px.data()))))
            return false;
        for (size_t i = 0; i < px.size(); ++i) out[i] = px[i] / 65535.f;
        return true;
    }
    ComRef<IWICFormatConverter> cv;  // anything else: 8-bit BGRA, the matte is in the colour channels
    if (FAILED(fac->CreateFormatConverter(&cv)) ||
        FAILED(cv->Initialize(fr.p, GUID_WICPixelFormat32bppBGRA, WICBitmapDitherTypeNone, nullptr, 0,
                              WICBitmapPaletteTypeCustom)))
        return false;
    std::vector<uint8_t> px(out.size() * 4);
    if (FAILED(cv->CopyPixels(nullptr, iw * 4, static_cast<UINT>(px.size()), px.data()))) return false;
    for (size_t i = 0; i < out.size(); ++i) out[i] = px[i * 4 + 2] / 255.f;
    return true;
}

static uint16_t toHalf(float f) {
    uint32_t x; std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = static_cast<int32_t>((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign);
        m |= 0x800000u;
        const uint32_t sh = static_cast<uint32_t>(14 - e);
        uint32_t hm = m >> sh;
        if ((m >> (sh - 1)) & 1u) ++hm;
        return static_cast<uint16_t>(sign | hm);
    }
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    uint32_t hv = sign | (static_cast<uint32_t>(e) << 10) | (m >> 13);
    if (m & 0x1000u) ++hv;
    return static_cast<uint16_t>(hv);
}

static float fromHalf(uint16_t hv) {
    const uint32_t s = (hv & 0x8000u) << 16, e = (hv >> 10) & 0x1fu, m = hv & 0x3ffu;
    if (e == 0) { float v = std::ldexp(static_cast<float>(m), -24); return s ? -v : v; }
    uint32_t x = e == 31 ? (s | 0x7f800000u | (m << 13)) : (s | ((e - 15 + 127) << 23) | (m << 13));
    float f; std::memcpy(&f, &x, 4);
    return f;
}

// Uncompressed scanline OpenEXR with channels A and Y (same matte), half or float.
static bool writeExr(const std::wstring& path, const std::vector<float>& a, int w, int h, bool full) {
    std::string hdr;
    auto put = [&](const void* d, size_t n) { hdr.append(static_cast<const char*>(d), n); };
    auto i32 = [&](int32_t v) { put(&v, 4); };
    auto f32 = [&](float v) { put(&v, 4); };
    auto attr = [&](const char* name, const char* type, int32_t size) {
        hdr += name; hdr += '\0'; hdr += type; hdr += '\0'; i32(size);
    };
    const int32_t pixelType = full ? 2 : 1;
    attr("channels", "chlist", 2 * 18 + 1);
    for (const char* c : {"A", "Y"}) { hdr += c; hdr += '\0'; i32(pixelType); hdr.append(4, '\0'); i32(1); i32(1); }
    hdr += '\0';
    attr("compression", "compression", 1); hdr += '\0';
    attr("dataWindow", "box2i", 16); i32(0); i32(0); i32(w - 1); i32(h - 1);
    attr("displayWindow", "box2i", 16); i32(0); i32(0); i32(w - 1); i32(h - 1);
    attr("lineOrder", "lineOrder", 1); hdr += '\0';
    attr("pixelAspectRatio", "float", 4); f32(1.f);
    attr("screenWindowCenter", "v2f", 8); f32(0.f); f32(0.f);
    attr("screenWindowWidth", "float", 4); f32(1.f);
    hdr += '\0';

    const size_t bps = full ? 4 : 2, lineData = 2 * static_cast<size_t>(w) * bps;
    FILE* fp = _wfopen(path.c_str(), L"wb");
    if (!fp) return false;
    const uint8_t magic[8] = {0x76, 0x2f, 0x31, 0x01, 2, 0, 0, 0};
    bool ok = std::fwrite(magic, 1, 8, fp) == 8 && std::fwrite(hdr.data(), 1, hdr.size(), fp) == hdr.size();
    uint64_t off = 8 + hdr.size() + 8ull * h;
    for (int y = 0; ok && y < h; ++y, off += 8 + lineData) ok = std::fwrite(&off, 8, 1, fp) == 1;
    std::vector<uint8_t> line(8 + lineData);
    for (int y = 0; ok && y < h; ++y) {
        int32_t yy = y, sz = static_cast<int32_t>(lineData);
        std::memcpy(&line[0], &yy, 4); std::memcpy(&line[4], &sz, 4);
        for (int c = 0; c < 2; ++c)
            for (int x = 0; x < w; ++x) {
                float v = a[static_cast<size_t>(y) * w + x];
                uint8_t* d = &line[8 + (static_cast<size_t>(c) * w + x) * bps];
                if (full) std::memcpy(d, &v, 4);
                else { uint16_t hv = toHalf(v); std::memcpy(d, &hv, 2); }
            }
        ok = std::fwrite(line.data(), 1, line.size(), fp) == line.size();
    }
    ok = (std::fclose(fp) == 0) && ok;
    if (!ok) DeleteFileW(path.c_str());
    return ok;
}

// Reads the uncompressed EXRs written above (channel A, else Y, else the first one).
static bool readExr(const std::wstring& path, std::vector<float>& out, int& w, int& h) {
    FILE* fp = _wfopen(path.c_str(), L"rb");
    if (!fp) return false;
    std::fseek(fp, 0, SEEK_END);
    long n = std::ftell(fp);
    std::fseek(fp, 0, SEEK_SET);
    std::vector<uint8_t> f(n > 0 ? static_cast<size_t>(n) : 0);
    bool got = n > 8 && std::fread(f.data(), 1, f.size(), fp) == f.size();
    std::fclose(fp);
    if (!got || f[0] != 0x76 || f[1] != 0x2f || f[2] != 0x31 || f[3] != 0x01) return false;
    size_t i = 8;
    auto cstr = [&](std::string& s) {
        s.clear();
        while (i < f.size() && f[i]) s += static_cast<char>(f[i++]);
        return i++ < f.size();
    };
    struct Ch { std::string name; int type; };
    std::vector<Ch> chans;
    int comp = -1, dw[4] = {0, 0, -1, -1};
    for (;;) {
        std::string name, type;
        if (!cstr(name)) return false;
        if (name.empty()) break;
        if (!cstr(type) || i + 4 > f.size()) return false;
        int32_t sz; std::memcpy(&sz, &f[i], 4); i += 4;
        if (sz < 0 || i + static_cast<size_t>(sz) > f.size()) return false;
        const size_t end = i + static_cast<size_t>(sz);
        if (name == "channels") {
            while (i < end && f[i]) {
                Ch c; cstr(c.name);
                if (i + 16 > end) return false;
                int32_t t; std::memcpy(&t, &f[i], 4); c.type = t; i += 16;
                chans.push_back(c);
            }
        } else if (name == "compression") {
            comp = f[i];
        } else if (name == "dataWindow" && sz == 16) {
            std::memcpy(dw, &f[i], 16);
        }
        i = end;
    }
    w = dw[2] - dw[0] + 1; h = dw[3] - dw[1] + 1;
    if (comp != 0 || chans.empty() || w <= 0 || h <= 0) return false;
    size_t pick = 0;
    for (size_t c = 0; c < chans.size(); ++c) if (chans[c].name == "A") { pick = c; break; }
    if (chans[pick].name != "A")
        for (size_t c = 0; c < chans.size(); ++c) if (chans[c].name == "Y") { pick = c; break; }
    auto bytesOf = [](int t) { return t == 1 ? 2 : 4; };
    size_t before = 0;
    for (size_t c = 0; c < pick; ++c) before += static_cast<size_t>(bytesOf(chans[c].type)) * w;
    out.assign(static_cast<size_t>(w) * h, 0.f);
    const size_t tbl = i;
    if (tbl + 8ull * h > f.size()) return false;
    for (int y = 0; y < h; ++y) {
        uint64_t off; std::memcpy(&off, &f[tbl + 8ull * y], 8);
        if (off + 8 > f.size()) return false;
        int32_t ly; std::memcpy(&ly, &f[off], 4);
        const int row = ly - dw[1];
        const size_t base = off + 8 + before;
        if (row < 0 || row >= h || base + static_cast<size_t>(bytesOf(chans[pick].type)) * w > f.size()) return false;
        for (int x = 0; x < w; ++x) {
            float v;
            if (chans[pick].type == 1) { uint16_t hv; std::memcpy(&hv, &f[base + 2ull * x], 2); v = fromHalf(hv); }
            else if (chans[pick].type == 2) std::memcpy(&v, &f[base + 4ull * x], 4);
            else { uint32_t u; std::memcpy(&u, &f[base + 4ull * x], 4); v = static_cast<float>(u); }
            out[static_cast<size_t>(row) * w + x] = v;
        }
    }
    return true;
}

static bool readMask(const std::wstring& path, std::vector<float>& out, int& w, int& h) {
    const size_t n = path.size();
    if (n > 4 && _wcsicmp(path.c_str() + n - 4, L".exr") == 0) return readExr(path, out, w, h);
    return readPng(path, out, w, h);
}

static bool writeMask(const std::wstring& path, int format, bool fullFloat, const std::vector<float>& a, int w, int h) {
    if (format == kBakeExr) return writeExr(path, a, w, h, fullFloat);
    return writePng(path, a, w, h, format == kBakePng16);
}

// Bilinear resize of a matte read from disk to the render size (e.g. proxy renders).
static void resizeMask(const std::vector<float>& in, int iw, int ih, std::vector<float>& out, int w, int h) {
    out.assign(static_cast<size_t>(w) * h, 0.f);
    if (iw == w && ih == h) { out = in; return; }
    for (int y = 0; y < h; ++y) {
        const double sy = (y + 0.5) * ih / h - 0.5;
        const int y0 = std::max(0, std::min(ih - 1, static_cast<int>(std::floor(sy)))), y1 = std::min(ih - 1, y0 + 1);
        const float fy = static_cast<float>(std::min(1.0, std::max(0.0, sy - y0)));
        for (int x = 0; x < w; ++x) {
            const double sx = (x + 0.5) * iw / w - 0.5;
            const int x0 = std::max(0, std::min(iw - 1, static_cast<int>(std::floor(sx)))), x1 = std::min(iw - 1, x0 + 1);
            const float fx = static_cast<float>(std::min(1.0, std::max(0.0, sx - x0)));
            const float a = in[static_cast<size_t>(y0) * iw + x0] * (1 - fx) + in[static_cast<size_t>(y0) * iw + x1] * fx;
            const float b = in[static_cast<size_t>(y1) * iw + x0] * (1 - fx) + in[static_cast<size_t>(y1) * iw + x1] * fx;
            out[static_cast<size_t>(y) * w + x] = a * (1 - fy) + b * fy;
        }
    }
}

// ---------------------------------------------------------------- params

static OfxPropertySetHandle defineParam(OfxParamSetHandle ps, const char* type, const char* name,
                                        const char* label, const char* hint, const char* parent = nullptr) {
    OfxPropertySetHandle p = nullptr;
    gParam->paramDefine(ps, type, name, &p);
    gProp->propSetString(p, kOfxPropLabel, 0, label);
    gProp->propSetString(p, kOfxParamPropScriptName, 0, name);
    if (hint) gProp->propSetString(p, kOfxParamPropHint, 0, hint);
    if (parent) gProp->propSetString(p, kOfxParamPropParent, 0, parent);
    return p;
}

// All control groups live in the "AI MATTE" tab (Nuke shows tab groups as tabs; other hosts as a group).
static void defineGroup(OfxParamSetHandle ps, const char* name, const char* label, bool open) {
    OfxPropertySetHandle p = defineParam(ps, kOfxParamTypeGroup, name, label, nullptr, "grpMain");
    gProp->propSetInt(p, kOfxParamPropGroupOpen, 0, open ? 1 : 0);
}

static void choices(OfxPropertySetHandle p, std::initializer_list<const char*> opts, int def) {
    int i = 0;
    for (const char* o : opts) gProp->propSetString(p, kOfxParamPropChoiceOption, i++, o);
    gProp->propSetInt(p, kOfxParamPropDefault, 0, def);
    gProp->propSetInt(p, kOfxParamPropAnimates, 0, 0);
}

static void rangeI(OfxPropertySetHandle p, int def, int mn, int mx, int dmn, int dmx) {
    gProp->propSetInt(p, kOfxParamPropDefault, 0, def);
    gProp->propSetInt(p, kOfxParamPropMin, 0, mn);
    gProp->propSetInt(p, kOfxParamPropMax, 0, mx);
    gProp->propSetInt(p, kOfxParamPropDisplayMin, 0, dmn);
    gProp->propSetInt(p, kOfxParamPropDisplayMax, 0, dmx);
    gProp->propSetInt(p, kOfxParamPropAnimates, 0, 0);
}

static void rangeD(OfxPropertySetHandle p, double def, double mn, double mx, double dmn, double dmx) {
    gProp->propSetDouble(p, kOfxParamPropDefault, 0, def);
    gProp->propSetDouble(p, kOfxParamPropMin, 0, mn);
    gProp->propSetDouble(p, kOfxParamPropMax, 0, mx);
    gProp->propSetDouble(p, kOfxParamPropDisplayMin, 0, dmn);
    gProp->propSetDouble(p, kOfxParamPropDisplayMax, 0, dmx);
    gProp->propSetInt(p, kOfxParamPropAnimates, 0, 0);
}

static void defBool(OfxPropertySetHandle p, bool def) {
    gProp->propSetInt(p, kOfxParamPropDefault, 0, def ? 1 : 0);
    gProp->propSetInt(p, kOfxParamPropAnimates, 0, 0);
}

// A read-only text block of the User Guide.
static void guideText(OfxPropertySetHandle p, const char* text) {
    // Hosts show a label param's text without its label, so the section title goes into the text.
    char* title = nullptr;
    gProp->propGetString(p, kOfxPropLabel, 0, &title);
    std::string head = title ? title : "";
    std::transform(head.begin(), head.end(), head.begin(), [](unsigned char ch) { return static_cast<char>(std::toupper(ch)); });
    const std::string full = head + "\n" + std::string(head.size(), '-') + "\n" + text + "\n ";
    gProp->propSetString(p, kOfxParamPropStringMode, 0, kOfxParamStringIsLabel);
    gProp->propSetString(p, kOfxParamPropDefault, 0, full.c_str());
    gProp->propSetInt(p, kOfxParamPropAnimates, 0, 0);
    gProp->propSetInt(p, kOfxParamPropPersistant, 0, 0);
    gProp->propSetInt(p, kOfxParamPropEvaluateOnChange, 0, 0);
}

static const char* kToolParams[] = {"toolSelect", "toolBox", "toolPoint", "toolRefine"};

static void defineParams(OfxParamSetHandle ps) {
    OfxPropertySetHandle p;

    p = defineParam(ps, kOfxParamTypeGroup, "grpMain", "AI MATTE", nullptr);
    gProp->propSetInt(p, kOfxParamPropGroupOpen, 0, 1);
    gProp->propSetInt(p, "FnOfxParamPropGroupIsTab", 0, 1);

    // Hidden: the objects drawn in the viewer.
    p = defineParam(ps, kOfxParamTypeString, "scene", "Scene", "Objects drawn in the viewer (internal).", "grpMain");
    gProp->propSetString(p, kOfxParamPropStringMode, 0, kOfxParamStringIsMultiLine);
    gProp->propSetString(p, kOfxParamPropDefault, 0, "");
    gProp->propSetInt(p, kOfxParamPropAnimates, 0, 0);
    gProp->propSetInt(p, kOfxParamPropSecret, 0, 1);

    // Use AI MATTE (this tab) / Use CorridorKey (CorridorKey tab): what the node outputs. One is always on.
    p = defineParam(ps, kOfxParamTypeBoolean, "useAiMatte", "Use AI MATTE",
        "On: this node outputs the AI MATTE result. Off: it outputs the CorridorKey key (Use CorridorKey on the "
        "CorridorKey tab, for green / blue screens).", "grpMain");
    gProp->propSetInt(p, kOfxParamPropDefault, 0, 1);
    gProp->propSetInt(p, kOfxParamPropAnimates, 0, 0);
    // What the node outputs (0 AI MATTE, 1 CorridorKey): set by the two checkboxes, hidden.
    p = defineParam(ps, kOfxParamTypeChoice, "engine", "Output", nullptr, "grpMain");
    choices(p, {"AI MATTE", "CorridorKey"}, 0);
    gProp->propSetInt(p, kOfxParamPropSecret, 0, 1);

    // Input Color
    defineGroup(ps, "grpInput", "Input Color", true);
    p = defineParam(ps, kOfxParamTypeChoice, "applyLut", "Apply sRGB LUT",
        "How the AI reads the image. Auto: convert scene-linear to sRGB in Nuke/Fusion/Natron, "
        "use the image as-is in Resolve. The output image itself is never changed.", "grpInput");
    choices(p, {"Auto", "On (input is scene linear)", "Off (input is display / Rec.709)"}, kLutAuto);

    // Display Mode
    defineGroup(ps, "grpDisplay", "Display Mode", true);
    p = defineParam(ps, kOfxParamTypeChoice, "displayMode", "Display Mode",
        "Matte Overlay: source with each object's matte tinted in its own colour (1st red, 2nd blue, 3rd green, ...); "
        "alpha is the matte. Alpha: white matte. Premultiplied: source x matte. RGB + Alpha: source with the matte "
        "as alpha. Colour Mattes (RGB): each object's matte in its colour over black.",
        "grpDisplay");
    choices(p, {"Matte Overlay", "Alpha", "Premultiplied RGBA", "RGB + Alpha", "Colour Mattes (RGB)"}, kDispOverlay);

    // Tracking Mode
    defineGroup(ps, "grpTracking", "Tracking Mode", true);
    p = defineParam(ps, kOfxParamTypeChoice, "trackingMode", "Mode",
        "Locked Init Frame: objects are added only on the Init Frame and followed through the shot; on other "
        "frames a dragged box becomes a correction key. "
        "Dynamic Init Frame: adding an object on another frame makes it the new Init Frame. "
        "No Init Frame: every frame is matted on its own with the same boxes/points (no tracking). "
        "Manual: like Locked, but frames are only tracked one step at a time from frames already tracked "
        "(play or step), so a far jump never starts a long tracking run.", "grpTracking");
    choices(p, {"Locked Init Frame", "Dynamic Init Frame", "No Init Frame", "Manual"}, kTrackLocked);
    p = defineParam(ps, kOfxParamTypeBoolean, "lockedInit", "Locked Init Frame (old)", "Replaced by Mode.", "grpTracking");
    defBool(p, true);
    gProp->propSetInt(p, kOfxParamPropSecret, 0, 1);
    p = defineParam(ps, kOfxParamTypeInteger, "initFrame", "Init Frame",
        "The frame the objects are drawn on; tracking runs forwards and backwards from here.", "grpTracking");
    rangeI(p, 1, -1000000, 1000000, 0, 1000);
    defineParam(ps, kOfxParamTypePushButton, "gotoInit", "Go to Init Frame",
        "Jump to the Init Frame.", "grpTracking");
    // Hidden: controls of v0.x that V2 replaced, so scripts saved with them still open without warnings.
    p = defineParam(ps, kOfxParamTypeDouble, "shrinkGrow", "Shrink / Grow (old)", "Replaced by Mask Shrink/Grow.", "grpTracking");
    rangeD(p, 0.0, -200.0, 200.0, -20.0, 20.0);
    gProp->propSetInt(p, kOfxParamPropSecret, 0, 1);
    p = defineParam(ps, kOfxParamTypeRGB, "overlayColour", "Mask Input Color (old)", "Replaced by Mask Overlay Color.", "grpTracking");
    gProp->propSetInt(p, kOfxParamPropAnimates, 0, 0);
    gProp->propSetInt(p, kOfxParamPropSecret, 0, 1);
    p = defineParam(ps, kOfxParamTypeDouble, "overlayOpacity", "Overlay Opacity (old)", "Replaced by Mask Overlay Color.", "grpTracking");
    rangeD(p, 0.55, 0.0, 1.0, 0.0, 1.0);
    gProp->propSetInt(p, kOfxParamPropSecret, 0, 1);
    p = defineParam(ps, kOfxParamTypeInteger, "trackEpoch", "Track Epoch", "Internal: bumped by Reset Track.", "grpTracking");
    rangeI(p, 0, 0, 1 << 30, 0, 100);
    gProp->propSetInt(p, kOfxParamPropSecret, 0, 1);

    // Bake Tracking Cache
    defineGroup(ps, "grpBake", "Bake Tracking Cache", true);
    p = defineParam(ps, kOfxParamTypeBoolean, "bakeEnable", "Freeze and Bake Masks to Disk (Press Play to Write)",
        "On: every frame rendered at full resolution is written to the cache folder, and a frame already there is "
        "read back instead of asking the AI (frozen: later changes do not affect it). Press play once to bake the "
        "shot. Delete the files (Open Cache Folder) or turn this off to recompute.", "grpBake");
    defBool(p, false);
    p = defineParam(ps, kOfxParamTypeBoolean, "bakeLimit", "Limit Bake to Frame Range",
        "Only bake and read frames from Bake From to Bake To.", "grpBake");
    defBool(p, false);
    p = defineParam(ps, kOfxParamTypeInteger, "bakeFrom", "Bake From", "First frame to bake.", "grpBake");
    rangeI(p, 1, -1000000, 1000000, 0, 10000);
    p = defineParam(ps, kOfxParamTypeInteger, "bakeTo", "Bake To", "Last frame to bake.", "grpBake");
    rangeI(p, 1, -1000000, 1000000, 0, 10000);
    p = defineParam(ps, kOfxParamTypeChoice, "bakeFormat", "Cache Format",
        "PNG 8-bit: grey matte with the same matte as alpha. PNG 16-bit: grey matte. EXR: matte in channels A and Y.",
        "grpBake");
    choices(p, {"PNG - Mask (8-bit, Luma + Alpha)", "PNG - Mask (16-bit, Luma)", "EXR - Mask (Luma + Alpha)"}, kBakePng8);
    p = defineParam(ps, kOfxParamTypeBoolean, "bakeFloat", "32-bit Float EXR (off = 16-bit half)",
        "EXR only: store 32-bit float instead of 16-bit half.", "grpBake");
    defBool(p, false);
    gProp->propSetInt(p, kOfxParamPropEnabled, 0, 0);
    p = defineParam(ps, kOfxParamTypeString, "bakePrefix", "Name Prefix",
        "File name; #### is replaced by the frame number (padded to the number of #).", "grpBake");
    gProp->propSetString(p, kOfxParamPropStringMode, 0, kOfxParamStringIsSingleLine);
    gProp->propSetString(p, kOfxParamPropDefault, 0, "freeaimatte.####");
    gProp->propSetInt(p, kOfxParamPropAnimates, 0, 0);
    p = defineParam(ps, kOfxParamTypeString, "bakeFolder", "Cache Folder",
        "Folder for the baked masks. Empty: %USERPROFILE%\\FreeAiMatte\\cache. Use a different folder or prefix "
        "for each node.", "grpBake");
    gProp->propSetString(p, kOfxParamPropStringMode, 0, kOfxParamStringIsDirectoryPath);
    gProp->propSetString(p, kOfxParamPropDefault, 0, "");
    gProp->propSetInt(p, kOfxParamPropAnimates, 0, 0);
    defineParam(ps, kOfxParamTypePushButton, "openCacheFolder", "Open Cache Folder",
        "Open the cache folder in File Explorer.", "grpBake");

    // Object Tools
    defineGroup(ps, "grpTools", "Object Tools", true);
    p = defineParam(ps, kOfxParamTypeBoolean, "toolSelect", "Select / Edit",
        "Click an object to select it. Drag a box (or its + handle) to move it, drag a round corner handle to "
        "resize, drag a point to move it. On a tracked frame this sets a correction key. "
        "Delete / Backspace in the viewer removes the selected object (on a frame with a key: the key).", "grpTools");
    defBool(p, true);
    p = defineParam(ps, kOfxParamTypeBoolean, "toolBox", "Add Bbox Object",
        "Drag a box around an object in the viewer to add it.", "grpTools");
    defBool(p, false);
    p = defineParam(ps, kOfxParamTypeBoolean, "toolPoint", "Add Point Object",
        "Click on an object in the viewer to add it.", "grpTools");
    defBool(p, false);
    p = defineParam(ps, kOfxParamTypeBoolean, "toolRefine", "Add FG/BG Refine Point",
        "Click to add a foreground point to the selected object; Shift+click adds a background point. "
        "Click an existing refine point to flip it between FG and BG.", "grpTools");
    defBool(p, false);
    p = defineParam(ps, kOfxParamTypeChoice, "detailLevel", "Point Detail Level",
        "For point objects: matte the whole object, a part of it, or a smaller sub-part.", "grpTools");
    choices(p, {"Whole Object", "Part", "Sub-part"}, 0);
    p = defineParam(ps, kOfxParamTypeString, "textPrompt", "Add Object by Text",
        "Type what to find (e.g. person, dog, red car), then press Submit Prompt.", "grpTools");
    gProp->propSetString(p, kOfxParamPropStringMode, 0, kOfxParamStringIsSingleLine);
    gProp->propSetString(p, kOfxParamPropDefault, 0, "");
    gProp->propSetInt(p, kOfxParamPropAnimates, 0, 0);
    gProp->propSetInt(p, kOfxParamPropEvaluateOnChange, 0, 0);
    defineParam(ps, kOfxParamTypePushButton, "submitPrompt", "Submit Prompt",
        "Add a text object from 'Add Object by Text'.", "grpTools");
    p = defineParam(ps, kOfxParamTypeDouble, "scoreThreshold", "Score threshold",
        "Text objects: minimum detection confidence.", "grpTools");
    rangeD(p, 0.4, 0.0, 1.0, 0.0, 1.0);
    p = defineParam(ps, kOfxParamTypeDouble, "iouThreshold", "IoU threshold",
        "Point objects: a candidate mask the model is less sure of than this is replaced by its best guess.",
        "grpTools");
    rangeD(p, 0.5, 0.0, 1.0, 0.0, 1.0);
    defineParam(ps, kOfxParamTypePushButton, "deleteSelected", "Delete Selected Object",
        "Remove the object selected in the viewer.", "grpTools");

    // Tracking Options
    defineGroup(ps, "grpTrackOpts", "Tracking Options", false);
    // Tracking always uses SAM 3.1 (the server falls back to SAM 2.1 by itself on GPUs where SAM 3.1
    // cannot run). The old Tracker Model choice is kept hidden so scripts that saved it still open cleanly.
    p = defineParam(ps, kOfxParamTypeChoice, "trackerModel", "Tracker Model", "Not used: tracking uses SAM 3.1.",
                    "grpTrackOpts");
    choices(p, {"SAM 2.1", "SAM 3.1"}, 1);
    gProp->propSetInt(p, kOfxParamPropSecret, 0, 1);
    p = defineParam(ps, kOfxParamTypeChoice, "cropMode", "Crop Mode",
        "What the tracker looks at. Union: objects close together share one tight crop, objects far apart get "
        "their own, so the AI only reads the selected areas (recommended). Per Object: a crop and tracker for each object (best for objects far apart, slower). "
        "Off: the whole frame.", "grpTrackOpts");
    choices(p, {"Union (Recommended)", "Per Object", "Off (Full Frame)"}, 0);
    p = defineParam(ps, kOfxParamTypeDouble, "cropPadding", "Crop Padding (%)",
        "Room around the objects in the crop, as % of their size. More = keeps fast objects inside the crop and lets the tracker tell look-alike objects apart when they cross (50 tested; below 40 SAM 3.1 can grab both).",
        "grpTrackOpts");
    rangeD(p, 50.0, 0.0, 100.0, 0.0, 100.0);
    p = defineParam(ps, kOfxParamTypeDouble, "cropStabilize", "Crop Stabilize %",
        "Smooths how the crop follows the objects (less jitter). The crop always still holds the objects.",
        "grpTrackOpts");
    rangeD(p, 0.0, 0.0, 95.0, 0.0, 20.0);
    p = defineParam(ps, kOfxParamTypeDouble, "cropAspect", "Crop Aspect Limit",
        "Longest crop side / shortest side at most this (very thin crops track worse).", "grpTrackOpts");
    rangeD(p, 1.5, 1.0, 4.0, 1.0, 1.8);
    p = defineParam(ps, kOfxParamTypeInteger, "edgePadding", "Edge Padding",
        "Extra pixels around the crop (at Working Size).", "grpTrackOpts");
    rangeI(p, 20, 0, 1000, 0, 100);
    p = defineParam(ps, kOfxParamTypeBoolean, "enrichFirst", "Enrich First Frame",
        "Start tracking from the edge-refined matte of the Init Frame instead of the coarse mask "
        "(keeps thin parts such as fingers and hair strands).", "grpTrackOpts");
    defBool(p, true);
    p = defineParam(ps, kOfxParamTypeBoolean, "autoFitBox", "Auto Fit BBox to Mask",
        "On tracked frames each box hugs the matte the AI found; off, it keeps the size you drew. On the Init "
        "Frame the box always stays exactly as you drew it.",
        "grpTrackOpts");
    defBool(p, true);
    p = defineParam(ps, kOfxParamTypeBoolean, "reassignOnDrag", "Re-assign Object on Drag",
        "Moving a box object clears its refine points, so the AI picks whatever is inside the box at its new place.",
        "grpTrackOpts");
    defBool(p, false);

    // Refiners
    defineGroup(ps, "grpRefine", "Refiners", true);
    p = defineParam(ps, kOfxParamTypeChoice, "maskOutput", "Mask Output",
        "HQ Refiner: soft, detailed edges (hair, motion blur). Coarse Mask: hard mask straight from SAM (fast).",
        "grpRefine");
    choices(p, {"HQ Refiner", "Coarse Mask"}, 0);
    p = defineParam(ps, kOfxParamTypeChoice, "refinerModel", "Refiner Model",
        "ViTMatte Hair: trained on hair-rich images, keeps hair strands and fine detail (recommended). "
        "ViTMatte Classic: the original weights, smoother and simpler edges. "
        "MatAnyone 2 (optional): video matting made for people; while tracking it follows the shot frame by "
        "frame from the Init Frame, for steadier hair and motion blur. Non-commercial license.", "grpRefine");
    choices(p, {"ViTMatte Hair (Distinctions-646)", "ViTMatte Classic (Composition-1k)",
                "MatAnyone 2 (video, people)"}, 0);
    p = defineParam(ps, kOfxParamTypeChoice, "refineAt", "Refine At",
        "Full Resolution: the edge refiner reads the source pixels (up to 4096 px), for the finest hair and soft "
        "edges. Working Size: faster, but less edge detail on footage larger than Working Size.", "grpRefine");
    choices(p, {"Full Resolution (best edges)", "Working Size (faster)"}, 0);
    p = defineParam(ps, kOfxParamTypeBoolean, "showTrimap", "Show Trimap",
        "Show the trimap over the image: white = sure foreground, grey = edge band the refiner solves, "
        "black = sure background.", "grpRefine");
    defBool(p, false);
    p = defineParam(ps, kOfxParamTypeBoolean, "trimapPreBlur", "Trimap Pre-Blur",
        "Smooth the coarse mask before building the trimap (removes jagged steps).", "grpRefine");
    defBool(p, false);
    p = defineParam(ps, kOfxParamTypeInteger, "trimapErode", "Trimap Erode",
        "Pixels the edge band reaches inside the object (source pixels). The AI's rough mask often already "
        "covers the inner hair: the refiner can only soften what is inside the band.", "grpRefine");
    rangeI(p, 15, 0, 200, 0, 50);
    p = defineParam(ps, kOfxParamTypeInteger, "trimapDilate", "Trimap Dilate",
        "Pixels the edge band reaches outside the object (source pixels). The refiner only finds hair inside "
        "this band: raise it for big or curly hair and motion blur.", "grpRefine");
    rangeI(p, 40, 0, 400, 0, 100);
    p = defineParam(ps, kOfxParamTypeDouble, "trimapOpacity", "Trimap Opacity", "Strength of Show Trimap.",
        "grpRefine");
    rangeD(p, 0.6, 0.0, 1.0, 0.0, 1.0);

    // Scene Cleanup
    defineGroup(ps, "grpCleanup", "Scene Cleanup", false);
    defineParam(ps, kOfxParamTypePushButton, "resetScene", "Reset Scene", "Delete all objects.", "grpCleanup");
    defineParam(ps, kOfxParamTypePushButton, "resetTrack", "Reset Track",
        "Forget the tracking results and track again from the Init Frame (e.g. after changing the clip upstream).",
        "grpCleanup");

    // UI Appearance
    defineGroup(ps, "grpUi", "UI Appearance", false);
    p = defineParam(ps, kOfxParamTypeBoolean, "pinPanel", "Pin Object Panel On Screen",
        "Keep the object list in the top-left corner of the viewer instead of beside the image, so it stays in "
        "view when you zoom in.", "grpUi");
    defBool(p, false);
    p = defineParam(ps, kOfxParamTypeBoolean, "showOverlay", "Show Canvas Overlay",
        "Show boxes, points, crop outlines and the object list in the viewer. Off: only the picture (nothing can "
        "be clicked in the viewer).", "grpUi");
    defBool(p, true);
    p = defineParam(ps, kOfxParamTypeBoolean, "showLabels", "Show Labels", "Show object names in the viewer.", "grpUi");
    defBool(p, true);
    p = defineParam(ps, kOfxParamTypeRGBA, "maskOverlayColor", "Mask Overlay Color",
        "4th value: strength of the Matte Overlay tint. Colour: tint of mattes from the Mask Prompt / Refiner Direct "
        "inputs (objects keep their own colours: red, blue, green, ...).", "grpUi");
    gProp->propSetDouble(p, kOfxParamPropDefault, 0, 1.0);
    gProp->propSetDouble(p, kOfxParamPropDefault, 1, 0.0);
    gProp->propSetDouble(p, kOfxParamPropDefault, 2, 0.0);
    gProp->propSetDouble(p, kOfxParamPropDefault, 3, 0.5);
    gProp->propSetInt(p, kOfxParamPropAnimates, 0, 0);
    p = defineParam(ps, kOfxParamTypeRGBA, "overlayUiColor", "Overlay UI Color",
        "Colour of the AI crop outlines and of the object list's frame and title.", "grpUi");
    gProp->propSetDouble(p, kOfxParamPropDefault, 0, 0.0);
    gProp->propSetDouble(p, kOfxParamPropDefault, 1, 0.652);
    gProp->propSetDouble(p, kOfxParamPropDefault, 2, 1.0);
    gProp->propSetDouble(p, kOfxParamPropDefault, 3, 1.0);
    gProp->propSetInt(p, kOfxParamPropAnimates, 0, 0);
    p = defineParam(ps, kOfxParamTypeDouble, "overlayScale", "Canvas Overlay Scale",
        "Size of the handles, labels and object list in the viewer.", "grpUi");
    rangeD(p, 1.0, 0.25, 3.0, 0.25, 3.0);
    p = defineParam(ps, kOfxParamTypeBoolean, "showPanel", "Show Object List",
        "Show the object list in the viewer.", "grpUi");
    defBool(p, true);

    // Pre Processing
    defineGroup(ps, "grpPre", "Pre Processing", false);
    p = defineParam(ps, kOfxParamTypeDouble, "inBlack", "Input Levels: Black",
        "Levels of the picture the AI looks at (the output picture is not changed). Raise to push dark "
        "background away from the subject.", "grpPre");
    rangeD(p, 0.0, 0.0, 1.0, 0.0, 1.0);
    p = defineParam(ps, kOfxParamTypeDouble, "inWhite", "Input Levels: White",
        "Lower to brighten the picture the AI looks at.", "grpPre");
    rangeD(p, 1.0, 0.0, 1.0, 0.0, 1.0);
    p = defineParam(ps, kOfxParamTypeDouble, "inGamma", "Input Levels: Gamma",
        "Above 1 brightens the mid-tones the AI looks at, below 1 darkens them.", "grpPre");
    rangeD(p, 1.0, 0.05, 5.0, 0.05, 5.0);
    p = defineParam(ps, kOfxParamTypeDouble, "binThreshold", "Binarize Threshold",
        "The AI's rough mask counts as solid where it is above this value (0-255), before the edges are refined. "
        "Lower takes more, higher takes less.", "grpPre");
    rangeD(p, 100.0, 0.0, 255.0, 0.0, 255.0);
    p = defineParam(ps, kOfxParamTypeDouble, "removeSprinkles", "Remove Sprinkles (px)",
        "Remove loose specks of mask smaller than this area (pixels). The largest piece is always kept.", "grpPre");
    rangeD(p, 100.0, 0.0, 1000000.0, 0.0, 20000.0);
    p = defineParam(ps, kOfxParamTypeDouble, "fillHoles", "Fill Holes (px)",
        "Fill holes inside the mask smaller than this area (pixels).", "grpPre");
    rangeD(p, 0.0, 0.0, 1000000.0, 0.0, 10000.0);
    p = defineParam(ps, kOfxParamTypeDouble, "edgeSmooth", "Binary Edge Smooth",
        "Smooth the jagged outline of the rough mask (pixels) before the edges are refined.", "grpPre");
    rangeD(p, 0.0, 0.0, 100.0, 0.0, 25.0);
    p = defineParam(ps, kOfxParamTypeDouble, "maskGrow", "Mask Shrink/Grow",
        "Shrink (negative) or grow (positive) the rough mask in pixels, before the edges are refined.", "grpPre");
    rangeD(p, 0.0, -500.0, 500.0, -50.0, 50.0);
    p = defineParam(ps, kOfxParamTypeInteger, "workingSize", "Working Size",
        "Longest side (pixels) the AI finds and tracks objects at. Higher = finer, slower, more GPU memory.", "grpPre");
    rangeI(p, 1920, 256, 8192, 512, 4096);

    // Post Processing
    defineGroup(ps, "grpPost", "Post Processing", false);
    p = defineParam(ps, kOfxParamTypeChoice, "compositeMode", "Mask Composite Mode",
        "How the AI matte is combined with the alpha already in the Source. Add to Mask: both. Subtract from Mask: "
        "the Source alpha minus the AI matte. Intersect with Mask: only where both are. Replace Mask: the AI matte "
        "only. A Source without alpha (or with solid alpha) always gives the AI matte.", "grpPost");
    choices(p, {"Add to Mask", "Subtract from Mask", "Intersect with Mask", "Replace Mask"}, 0);
    p = defineParam(ps, kOfxParamTypeDouble, "outBlack", "Output Levels: Black",
        "Matte values below this become 0 (cleans faint haze).", "grpPost");
    rangeD(p, 0.0, 0.0, 1.0, 0.0, 1.0);
    p = defineParam(ps, kOfxParamTypeDouble, "outWhite", "Output Levels: White",
        "Matte values above this become 1 (fills weak cores).", "grpPost");
    rangeD(p, 1.0, 0.0, 1.0, 0.0, 1.0);
    p = defineParam(ps, kOfxParamTypeDouble, "outGamma", "Output Levels: Gamma",
        "Above 1 thickens soft edges, below 1 thins them.", "grpPost");
    rangeD(p, 1.0, 0.05, 5.0, 0.05, 5.0);
    p = defineParam(ps, kOfxParamTypeDouble, "guidedRadius", "Guided Filter Radius",
        "Snap the matte edge to edges in the picture (pixels). 0 = off; 2-8 cleans noisy or blocky edges.", "grpPost");
    rangeD(p, 0.0, 0.0, 100.0, 0.0, 24.0);
    p = defineParam(ps, kOfxParamTypeDouble, "guidedEps", "Guided Filter Eps",
        "Guided filter smoothness: lower keeps more fine detail, higher smooths more.", "grpPost");
    rangeD(p, 0.001, 0.000001, 1.0, 0.0, 0.1);
    p = defineParam(ps, kOfxParamTypeDouble, "feather", "Feather", "Blur the matte edge (pixels).", "grpPost");
    rangeD(p, 0.0, 0.0, 500.0, 0.0, 100.0);
    p = defineParam(ps, kOfxParamTypeDouble, "maskOffsetX", "Mask Offset X",
        "Move the matte right (positive) or left (negative), in pixels.", "grpPost");
    rangeD(p, 0.0, -10000.0, 10000.0, -100.0, 100.0);
    p = defineParam(ps, kOfxParamTypeDouble, "maskOffsetY", "Mask Offset Y",
        "Move the matte up (positive) or down (negative), in pixels.", "grpPost");
    rangeD(p, 0.0, -10000.0, 10000.0, -100.0, 100.0);
    p = defineParam(ps, kOfxParamTypeBoolean, "invert", "Invert", "Invert the matte.", "grpPost");
    defBool(p, false);

    // Edge Stabilization
    defineGroup(ps, "grpStab", "Edge Stabilization", false);
    p = defineParam(ps, kOfxParamTypeBoolean, "stabilizeEdges", "Stabilize Edges Over Time",
        "Tracking modes: blend each frame's matte with the previous frame's, moved along with the picture "
        "(optical flow), so edges do not flicker. Areas where the motion cannot be followed are left as they are.",
        "grpStab");
    defBool(p, true);
    p = defineParam(ps, kOfxParamTypeDouble, "stabStrength", "Stabilization Strength",
        "How much of the previous frame's matte is kept on still areas.", "grpStab");
    rangeD(p, 60.0, 0.0, 100.0, 0.0, 100.0);
    gProp->propSetInt(p, kOfxParamPropAnimates, 0, 1);
    p = defineParam(ps, kOfxParamTypeDouble, "stabMotion", "Motion Sensitivity",
        "Higher: smaller picture changes count as motion and are not smoothed (less ghosting, less smoothing).",
        "grpStab");
    rangeD(p, 40.0, 0.0, 100.0, 0.0, 100.0);
    gProp->propSetInt(p, kOfxParamPropAnimates, 0, 1);

    // Memory and Undo
    defineGroup(ps, "grpMemory", "Memory and Undo", false);
    p = defineParam(ps, kOfxParamTypeInteger, "maskRamGb", "Tracked Mask RAM (GB)",
        "Most system memory (RAM) the AI server may use for stored tracked masks. Above it, older scenes and the "
        "frames farthest from the current one are dropped; they are tracked again when needed.", "grpMemory");
    {
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof ms;
        int total = GlobalMemoryStatusEx(&ms) ? static_cast<int>(ms.ullTotalPhys >> 30) : 16;
        total = std::max(2, total);
        rangeI(p, std::max(1, total / 5), 1, 4096, 1, std::max(8, total / 4));  // default 20% of RAM
    }
    p = defineParam(ps, kOfxParamTypeInteger, "undoSteps", "Undo Steps",
        "How many object edits (add, move, resize, correct, hide, delete) Undo remembers.", "grpMemory");
    rangeI(p, 40, 5, 100, 5, 100);
    defineParam(ps, kOfxParamTypePushButton, "undoEdit", "Undo Object Edit",
        "Undo the last object edit. In the viewer: Ctrl+Z.", "grpMemory");
    defineParam(ps, kOfxParamTypePushButton, "redoEdit", "Redo Object Edit",
        "Redo the last undone object edit. In the viewer: Ctrl+Shift+Z or Ctrl+Y.", "grpMemory");

    // Help and Diagnostics
    defineGroup(ps, "grpHelp", "Help and Diagnostics", false);
    p = defineParam(ps, kOfxParamTypeString, "pluginVersion", "Version", "The AI MATTE version.", "grpHelp");
    gProp->propSetString(p, kOfxParamPropStringMode, 0, kOfxParamStringIsSingleLine);
    gProp->propSetString(p, kOfxParamPropDefault, 0, PLUGIN_VERSION_LABEL);
    gProp->propSetInt(p, kOfxParamPropAnimates, 0, 0);
    gProp->propSetInt(p, kOfxParamPropPersistant, 0, 0);
    gProp->propSetInt(p, kOfxParamPropEvaluateOnChange, 0, 0);
    defineParam(ps, kOfxParamTypePushButton, "openDocs", "Open Documentation",
        "Open the AI MATTE manual.", "grpHelp");
    defineParam(ps, kOfxParamTypePushButton, "openLogs", "Open Logs Folder",
        "Open the folder with plugin.log and server.log (%USERPROFILE%\\FreeAiMatte\\logs).", "grpHelp");
    p = defineParam(ps, kOfxParamTypeBoolean, "detailedLogging", "Detailed Logging",
        "Write every frame's request and timing to the logs (plugin.log and server.log). Errors are always logged.",
        "grpHelp");
    defBool(p, false);
    p = defineParam(ps, kOfxParamTypeInteger, "port", "Server Port", "TCP port of the local AI server (127.0.0.1).", "grpHelp");
    rangeI(p, DEFAULT_PORT, 1024, 65535, 1024, 65535);
    defineParam(ps, kOfxParamTypePushButton, "testConnection", "Test Connection",
        "Check that the AI server is running and which models it uses.", "grpHelp");

    // License
    defineGroup(ps, "grpLicense", "License", false);
    p = defineParam(ps, kOfxParamTypeString, "licenseText", "License", nullptr, "grpLicense");
    guideText(p, "AI MATTE " PLUGIN_VERSION_LABEL " is free. Created by PRUDHVI.\n\nAI models it uses, each under its own license:\n  SAM 3.1 tracker (Meta) - SAM License\n  SAM 2.1 (Meta) - Apache 2.0\n  SAM 3 (Meta) - SAM License (only if installed)\n  Grounding DINO - Apache 2.0\n  ViTMatte edge refiner - code MIT; its weights were trained on Distinctions-646\n      and Composition-1k, which are for non-commercial research only.\n  MatAnyone 2 refiner (optional) - S-Lab License 1.0: non-commercial use only.\n  OpenFX headers - BSD 3-Clause\nBecause of the ViTMatte and MatAnyone 2 licenses, use AI MATTE for non-commercial work\nunless the edge refiner is retrained. Full notices: Open License Folder.");
    defineParam(ps, kOfxParamTypePushButton, "openLicenses", "Open License Folder",
        "Open the folder with the third-party license notices.", "grpLicense");

    // CorridorKey (its own tab in Nuke): CorridorKey 2.0 green / blue screen keyer with its own controls,
    // laid out like the CorridorKey node for Nuke.
    {
        auto noNewLine = [](OfxPropertySetHandle q) { gProp->propSetInt(q, "OfxParamPropLayoutHint", 0, 2); };
        auto noEval = [](OfxPropertySetHandle q) {
            gProp->propSetInt(q, kOfxParamPropAnimates, 0, 0);
            gProp->propSetInt(q, kOfxParamPropEvaluateOnChange, 0, 0);
        };
        auto heading = [&](const char* name, const char* text) {  // a line of text (section title)
            OfxPropertySetHandle q = defineParam(ps, kOfxParamTypeString, name, "", nullptr, "grpCK");
            gProp->propSetString(q, kOfxParamPropStringMode, 0, kOfxParamStringIsLabel);
            gProp->propSetString(q, kOfxParamPropDefault, 0, text);
            gProp->propSetInt(q, kOfxParamPropPersistant, 0, 0);
            noEval(q);
        };
        p = defineParam(ps, kOfxParamTypeGroup, "grpCK", "CorridorKey", nullptr);
        gProp->propSetInt(p, kOfxParamPropGroupOpen, 0, 1);
        gProp->propSetInt(p, "FnOfxParamPropGroupIsTab", 0, 1);
        heading("ckAbout", "<b>CorridorKey 2.0</b> &nbsp; AI green/blue screen keyer");
        p = defineParam(ps, kOfxParamTypeBoolean, "useCorridorKey", "Use CorridorKey",
            "On: this node outputs the CorridorKey key (green / blue screens). Off: it outputs AI MATTE "
            "(Use AI MATTE on the AI MATTE tab).", "grpCK");
        gProp->propSetInt(p, kOfxParamPropDefault, 0, 0);
        gProp->propSetInt(p, kOfxParamPropAnimates, 0, 0);
        p = defineParam(ps, kOfxParamTypeString, "ckCacheDir", "cache folder",
            "Where the plate frames and the key are stored - one folder per node. Required - Run will not start "
            "until a folder is set.", "grpCK");
        gProp->propSetString(p, kOfxParamPropStringMode, 0, kOfxParamStringIsDirectoryPath);
        noEval(p);
        noNewLine(p);
        defineParam(ps, kOfxParamTypePushButton, "ckOpenCache", "open", "Open the cache folder.", "grpCK");
        p = defineParam(ps, kOfxParamTypePushButton, "ckRun", "  Run CorridorKey  ",
            "Caches the plate (and hint) in the cache folder, then keys the whole frame range in the background. "
            "Keep the Viewer on this node while the plate is cached.", "grpCK");
        noNewLine(p);
        p = defineParam(ps, kOfxParamTypePushButton, "ckCancel", "Cancel", "Stop the running CorridorKey job.", "grpCK");
        noNewLine(p);
        defineParam(ps, kOfxParamTypePushButton, "ckReload", "Reload result",
            "Read the key in the cache folder again (also a key made earlier, e.g. by the CorridorKey node).", "grpCK");
        p = defineParam(ps, kOfxParamTypeString, "ckStatus", "status", "What CorridorKey is doing.", "grpCK");
        gProp->propSetString(p, kOfxParamPropStringMode, 0, kOfxParamStringIsSingleLine);
        gProp->propSetString(p, kOfxParamPropDefault, 0, "not keyed yet - set a cache folder, then press Run CorridorKey");
        noEval(p);

        heading("ckDivRange", "<b>frame range</b>");
        p = defineParam(ps, kOfxParamTypeInteger, "ckFirst", "first", "First frame to key.", "grpCK");
        rangeI(p, 1, -1000000, 1000000, 0, 1000);
        gProp->propSetInt(p, kOfxParamPropEvaluateOnChange, 0, 0);
        noNewLine(p);
        p = defineParam(ps, kOfxParamTypeInteger, "ckLast", "last", "Last frame to key.", "grpCK");
        rangeI(p, 100, -1000000, 1000000, 0, 1000);
        gProp->propSetInt(p, kOfxParamPropEvaluateOnChange, 0, 0);
        noNewLine(p);
        defineParam(ps, kOfxParamTypePushButton, "ckFromInput", "from input",
            "Use the plate's frame range (set by itself when a plate is first connected).", "grpCK");

        heading("ckDivHint", "<b>hint</b> (optional CK Hint input)");
        p = defineParam(ps, kOfxParamTypeChoice, "ckHintMode", "hint",
            "A matte on the CK Hint input that tells the model what to keep: white = subject, black = remove. "
            "first frame only: one matte on the first frame, the model follows the subject. every frame: an "
            "animated roto / garbage matte.", "grpCK");
        choices(p, {"none (model picks subject)", "first frame only", "every frame"}, 0);
        gProp->propSetInt(p, kOfxParamPropEvaluateOnChange, 0, 0);
        noNewLine(p);
        p = defineParam(ps, kOfxParamTypeChoice, "ckHintChannel", "channel", "Which channel of the CK Hint input holds the matte.", "grpCK");
        choices(p, {"alpha", "red"}, 0);
        gProp->propSetInt(p, kOfxParamPropEvaluateOnChange, 0, 0);
        p = defineParam(ps, kOfxParamTypeDouble, "ckHintQuality", "hint quality",
            "How much the model trusts the hint. 0.95 clean roto/matte, 0.75 rough automatic matte, 0.5 or less "
            "loose garbage matte.", "grpCK");
        rangeD(p, 0.95, 0.0, 1.0, 0.0, 1.0);
        gProp->propSetInt(p, kOfxParamPropEvaluateOnChange, 0, 0);

        heading("ckDivOut", "<b>output</b>");
        p = defineParam(ps, kOfxParamTypeDouble, "ckDespill", "despill",
            "Despill strength baked in when the key runs (0 = raw model foreground). Re-run after changing.", "grpCK");
        rangeD(p, 0.5, 0.0, 1.0, 0.0, 1.0);
        gProp->propSetInt(p, kOfxParamPropEvaluateOnChange, 0, 0);
        p = defineParam(ps, kOfxParamTypeChoice, "ckOutput", "output",
            "premultiplied FG, straight FG, matte only, or plate + alpha (your original plate with the new alpha - "
            "best for highlights / HDR). Changes at once, no re-run.", "grpCK");
        choices(p, {"premultiplied FG", "straight FG", "matte only", "plate + alpha"}, 0);
        p = defineParam(ps, kOfxParamTypeInteger, "ckKeyStart", "key starts at",
            "The frame where the first keyed frame is shown. Set to the start of the keyed range after every run; "
            "change it to slide the key earlier/later. 'reset' puts it back.", "grpCK");
        rangeI(p, 1, -1000000, 1000000, 0, 1000);
        noNewLine(p);
        defineParam(ps, kOfxParamTypePushButton, "ckKeyStartReset", "reset", "key starts at = the keyed range's first frame.", "grpCK");
        p = defineParam(ps, kOfxParamTypeDouble, "ckClipBlack", "clip black",
            "Live: alpha below this becomes 0 (cleans background noise). No re-run needed.", "grpCK");
        rangeD(p, 0.0, 0.0, 0.5, 0.0, 0.5);
        p = defineParam(ps, kOfxParamTypeDouble, "ckClipWhite", "clip white",
            "Live: alpha above this becomes 1 (fills core holes). No re-run needed.", "grpCK");
        rangeD(p, 1.0, 0.5, 1.0, 0.5, 1.0);

        heading("ckDivAdv", "<b>advanced</b>");
        p = defineParam(ps, kOfxParamTypeChoice, "ckMemory", "GPU memory",
            "auto picks the temporal window from free VRAM. Use low VRAM if you get CUDA out of memory.", "grpCK");
        choices(p, {"auto", "low VRAM"}, 0);
        gProp->propSetInt(p, kOfxParamPropEvaluateOnChange, 0, 0);
        noNewLine(p);
        p = defineParam(ps, kOfxParamTypeInteger, "ckWindow", "window",
            "Temporal window in frames (0 = automatic). Smaller uses less VRAM.", "grpCK");
        rangeI(p, 0, 0, 10000, 0, 64);
        gProp->propSetInt(p, kOfxParamPropEvaluateOnChange, 0, 0);

        // Hidden: the CorridorKey install (found by itself), the keyed range on disk, and a counter that makes
        // the host render again.
        p = defineParam(ps, kOfxParamTypeString, "ckBackend", "CorridorKey folder", nullptr, "grpCK");
        gProp->propSetString(p, kOfxParamPropStringMode, 0, kOfxParamStringIsDirectoryPath);
        gProp->propSetInt(p, kOfxParamPropSecret, 0, 1);
        noEval(p);
        for (const char* hidden : {"ckCount", "ckKeyedFirst", "ckRefresh", "ckRangeSet"}) {
            p = defineParam(ps, kOfxParamTypeInteger, hidden, hidden, "Internal (CorridorKey tab).", "grpCK");
            rangeI(p, 0, -1000000, 1 << 30, 0, 100);
            gProp->propSetInt(p, kOfxParamPropSecret, 0, 1);
            if (!std::strcmp(hidden, "ckKeyedFirst") || !std::strcmp(hidden, "ckRangeSet"))
                gProp->propSetInt(p, kOfxParamPropEvaluateOnChange, 0, 0);
        }

        // How to use (its own tab, like the CorridorKey node)
        p = defineParam(ps, kOfxParamTypeGroup, "grpCKHelp", "How to use", nullptr);
        gProp->propSetInt(p, kOfxParamPropGroupOpen, 0, 1);
        gProp->propSetInt(p, "FnOfxParamPropGroupIsTab", 0, 1);
        p = defineParam(ps, kOfxParamTypeString, "ckGuide", "CorridorKey 2.0", nullptr, "grpCKHelp");
        guideText(p, "AI green / blue screen keyer by Corridor Digital, run from its own install.\n"
            "Use CorridorKey (top of the CorridorKey tab) - on: this node outputs the CorridorKey key.\n"
            "    Use AI MATTE (top of the AI MATTE tab) - on: it outputs AI MATTE. One is always on.\n"
            "1. Plate - the green / blue screen plate goes into the Source input.\n"
            "2. cache folder - where the plate frames and the key are saved (one folder per node).\n"
            "3. frame range - first / last (set from the plate when it is connected; from input sets\n"
            "    it again). The whole range is keyed together (that keeps it stable).\n"
            "4. Press Run CorridorKey with the Viewer on this node: the plate is cached first\n"
            "    (status counts the frames), then the key runs in the background. When it is done the\n"
            "    key shows by itself. Reload result reads the cache folder again.\n"
            "5. hint (optional) - connect a rough Roto to the CK Hint input: white = keep, black = remove.\n"
            "    first frame only: one matte, the model follows the subject; every frame: animated roto.\n"
            "    hint quality: 0.95 clean roto, 0.75 rough matte, 0.5 loose garbage matte.\n"
            "6. output - premultiplied FG, straight FG, matte only, or plate + alpha; clip black /\n"
            "    clip white tighten the matte; these change at once. despill is baked in: run again.\n"
            "    key starts at - the frame the key begins (set by itself); reset puts it back.\n"
            "7. advanced - GPU memory: low VRAM if you get CUDA out of memory. window: frames keyed\n"
            "    together (0 = auto).\n"
            "The keyed EXRs are in <cache folder>\\out\\plate_cutout_exr (read them with a Read node).\n"
            "CorridorKey 2.0 is by Corridor Digital, under its own license (Corridor Key Licence).");
    }

    // User Guide (its own tab in Nuke, a closed group elsewhere)
    p = defineParam(ps, kOfxParamTypeGroup, "grpGuide", "User Guide", nullptr);
    gProp->propSetInt(p, kOfxParamPropGroupOpen, 0, 1);
    gProp->propSetInt(p, "FnOfxParamPropGroupIsTab", 0, 1);  // Nuke: show the group as its own tab
    p = defineParam(ps, kOfxParamTypeString, "guide01", "1. Getting started", nullptr, "grpGuide");
    guideText(p, "1. Connect your clip to the Source input of AI MATTE.\n2. Open Object Tools, tick Add Bbox Object, then drag a box around the object in the viewer.\n3. The matte appears after a few seconds. The 1st object is red, the 2nd blue, the 3rd green.\n4. Press Play. The object is tracked from this frame (the Init Frame) forwards and backwards.\n5. Set Display Mode to Alpha (or another mode) for the output you need.\nThe AI runs in a local server on this computer that starts by itself the first time.\nNothing is uploaded.");
    p = defineParam(ps, kOfxParamTypeString, "guide02", "2. Adding objects", nullptr, "grpGuide");
    guideText(p, "Add Bbox Object - drag a box around an object. One box = one object.\nAdd Point Object - click on an object. Point Detail Level sets how much it takes\n    (Whole Object, Part, Sub-part).\nAdd FG/BG Refine Point - select an object, then click where its matte is missing (FG).\n    Shift+click where the matte leaked (BG). Click a refine point again to flip it.\nAdd Object by Text - type what to find (person, dog, red car) and press Submit Prompt.\n    Score threshold sets how sure the AI must be.\nObjects are added on the Init Frame (Locked mode: use Go to Init Frame first).");
    p = defineParam(ps, kOfxParamTypeString, "guide03", "3. Moving and resizing boxes (transform)", nullptr, "grpGuide");
    guideText(p, "Every box has a transform: a round handle on each corner and a + in the centre.\n  - Drag a corner handle to resize the box.\n  - Drag the + to move the box. With Select / Edit you can also drag anywhere inside it.\n  - The handles work with every tool.\nOn the Init Frame this changes the object itself.\nOn any other tracked frame it sets a CORRECTION KEY on that frame: the AI uses your box\nthere and keeps tracking from it. The label shows KEY on such frames.\nTo remove a key: select the object on that frame and press Delete in the viewer.\nThe dashed outline with AI CROP is the part of the frame the tracker looks at\n(see Tracking Options).");
    p = defineParam(ps, kOfxParamTypeString, "guide04", "4. Object list in the viewer", nullptr, "grpGuide");
    guideText(p, "Shown to the right of the image (or pinned to the viewer's top-left corner with\nUI Appearance > Pin Object Panel On Screen):\n  OBJECTS n - number of objects.\n  INIT FRAME n LOCKED / DYNAMIC / MANUAL - frame the objects were drawn on, and the mode.\n  TRACKED a-b - frames tracked so far.\n  Eye - show / hide the object (no re-tracking).\n  Colour square - the object's matte colour.  Name - click to select.  X - delete.\n  LOST - the object is not in the picture on this frame.");
    p = defineParam(ps, kOfxParamTypeString, "guide05", "5. Tracking Mode", nullptr, "grpGuide");
    guideText(p, "Locked Init Frame (default) - new objects only on the Init Frame; boxes can be\n    corrected on any tracked frame.\nDynamic Init Frame - adding an object on another frame makes that frame the new Init Frame.\nNo Init Frame - no tracking: every frame is matted on its own with the same boxes.\nManual - tracks one frame at a time (step or play from a tracked frame). A far jump\n    shows an empty matte and a warning.\nGo to Init Frame jumps there. Reset Track (Scene Cleanup) starts tracking over.");
    p = defineParam(ps, kOfxParamTypeString, "guide06", "6. Display Mode and colours", nullptr, "grpGuide");
    guideText(p, "Matte Overlay - the picture tinted with each object's colour: 1 red, 2 blue, 3 green,\n    then yellow, magenta, cyan, orange, purple. The 4th value of Mask Overlay Color\n    (UI Appearance) sets the strength.\nAlpha - white matte on black.\nPremultiplied RGBA - picture x matte.\nRGB + Alpha - the picture with the matte in alpha.\nColour Mattes (RGB) - each object's matte in its colour. Up to three objects sit in\n    R, B and G, so a Shuffle pulls out one object.");
    p = defineParam(ps, kOfxParamTypeString, "guide07", "7. Refiners", nullptr, "grpGuide");
    guideText(p, "Mask Output - HQ Refiner (soft edges: hair, motion blur) or Coarse Mask (hard, fast).\nRefine At - Full Resolution: the refiner reads the source pixels (best hair and detail).\n    Working Size: faster, softer detail on 4K footage.\nShow Trimap - white = sure object, grey = edge band the refiner solves, black = background.\nRefiner Model - ViTMatte Hair (default) keeps hair strands; Classic gives simpler edges.\n    MatAnyone 2 (optional, people): video matting that follows the shot from the Init Frame,\n    for steadier hair and motion blur. Non-commercial license.\nTrimap Erode / Dilate - how far the edge band reaches inside / outside the object.\n    The refiner only finds hair inside the band: raise Dilate for big hair and motion blur.\nTrimap Pre-Blur - smooths a jagged mask before the trimap is built.\nDetail Mask input - connect a Roto around an area (hair, a hand...): only the details inside\n    it are matted and output, black outside. With no object picked it works on that area alone.");
    p = defineParam(ps, kOfxParamTypeString, "guide08", "8. Tracking Options", nullptr, "grpGuide");
    guideText(p, "Tracking uses SAM 3.1: it finds objects again after they were fully hidden (RTX 30 series\n    or newer, 8 GB+; on older or 6 GB GPUs the server uses SAM 2.1 by itself).\nCrop Mode - Union: tight crops around the selected objects only; objects close together\n    share a crop (recommended). The dashed AI CROP outline shows what the AI reads.\n    Per Object: one crop each (objects far apart). Off: the whole frame.\nCrop Padding % - room around the objects. Raise it for fast motion.\nCrop Stabilize % - steadier crop.  Crop Aspect Limit - how long and thin the crop may be.\nEdge Padding - extra pixels around the crop.\nEnrich First Frame - start tracking from the refined matte (keeps thin parts).\nAuto Fit BBox to Mask - on tracked frames the box hugs the matte; off: it keeps the\n    size you drew. On the Init Frame the box always stays as you drew it.\nRe-assign Object on Drag - moving a box on the Init Frame clears its refine points.");
    p = defineParam(ps, kOfxParamTypeString, "guide09", "9. Edge Stabilization", nullptr, "grpGuide");
    guideText(p, "Stabilize Edges Over Time (on by default) - follows the motion of the picture and\n    blends each frame's edges with the previous frame's, so edges do not flicker.\nStabilization Strength - how much of the previous frame is kept.\nMotion Sensitivity - raise it if moving edges smear or lag; lower it if edges still flicker.");
    p = defineParam(ps, kOfxParamTypeString, "guide10", "10. Bake Tracking Cache", nullptr, "grpGuide");
    guideText(p, "Tick Freeze and Bake, then play the shot once. Every frame is saved in the Cache Folder\nand later read from disk: no AI, survives restarts, no longer changes.\nLimit Bake to Frame Range with Bake From / Bake To.\nCache Format - PNG 8-bit, PNG 16-bit or EXR (16-bit half, or 32-bit float).\nName Prefix - #### becomes the frame number.  Open Cache Folder - shows the files.\nTo bake again: untick Freeze, or delete the files.");
    p = defineParam(ps, kOfxParamTypeString, "guide11", "11. Memory and Undo", nullptr, "grpGuide");
    guideText(p, "Tracked Mask RAM (GB) - most system memory the stored tracked masks may use. Above it,\n    older scenes and far frames are dropped (tracked again when needed).\nUndo Steps - how many object edits can be undone.\nUndo / Redo Object Edit buttons, or Ctrl+Z / Ctrl+Shift+Z in the viewer, step through\nobject edits: add, move, resize, correct, hide, delete.");
    p = defineParam(ps, kOfxParamTypeString, "guide12", "12. Pre and Post Processing", nullptr, "grpGuide");
    guideText(p, "Pre Processing (before the edges are refined):\n  Input Levels Black / White / Gamma - the picture the AI looks at (output not changed).\n  Binarize Threshold - how sure the rough mask must be (0-255).\n  Remove Sprinkles - removes loose specks smaller than this area.\n  Fill Holes - fills holes smaller than this area.\n  Binary Edge Smooth - smooths a jagged outline.  Mask Shrink/Grow - pulls it in or out.\n  Working Size - the size the AI finds and tracks at; lower it if the GPU is short of memory.\nPost Processing (the final matte):\n  Mask Composite Mode - Add / Subtract / Intersect with the Source's own alpha, or Replace.\n  Output Levels Black / White / Gamma - harden or soften the matte.\n  Guided Filter Radius / Eps - snaps the edge to the picture; good for noisy edges.\n  Feather - blurs the edge.  Mask Offset X / Y - moves the matte.  Invert - flips it.");
    p = defineParam(ps, kOfxParamTypeString, "guide15", "13. UI Appearance", nullptr, "grpGuide");
    guideText(p, "Pin Object Panel On Screen - the object list stays in the viewer's top-left corner.\nShow Canvas Overlay - off hides boxes, outlines and the list (nothing can be clicked).\nShow Labels - object names.  Show Object List - the list.\nMask Overlay Color - tint of mask-input mattes; its 4th value is the overlay strength.\nOverlay UI Color - colour of the crop outlines and the list frame.\nCanvas Overlay Scale - size of handles, labels and the list.");
    p = defineParam(ps, kOfxParamTypeString, "guide16", "14. Help, Diagnostics and License", nullptr, "grpGuide");
    guideText(p, "Version - the AI MATTE version.\nOpen Documentation - the full manual.\nOpen Logs Folder - plugin.log and server.log, for when something goes wrong.\nDetailed Logging - also writes every frame's request and timing to the logs.\nServer Port / Test Connection - check the local AI server.\nLicense - the AI models used and their licenses; Open License Folder for the full text.");
    p = defineParam(ps, kOfxParamTypeString, "guide13", "15. If something goes wrong", nullptr, "grpGuide");
    guideText(p, "GPU memory full - lower Working Size or Trimap Dilate, use fewer objects, or close\n    other GPU apps.\nEdges flicker - keep Stabilize Edges Over Time on and raise Stabilization Strength.\nEdges too hard or hair missing - Refine At: Full Resolution, raise Trimap Dilate.\nNo matte - press Test Connection (Help and Diagnostics); the AI may still be loading.\nMatte wrong after the clip changed upstream - press Reset Track.\nOld colours in Nuke after an update - Cache > Clear All.");
    p = defineParam(ps, kOfxParamTypeString, "guide14", "Credits", nullptr, "grpGuide");
    guideText(p, "AI MATTE " PLUGIN_VERSION_LABEL "\nCreated by PRUDHVI");
}

static OfxParamHandle ph(OfxParamSetHandle ps, const char* name) {
    OfxParamHandle h = nullptr;
    if (gParam->paramGetHandle(ps, name, &h, nullptr) != kOfxStatOK) return nullptr;
    return h;
}

template <typename... T>
static void getParam(OfxParamSetHandle ps, const char* name, OfxTime t, T*... out) {
    if (OfxParamHandle h = ph(ps, name)) gParam->paramGetValueAtTime(h, t, out...);
}

static int getInt(OfxParamSetHandle ps, const char* name, int def = 0) {
    int v = def;
    if (OfxParamHandle h = ph(ps, name)) gParam->paramGetValue(h, &v);
    return v;
}

static Scene readScene(OfxParamSetHandle ps) {
    char* s = nullptr;
    if (OfxParamHandle h = ph(ps, "scene")) gParam->paramGetValue(h, &s);
    return parseScene(s);
}

static void writeScene(OfxParamSetHandle ps, const Scene& s, const char* undoName) {
    OfxParamHandle h = ph(ps, "scene");
    if (!h) return;
    std::string str = sceneToString(s);
    gParam->paramEditBegin(ps, undoName);
    gParam->paramSetValue(h, str.c_str());
    gParam->paramEditEnd(ps);
}

static void setInitFrame(OfxParamSetHandle ps, int frame) {
    if (OfxParamHandle h = ph(ps, "initFrame")) gParam->paramSetValue(h, frame);
}

// Memory and Undo: the plugin keeps its own list of object edits (the host's undo may not reach them).
static void pushUndo(InstanceData* in, OfxParamSetHandle ps) {
    if (!in) return;
    char* cur = nullptr;
    if (OfxParamHandle h = ph(ps, "scene")) gParam->paramGetValue(h, &cur);
    in->undo.push_back(cur ? cur : "");
    in->redo.clear();
    const size_t steps = static_cast<size_t>(std::max(1, getInt(ps, "undoSteps", 40)));
    while (in->undo.size() > steps) in->undo.erase(in->undo.begin());
}

static void editScene(InstanceData* in, OfxParamSetHandle ps, const Scene& s, const char* undoName) {
    pushUndo(in, ps);
    writeScene(ps, s, undoName);
}

static bool undoRedo(InstanceData* in, OfxParamSetHandle ps, bool redo) {
    if (!in) return false;
    std::vector<std::string>& from = redo ? in->redo : in->undo;
    std::vector<std::string>& to = redo ? in->undo : in->redo;
    if (from.empty()) return false;
    OfxParamHandle h = ph(ps, "scene");
    if (!h) return false;
    char* cur = nullptr;
    gParam->paramGetValue(h, &cur);
    to.push_back(cur ? cur : "");
    const std::string v = from.back();
    from.pop_back();
    gParam->paramEditBegin(ps, redo ? "Redo Object Edit" : "Undo Object Edit");
    gParam->paramSetValue(h, v.c_str());
    const Scene s = parseScene(v.c_str());
    if (!s.objs.empty()) setInitFrame(ps, s.init);
    gParam->paramEditEnd(ps);
    if (!parseScene(v.c_str()).find(in->sel)) in->sel = -1;
    return true;
}

static void setEnabled(OfxParamSetHandle ps, const char* name, bool on) {
    OfxParamHandle h = ph(ps, name);
    OfxPropertySetHandle pp = nullptr;
    if (h && gParam->paramGetPropertySet(h, &pp) == kOfxStatOK && pp) gProp->propSetInt(pp, kOfxParamPropEnabled, 0, on ? 1 : 0);
}

static std::string getStr(OfxParamSetHandle ps, const char* name) {
    char* v = nullptr;
    if (OfxParamHandle h = ph(ps, name)) gParam->paramGetValue(h, &v);
    return v ? std::string(v) : std::string();
}

static void updateUiState(OfxParamSetHandle ps) {
    setEnabled(ps, "bakeFloat", getInt(ps, "bakeFormat", 0) == kBakeExr);
    setEnabled(ps, "bakeFrom", getInt(ps, "bakeLimit", 0) != 0);
    setEnabled(ps, "bakeTo", getInt(ps, "bakeLimit", 0) != 0);
}

static int currentTool(OfxParamSetHandle ps) {
    if (getInt(ps, "toolBox")) return kToolBox;
    if (getInt(ps, "toolPoint")) return kToolPoint;
    if (getInt(ps, "toolRefine")) return kToolRefine;
    return kToolSelect;
}

// ---------------------------------------------------------------- effect plumbing

static InstanceData* getInstance(OfxImageEffectHandle effect) {
    OfxPropertySetHandle props;
    gEffect->getPropertySet(effect, &props);
    void* p = nullptr;
    gProp->propGetPointer(props, kOfxPropInstanceData, 0, &p);
    return static_cast<InstanceData*>(p);
}

static bool clipConnected(OfxImageEffectHandle effect, const char* name) {
    OfxImageClipHandle clip; OfxPropertySetHandle props;
    if (gEffect->clipGetHandle(effect, name, &clip, &props) != kOfxStatOK) return false;
    int c = 0;
    gProp->propGetInt(props, kOfxImageClipPropConnected, 0, &c);
    return c != 0;
}

struct ImageRef {
    OfxPropertySetHandle handle = nullptr;
    void* data = nullptr;
    int rowBytes = 0, comps = 4;
    int bounds[4] = {0, 0, 0, 0};
    ~ImageRef() { if (handle) gEffect->clipReleaseImage(handle); }
    float* row(int y) const {
        return reinterpret_cast<float*>(static_cast<char*>(data) + static_cast<ptrdiff_t>(y - bounds[1]) * rowBytes);
    }
};

static OfxStatus fetchImage(OfxImageEffectHandle effect, const char* clipName, OfxTime t, ImageRef& img,
                            bool anyComponents = false) {
    OfxImageClipHandle clip;
    if (gEffect->clipGetHandle(effect, clipName, &clip, nullptr) != kOfxStatOK) return kOfxStatFailed;
    if (gEffect->clipGetImage(clip, t, nullptr, &img.handle) != kOfxStatOK) { img.handle = nullptr; return kOfxStatFailed; }
    char* depth = nullptr; char* comps = nullptr;
    gProp->propGetString(img.handle, kOfxImageEffectPropPixelDepth, 0, &depth);
    gProp->propGetString(img.handle, kOfxImageEffectPropComponents, 0, &comps);
    if (!depth || !comps || std::strcmp(depth, kOfxBitDepthFloat) != 0) return kOfxStatErrImageFormat;
    if (!std::strcmp(comps, kOfxImageComponentRGBA)) img.comps = 4;
    else if (anyComponents && !std::strcmp(comps, kOfxImageComponentAlpha)) img.comps = 1;
    else if (anyComponents && !std::strcmp(comps, kOfxImageComponentRGB)) img.comps = 3;
    else return kOfxStatErrImageFormat;
    gProp->propGetPointer(img.handle, kOfxImagePropData, 0, &img.data);
    gProp->propGetInt(img.handle, kOfxImagePropRowBytes, 0, &img.rowBytes);
    gProp->propGetIntN(img.handle, kOfxImagePropBounds, 4, img.bounds);
    return img.data ? kOfxStatOK : kOfxStatFailed;
}

// ---------------------------------------------------------------- actions

static OfxStatus onLoad() {
    if (!gHost) return kOfxStatErrMissingHostFeature;
    gProp     = (OfxPropertySuiteV1*)gHost->fetchSuite(gHost->host, kOfxPropertySuite, 1);
    gEffect   = (OfxImageEffectSuiteV1*)gHost->fetchSuite(gHost->host, kOfxImageEffectSuite, 1);
    gParam    = (OfxParameterSuiteV1*)gHost->fetchSuite(gHost->host, kOfxParameterSuite, 1);
    gMsg2     = (OfxMessageSuiteV2*)gHost->fetchSuite(gHost->host, kOfxMessageSuite, 2);
    gMsg1     = (OfxMessageSuiteV1*)gHost->fetchSuite(gHost->host, kOfxMessageSuite, 1);
    gInteract = (OfxInteractSuiteV1*)gHost->fetchSuite(gHost->host, kOfxInteractSuite, 1);
    gDraw     = (OfxDrawSuiteV1*)gHost->fetchSuite(gHost->host, kOfxDrawSuite, 1);
    gTime     = (OfxTimeLineSuiteV1*)gHost->fetchSuite(gHost->host, kOfxTimeLineSuite, 1);
    if (!gProp || !gEffect || !gParam) return kOfxStatErrMissingHostFeature;

    char* hostName = nullptr;
    if (gProp->propGetString(gHost->host, kOfxPropName, 0, &hostName) == kOfxStatOK && hostName) {
        std::string h(hostName);
        std::transform(h.begin(), h.end(), h.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        gHostIsLinear = h.find("resolve") == std::string::npos;
    }
    WSADATA wsa;
    WSAStartup(MAKEWORD(2, 2), &wsa);
    return kOfxStatOK;
}

static OfxStatus onUnload() {
    WSACleanup();
    return kOfxStatOK;
}

static OfxStatus overlayMain(const char* action, const void* handle, OfxPropertySetHandle inArgs,
                             OfxPropertySetHandle outArgs);

static OfxStatus describe(OfxImageEffectHandle effect) {
    OfxPropertySetHandle props;
    gEffect->getPropertySet(effect, &props);
    gProp->propSetString(props, kOfxPropLabel, 0, PLUGIN_LABEL);
    gProp->propSetString(props, kOfxPropVersionLabel, 0, PLUGIN_VERSION_LABEL);
    gProp->propSetString(props, kOfxImageEffectPluginPropGrouping, 0, PLUGIN_GROUPING);
    gProp->propSetString(props, kOfxPropPluginDescription, 0,
        "AI matte: draw boxes, click points or type what to find. SAM + ViTMatte on a local GPU server.");
    gProp->propSetString(props, kOfxImageEffectPropSupportedContexts, 0, kOfxImageEffectContextFilter);
    gProp->propSetString(props, kOfxImageEffectPropSupportedContexts, 1, kOfxImageEffectContextGeneral);
    gProp->propSetString(props, kOfxImageEffectPropSupportedPixelDepths, 0, kOfxBitDepthFloat);
    gProp->propSetInt(props, kOfxImageEffectPluginPropSingleInstance, 0, 0);
    gProp->propSetString(props, kOfxImageEffectPluginRenderThreadSafety, 0, kOfxImageEffectRenderInstanceSafe);
    gProp->propSetInt(props, kOfxImageEffectPluginPropHostFrameThreading, 0, 0);
    gProp->propSetInt(props, kOfxImageEffectPropSupportsMultiResolution, 0, 0);
    gProp->propSetInt(props, kOfxImageEffectPropSupportsTiles, 0, 0);
    gProp->propSetInt(props, kOfxImageEffectPropTemporalClipAccess, 0, 1);  // tracking reads earlier frames
    gProp->propSetInt(props, kOfxImageEffectPropSupportsMultipleClipDepths, 0, 0);
    // Viewer overlay: V1 = OpenGL, V2 = host Draw Suite (used by hosts without OpenGL overlays).
    gProp->propSetPointer(props, kOfxImageEffectPluginPropOverlayInteractV1, 0, (void*)&overlayMain);
    gProp->propSetPointer(props, kOfxImageEffectPluginPropOverlayInteractV2, 0, (void*)&overlayMain);
    return kOfxStatOK;
}

static void defineMaskClip(OfxImageEffectHandle effect, const char* name, const char* label, const char* hint) {
    OfxPropertySetHandle clip;
    gEffect->clipDefine(effect, name, &clip);
    gProp->propSetString(clip, kOfxPropLabel, 0, label);
    gProp->propSetString(clip, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);
    gProp->propSetString(clip, kOfxImageEffectPropSupportedComponents, 1, kOfxImageComponentAlpha);
    gProp->propSetInt(clip, kOfxImageClipPropOptional, 0, 1);
    gProp->propSetInt(clip, kOfxImageEffectPropTemporalClipAccess, 0, 1);
    gProp->propSetInt(clip, kOfxImageEffectPropSupportsTiles, 0, 0);
    (void)hint;
}

static OfxStatus describeInContext(OfxImageEffectHandle effect) {
    OfxPropertySetHandle clip;
    gEffect->clipDefine(effect, kOfxImageEffectSimpleSourceClipName, &clip);
    gProp->propSetString(clip, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);
    gProp->propSetInt(clip, kOfxImageEffectPropSupportsTiles, 0, 0);
    gProp->propSetInt(clip, kOfxImageEffectPropTemporalClipAccess, 0, 1);

    defineMaskClip(effect, CLIP_MASK_PROMPT, "Mask Prompt",
                   "A rough mask (alpha): its shape tells the AI which object to matte.");
    defineMaskClip(effect, CLIP_DIRECT, "Refiner Direct",
                   "A mask (alpha) sent straight to the edge refiner, skipping object detection.");
    defineMaskClip(effect, CLIP_DETAIL, "Detail Mask",
                   "A Roto around an area (alpha): only the details inside it are matted and output.");
    defineMaskClip(effect, CLIP_CK_HINT, "CK Hint",
                   "CorridorKey tab: a rough matte that tells CorridorKey what to keep.");

    gEffect->clipDefine(effect, kOfxImageEffectOutputClipName, &clip);
    gProp->propSetString(clip, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);
    gProp->propSetInt(clip, kOfxImageEffectPropSupportsTiles, 0, 0);

    OfxParamSetHandle ps;
    gEffect->getParamSet(effect, &ps);
    defineParams(ps);

    // Changing the display mode changes the premultiplication state -> host re-asks clip preferences.
    OfxPropertySetHandle props;
    gEffect->getPropertySet(effect, &props);
    gProp->propSetString(props, kOfxImageEffectPropClipPreferencesSlaveParam, 0, "displayMode");
    gProp->propSetString(props, kOfxImageEffectPropClipPreferencesSlaveParam, 1, "engine");
    gProp->propSetString(props, kOfxImageEffectPropClipPreferencesSlaveParam, 2, "ckOutput");
    return kOfxStatOK;
}

static void ckShutdown(OfxImageEffectHandle effect, InstanceData* inst);

static OfxStatus createInstance(OfxImageEffectHandle effect) {
    OfxPropertySetHandle props;
    gEffect->getPropertySet(effect, &props);
    gProp->propSetPointer(props, kOfxPropInstanceData, 0, new InstanceData());
    OfxParamSetHandle ps;
    gEffect->getParamSet(effect, &ps);
    updateUiState(ps);
    return kOfxStatOK;
}

static OfxStatus destroyInstance(OfxImageEffectHandle effect) {
    if (InstanceData* inst = getInstance(effect)) ckShutdown(effect, inst);
    delete getInstance(effect);
    return kOfxStatOK;
}

static OfxStatus getClipPreferences(OfxImageEffectHandle effect, OfxPropertySetHandle outArgs) {
    OfxParamSetHandle ps;
    gEffect->getParamSet(effect, &ps);
    int mode = getInt(ps, "displayMode", kDispOverlay);
    bool straight = mode == kDispStraight || mode == kDispOverlay;
    if (getInt(ps, "engine") == 1) straight = getInt(ps, "ckOutput") != 0;  // CorridorKey: only premultiplied FG is premultiplied
    gProp->propSetString(outArgs, kOfxImageEffectPropPreMultiplication, 0,
                         straight ? kOfxImageUnPreMultiplied : kOfxImagePreMultiplied);
    return kOfxStatOK;
}

static std::string pingServer(int port) {
    std::vector<uint8_t> rgb(3, 0), none;
    std::vector<float> alpha;
    std::string msg;
    std::string err = runServer(nullptr, port, "{\"mode\":\"ping\"}", 1, 1, rgb, none, alpha, nullptr, &msg);
    return err.empty() ? "AI server on port " + std::to_string(port) + ": " + msg : err;
}

#include "corridorkey_tab.inc"

static OfxStatus instanceChanged(OfxImageEffectHandle effect, OfxPropertySetHandle inArgs) {
    char* type = nullptr; char* name = nullptr; char* reason = nullptr;
    gProp->propGetString(inArgs, kOfxPropType, 0, &type);
    gProp->propGetString(inArgs, kOfxPropName, 0, &name);
    gProp->propGetString(inArgs, kOfxPropChangeReason, 0, &reason);
    // CorridorKey tab: the first plate connected to Source sets First / Last (once per node).
    if (type && name && !std::strcmp(type, kOfxTypeClip) && !std::strcmp(name, kOfxImageEffectSimpleSourceClipName)) {
        OfxParamSetHandle cps;
        gEffect->getParamSet(effect, &cps);
        OfxImageClipHandle clip; OfxPropertySetHandle cp;
        double fr[2] = {0, -1};
        if (!getInt(cps, "ckRangeSet") && clipConnected(effect, kOfxImageEffectSimpleSourceClipName) &&
            gEffect->clipGetHandle(effect, kOfxImageEffectSimpleSourceClipName, &clip, &cp) == kOfxStatOK &&
            gProp->propGetDoubleN(cp, kOfxImageEffectPropFrameRange, 2, fr) == kOfxStatOK && fr[1] >= fr[0]) {
            ckSetParamInt(cps, "ckFirst", static_cast<int>(std::lround(fr[0])));
            ckSetParamInt(cps, "ckLast", static_cast<int>(std::lround(fr[1])));
            ckSetParamInt(cps, "ckRangeSet", 1);
        }
        return kOfxStatReplyDefault;
    }
    if (!type || !name || std::strcmp(type, kOfxTypeParameter) != 0) return kOfxStatReplyDefault;
    const bool user = reason && !std::strcmp(reason, kOfxChangeUserEdited);
    if (user) clearError(effect);  // a changed setting gets a fresh render, without an old message
    double t = 0;
    gProp->propGetDouble(inArgs, kOfxPropTime, 0, &t);
    OfxParamSetHandle ps;
    gEffect->getParamSet(effect, &ps);
    InstanceData* inst = getInstance(effect);
    const std::string n(name);

    // CorridorKey tab
    if (n == "useAiMatte" || n == "useCorridorKey") {  // one of the two is always on
        if (!user) return kOfxStatOK;
        const bool on = getInt(ps, n.c_str()) != 0;
        const int engine = (n == "useCorridorKey") == on ? 1 : 0;
        ckSetParamInt(ps, n == "useAiMatte" ? "useCorridorKey" : "useAiMatte", on ? 0 : 1);
        ckSetParamInt(ps, "engine", engine);
        return kOfxStatOK;
    }
    if (n.rfind("ck", 0) == 0 && inst) {
        if (n == "ckRun") { ckRun(effect, inst, ps); return kOfxStatOK; }
        if (n == "ckCancel") { ckCancel(effect, inst); return kOfxStatOK; }
        if (n == "ckReload") { ckReload(effect, inst, ps); return kOfxStatOK; }
        if (n == "ckOpenCache") {
            const std::string folder = ckNorm(getStr(ps, "ckCacheDir"));
            if (folder.empty()) { showMessage(effect, kCkCacheRequired); return kOfxStatOK; }
            if (!ensureFolder(folder)) { showMessage(effect, "Can't create the cache folder:\n" + folder); return kOfxStatOK; }
            ShellExecuteW(nullptr, L"open", widen(folder).c_str(), nullptr, nullptr, SW_SHOWNORMAL);
            return kOfxStatOK;
        }
        if (n == "ckFromInput") {
            OfxImageClipHandle clip; OfxPropertySetHandle cp;
            double fr[2] = {0, -1};
            if (gEffect->clipGetHandle(effect, kOfxImageEffectSimpleSourceClipName, &clip, &cp) == kOfxStatOK)
                gProp->propGetDoubleN(cp, kOfxImageEffectPropFrameRange, 2, fr);
            if (!clipConnected(effect, kOfxImageEffectSimpleSourceClipName) || fr[1] < fr[0]) {
                showMessage(effect, "Connect a plate to the Source input first.");
                return kOfxStatOK;
            }
            ckSetParamInt(ps, "ckFirst", static_cast<int>(std::lround(fr[0])));
            ckSetParamInt(ps, "ckLast", static_cast<int>(std::lround(fr[1])));
            return kOfxStatOK;
        }
        if (n == "ckKeyStartReset") { ckSetParamInt(ps, "ckKeyStart", getInt(ps, "ckKeyedFirst", 1)); return kOfxStatOK; }
        return kOfxStatOK;
    }

    // The four tools behave like radio buttons.
    for (const char* tool : kToolParams) {
        if (n != tool || !user) continue;
        if (getInt(ps, tool)) {
            for (const char* other : kToolParams)
                if (std::strcmp(other, tool) != 0)
                    if (OfxParamHandle h = ph(ps, other)) gParam->paramSetValue(h, 0);
        } else if (currentTool(ps) == kToolSelect && !getInt(ps, "toolSelect")) {
            if (OfxParamHandle h = ph(ps, "toolSelect")) gParam->paramSetValue(h, 1);
        }
        return kOfxStatOK;
    }

    if (n == "submitPrompt") {
        char* txt = nullptr;
        if (OfxParamHandle h = ph(ps, "textPrompt")) gParam->paramGetValue(h, &txt);
        std::string prompt = txt ? txt : "";
        prompt.erase(0, prompt.find_first_not_of(" \t"));
        prompt.erase(prompt.find_last_not_of(" \t") + 1);
        if (prompt.empty()) { showMessage(effect, "Type what to find in 'Add Object by Text' first."); return kOfxStatOK; }
        Scene s = readScene(ps);
        if (s.objs.empty()) setInitFrame(ps, static_cast<int>(std::lround(t)));
        Obj o; o.id = s.next++; o.type = kObjText; o.text = prompt;
        s.objs.push_back(o);
        if (inst) inst->sel = o.id;
        editScene(inst, ps, s, "Add Text Object");
        return kOfxStatOK;
    }
    if (n == "resetTrack") {
        if (OfxParamHandle h = ph(ps, "trackEpoch")) gParam->paramSetValue(h, getInt(ps, "trackEpoch") + 1);
        if (inst) { std::lock_guard<std::mutex> g(inst->trackLock); inst->tracked.clear(); inst->haveRange = false; }
        return kOfxStatOK;
    }
    if (n == "resetScene") {
        editScene(inst, ps, Scene(), "Reset Scene");
        if (inst) inst->sel = -1;
        return kOfxStatOK;
    }
    if (n == "deleteSelected") {
        Scene s = readScene(ps);
        if (inst && s.find(inst->sel)) {
            s.remove(inst->sel);
            inst->sel = -1;
            editScene(inst, ps, s, "Delete Object");
        }
        return kOfxStatOK;
    }
    if (n == "undoEdit" || n == "redoEdit") {
        if (!undoRedo(inst, ps, n == "redoEdit"))
            showMessage(effect, n == "redoEdit" ? "Nothing to redo." : "Nothing to undo.");
        return kOfxStatOK;
    }
    if (n == "bakeFormat" || n == "bakeLimit") {
        updateUiState(ps);
        return kOfxStatOK;
    }
    if (n == "openCacheFolder") {
        const std::string folder = cacheFolder(getStr(ps, "bakeFolder"));
        if (!ensureFolder(folder)) { showMessage(effect, "Could not create the cache folder: " + folder); return kOfxStatOK; }
        ShellExecuteW(nullptr, L"open", widen(folder).c_str(), nullptr, nullptr, SW_SHOWNORMAL);
        return kOfxStatOK;
    }
    if (n == "openDocs" || n == "openLicenses") {
        const std::wstring res = bundleResources();
        const std::wstring target = res + (n == "openDocs" ? L"\\Documentation\\README.md" : L"\\Licenses");
        if (res.empty() || GetFileAttributesW(target.c_str()) == INVALID_FILE_ATTRIBUTES) {
            showMessage(effect, "Not found in the plugin bundle. Reinstall AI MATTE.");
            return kOfxStatOK;
        }
        INT_PTR r = reinterpret_cast<INT_PTR>(ShellExecuteW(nullptr, L"open", target.c_str(), nullptr, nullptr, SW_SHOWNORMAL));
        if (r <= 32 && n == "openDocs")  // no program for .md files: plain text in Notepad
            ShellExecuteW(nullptr, L"open", L"notepad.exe", (L"\"" + target + L"\"").c_str(), nullptr, SW_SHOWNORMAL);
        return kOfxStatOK;
    }
    if (n == "openLogs") {
        const std::wstring dir = logFolder();
        if (dir.empty()) { showMessage(effect, "Could not create the logs folder."); return kOfxStatOK; }
        ShellExecuteW(nullptr, L"open", dir.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
        return kOfxStatOK;
    }
    if (n == "pluginVersion") {  // read-only: put the real version back if it was typed over
        if (getStr(ps, "pluginVersion") != PLUGIN_VERSION_LABEL)
            if (OfxParamHandle h = ph(ps, "pluginVersion")) gParam->paramSetValue(h, PLUGIN_VERSION_LABEL);
        return kOfxStatOK;
    }
    if (n == "testConnection") {
        showMessage(effect, pingServer(getInt(ps, "port", DEFAULT_PORT)));
        return kOfxStatOK;
    }
    if (n == "gotoInit") {
        const int init = getInt(ps, "initFrame", 1);
        if (gTime && gTime->gotoTime) gTime->gotoTime(effect, init);
        else showMessage(effect, "Init frame: " + std::to_string(init));
        return kOfxStatOK;
    }
    return kOfxStatReplyDefault;
}

// Tracking reads every source frame between the Init Frame and the rendered one, so declare that
// range; without it a host may hand back the current frame for any time asked for.
static OfxStatus getFramesNeeded(OfxImageEffectHandle effect, OfxPropertySetHandle inArgs, OfxPropertySetHandle outArgs) {
    OfxTime t = 0;
    gProp->propGetDouble(inArgs, kOfxPropTime, 0, &t);
    OfxParamSetHandle ps;
    gEffect->getParamSet(effect, &ps);
    // CorridorKey Run: the next render caches the plate (and hint) frames of the whole range.
    bool ck = false;
    double ckRange[2] = {t, t};
    if (InstanceData* inst = getInstance(effect)) {
        std::lock_guard<std::mutex> g(inst->ck.m);
        if (inst->ck.state == kCkArmed) { ck = true; ckRange[0] = inst->ck.next; ckRange[1] = inst->ck.last; }
    }
    const bool track = getInt(ps, "engine") == 0 && getInt(ps, "trackingMode", kTrackLocked) != kTrackNone;
    if (!track && !ck) return kOfxStatReplyDefault;
    const double init = track ? getInt(ps, "initFrame", 1) : t;
    const double range[2] = {std::min(init, t), std::max(init, t)};
    const double here[2] = {t, t};
    const double srcRange[2] = {ck ? std::min(range[0], ckRange[0]) : range[0], ck ? std::max(range[1], ckRange[1]) : range[1]};
    gProp->propSetDoubleN(outArgs, "OfxImageClipPropFrameRange_" kOfxImageEffectSimpleSourceClipName, 2, srcRange);
    gProp->propSetDoubleN(outArgs, "OfxImageClipPropFrameRange_" CLIP_MASK_PROMPT, 2, range);
    gProp->propSetDoubleN(outArgs, "OfxImageClipPropFrameRange_" CLIP_DIRECT, 2, here);
    gProp->propSetDoubleN(outArgs, "OfxImageClipPropFrameRange_" CLIP_DETAIL, 2, here);
    gProp->propSetDoubleN(outArgs, "OfxImageClipPropFrameRange_" CLIP_CK_HINT, 2, ck ? ckRange : here);
    return kOfxStatOK;
}

static OfxStatus render(OfxImageEffectHandle effect, OfxPropertySetHandle inArgs) {
    OfxTime t = 0;
    int rw[4];
    double rs[2] = {1.0, 1.0};
    gProp->propGetDouble(inArgs, kOfxPropTime, 0, &t);
    gProp->propGetIntN(inArgs, kOfxImageEffectPropRenderWindow, 4, rw);
    gProp->propGetDoubleN(inArgs, kOfxImageEffectPropRenderScale, 2, rs);

    ImageRef src, dst;
    OfxStatus st = fetchImage(effect, kOfxImageEffectSimpleSourceClipName, t, src);
    if (st != kOfxStatOK) return st;
    st = fetchImage(effect, kOfxImageEffectOutputClipName, t, dst);
    if (st != kOfxStatOK) return st;

    double par = 1.0;
    {
        OfxImageClipHandle clip; OfxPropertySetHandle cprops;
        if (gEffect->clipGetHandle(effect, kOfxImageEffectSimpleSourceClipName, &clip, &cprops) == kOfxStatOK)
            gProp->propGetDouble(cprops, kOfxImagePropPixelAspectRatio, 0, &par);
        if (par <= 0) par = 1.0;
    }

    // Parameters
    OfxParamSetHandle ps;
    gEffect->getParamSet(effect, &ps);
    char* sceneStr = nullptr;
    int lutMode = kLutAuto, display = kDispOverlay, detail = 0, maskOutput = 0, showTri = 0, preblur = 0;
    int erode = 15, dilate = 40, refinerModel = 0, workSize = 1920, invert = 0, port = DEFAULT_PORT;
    double scoreThr = 0.4, iouThr = 0.5, triOpacity = 0.6, grow = 0, feather = 0, ovOpacity = 0.5;
    double ovR = 1, ovG = 0, ovB = 0;
    double inBlack = 0, inWhite = 1, inGamma = 1, binThr = 100, sprinkles = 100, holes = 0, edgeSmooth = 0;
    double outBlack = 0, outWhite = 1, outGamma = 1, guidedR = 0, guidedEps = 0.001, offX = 0, offY = 0;
    int refineAt = 0, compMode = 0, detailed = 0;
    getParam(ps, "scene", t, &sceneStr);
    getParam(ps, "applyLut", t, &lutMode);
    getParam(ps, "displayMode", t, &display);
    getParam(ps, "detailLevel", t, &detail);
    getParam(ps, "scoreThreshold", t, &scoreThr);
    getParam(ps, "iouThreshold", t, &iouThr);
    getParam(ps, "maskOutput", t, &maskOutput);
    getParam(ps, "showTrimap", t, &showTri);
    getParam(ps, "trimapPreBlur", t, &preblur);
    getParam(ps, "trimapErode", t, &erode);
    getParam(ps, "trimapDilate", t, &dilate);
    getParam(ps, "refinerModel", t, &refinerModel);
    getParam(ps, "trimapOpacity", t, &triOpacity);
    getParam(ps, "workingSize", t, &workSize);
    getParam(ps, "maskGrow", t, &grow);
    getParam(ps, "feather", t, &feather);
    getParam(ps, "invert", t, &invert);
    getParam(ps, "maskOverlayColor", t, &ovR, &ovG, &ovB, &ovOpacity);
    getParam(ps, "inBlack", t, &inBlack);
    getParam(ps, "inWhite", t, &inWhite);
    getParam(ps, "inGamma", t, &inGamma);
    getParam(ps, "binThreshold", t, &binThr);
    getParam(ps, "removeSprinkles", t, &sprinkles);
    getParam(ps, "fillHoles", t, &holes);
    getParam(ps, "edgeSmooth", t, &edgeSmooth);
    getParam(ps, "refineAt", t, &refineAt);
    getParam(ps, "compositeMode", t, &compMode);
    getParam(ps, "outBlack", t, &outBlack);
    getParam(ps, "outWhite", t, &outWhite);
    getParam(ps, "outGamma", t, &outGamma);
    getParam(ps, "guidedRadius", t, &guidedR);
    getParam(ps, "guidedEps", t, &guidedEps);
    getParam(ps, "maskOffsetX", t, &offX);
    getParam(ps, "maskOffsetY", t, &offY);
    getParam(ps, "detailedLogging", t, &detailed);
    getParam(ps, "port", t, &port);
    int trackingMode = kTrackLocked, initFrame = 1, epoch = 0;
    getParam(ps, "trackingMode", t, &trackingMode);
    getParam(ps, "initFrame", t, &initFrame);
    getParam(ps, "trackEpoch", t, &epoch);
    int cropMode = 0, edgePad = 20, enrich = 1, stabilize = 0;
    double cropPad = 50, cropStab = 0, cropAspect = 1.5, stabStrength = 60, stabMotion = 40;
    getParam(ps, "cropMode", t, &cropMode);
    getParam(ps, "cropPadding", t, &cropPad);
    getParam(ps, "cropStabilize", t, &cropStab);
    getParam(ps, "cropAspect", t, &cropAspect);
    getParam(ps, "edgePadding", t, &edgePad);
    getParam(ps, "enrichFirst", t, &enrich);
    getParam(ps, "stabilizeEdges", t, &stabilize);
    getParam(ps, "stabStrength", t, &stabStrength);
    getParam(ps, "stabMotion", t, &stabMotion);
    int bakeOn = 0, bakeLimit = 0, bakeFrom = 1, bakeTo = 1, bakeFormat = kBakePng8, bakeFloat = 0;
    getParam(ps, "bakeEnable", t, &bakeOn);
    getParam(ps, "bakeLimit", t, &bakeLimit);
    getParam(ps, "bakeFrom", t, &bakeFrom);
    getParam(ps, "bakeTo", t, &bakeTo);
    getParam(ps, "bakeFormat", t, &bakeFormat);
    getParam(ps, "bakeFloat", t, &bakeFloat);
    int maskRam = 0;
    getParam(ps, "maskRamGb", t, &maskRam);
    const std::string bakePrefix = getStr(ps, "bakePrefix"), bakeFolder = getStr(ps, "bakeFolder");
    const bool linearIn = lutMode == kLutOn || (lutMode == kLutAuto && gHostIsLinear);
    const Scene scene = parseScene(sceneStr);

    const int x1 = src.bounds[0], y1 = src.bounds[1], x2 = src.bounds[2], y2 = src.bounds[3];
    const int W = x2 - x1, H = y2 - y1;
    if (W <= 0 || H <= 0) return kOfxStatOK;

    // CorridorKey tab: after Run, this render caches the plate; Use CorridorKey on shows its key.
    if (InstanceData* ckInst = getInstance(effect)) {
        const std::string ckMsg = ckCacheStep(effect, ckInst, rs);
        if (getInt(ps, "engine") == 1) return ckWriteOutput(effect, ckInst, ps, t, rw, src, dst, linearIn, ckMsg);
    }

    // Canonical point -> pixel coords in the sent image (origin top-left).
    auto toImage = [&](double cx, double cy, double& ix, double& iy) {
        ix = cx * rs[0] / par - x1;
        iy = y2 - cy * rs[1];
    };

    // Objects -> JSON. "promptObjs" leaves out visibility: hiding an object must not restart tracking.
    // Correction keys travel apart ("corrections"): the server re-tracks only from the changed frame.
    std::string objs, promptObjs, corrections;
    std::vector<int> sentToScene;  // object label - 1 -> position in the scene's object list
    bool anyObject = false;
    for (const Obj& o : scene.objs) {
        if (o.type == kObjText && o.text.empty()) continue;
        std::string j = fmt("{\"id\":%d,\"type\":\"", o.id);
        j += o.type == kObjBox ? "box" : (o.type == kObjPoint ? "point" : "text");
        j += "\"";
        if (o.type == kObjText) {
            j += ",\"text\":\"" + jsonEscape(o.text) + "\"";
        } else {
            if (o.type == kObjBox) {
                double ax, ay, bx, by;
                toImage(o.x0, o.y0, ax, ay);
                toImage(o.x1, o.y1, bx, by);
                j += fmt(",\"box\":[%.2f,%.2f,%.2f,%.2f]", std::min(ax, bx), std::min(ay, by), std::max(ax, bx), std::max(ay, by));
            }
            j += ",\"points\":[";
            for (size_t i = 0; i < o.pts.size(); ++i) {
                double px, py;
                toImage(o.pts[i].x, o.pts[i].y, px, py);
                j += fmt("%s[%.2f,%.2f,%d]", i ? "," : "", px, py, o.pts[i].fg ? 1 : 0);
            }
            j += "]";
        }
        if (o.type != kObjText)
            for (const auto& k : o.keys) {
                double ax, ay, bx, by;
                toImage(k.second[0], k.second[1], ax, ay);
                toImage(k.second[2], k.second[3], bx, by);
                corrections += fmt("%s{\"id\":%d,\"frame\":%d,\"box\":[%.2f,%.2f,%.2f,%.2f]}",
                                   corrections.empty() ? "" : ",", o.id, k.first,
                                   std::min(ax, bx), std::min(ay, by), std::max(ax, bx), std::max(ay, by));
            }
        promptObjs += (promptObjs.empty() ? "" : ",") + j + "}";
        sentToScene.push_back(static_cast<int>(&o - scene.objs.data()));
        objs += (objs.empty() ? "" : ",") + j + (o.vis ? ",\"visible\":true}" : ",\"visible\":false}");
        if (o.vis) anyObject = true;
    }

    // Source image -> display-referred RGB8, top->bottom, through Input Levels (only what the AI sees).
    const uint8_t* lut = linearToSrgbLut();
    uint8_t levels[256];
    const bool useLevels = inBlack != 0.0 || inWhite != 1.0 || inGamma != 1.0;
    for (int i = 0; i < 256; ++i) {
        double v = (i / 255.0 - inBlack) / std::max(1e-6, inWhite - inBlack);
        v = v < 0 ? 0 : (v > 1 ? 1 : v);
        if (inGamma > 0 && inGamma != 1.0) v = std::pow(v, 1.0 / inGamma);
        levels[i] = static_cast<uint8_t>(v * 255.0 + 0.5);
    }
    auto toRgb = [&](const ImageRef& im, std::vector<uint8_t>& out) {
        const int iw = im.bounds[2] - im.bounds[0], ih = im.bounds[3] - im.bounds[1];
        out.assign(static_cast<size_t>(iw) * ih * 3, 0);
        for (int r = 0; r < ih; ++r) {
            const float* s = im.row(im.bounds[3] - 1 - r);
            uint8_t* d = &out[static_cast<size_t>(r) * iw * 3];
            for (int x = 0; x < iw; ++x) {
                for (int c = 0; c < 3; ++c) {
                    float v = s[x * 4 + c];
                    v = v < 0.f ? 0.f : (v > 1.f ? 1.f : v);
                    const uint8_t b8 = linearIn ? lut[static_cast<int>(v * 4095.f + 0.5f)]
                                                : static_cast<uint8_t>(v * 255.f + 0.5f);
                    d[x * 3 + c] = useLevels ? levels[b8] : b8;
                }
            }
        }
    };

    // Optional mask inputs at time ft -> uint8 planes on the pixel grid of `im`. Returns the JSON names.
    auto planesAt = [&](OfxTime ft, const ImageRef& im, std::vector<uint8_t>& out, bool withDirect) {
        std::string names;
        out.clear();
        const int bx1 = im.bounds[0], bx2 = im.bounds[2], by2 = im.bounds[3];
        const int iw = bx2 - bx1, ih = im.bounds[3] - im.bounds[1];
        auto add = [&](const char* clipName, const char* planeName) {
            if (!clipConnected(effect, clipName)) return;
            ImageRef m;
            if (fetchImage(effect, clipName, ft, m, true) != kOfxStatOK) return;
            const int ch = m.comps == 4 ? 3 : 0;
            size_t base = out.size();
            out.resize(base + static_cast<size_t>(iw) * ih, 0);
            for (int r = 0; r < ih; ++r) {
                int y = by2 - 1 - r;
                if (y < m.bounds[1] || y >= m.bounds[3]) continue;
                const float* row = m.row(y);
                uint8_t* d = &out[base + static_cast<size_t>(r) * iw];
                for (int x = std::max(bx1, m.bounds[0]); x < std::min(bx2, m.bounds[2]); ++x) {
                    float v = row[static_cast<ptrdiff_t>(x - m.bounds[0]) * m.comps + ch];
                    v = v < 0.f ? 0.f : (v > 1.f ? 1.f : v);
                    d[x - bx1] = static_cast<uint8_t>(v * 255.f + 0.5f);
                }
            }
            names += std::string(names.empty() ? "" : ",") + "\"" + planeName + "\"";
        };
        add(CLIP_MASK_PROMPT, "prompt");
        if (withDirect) add(CLIP_DIRECT, "direct");
        add(CLIP_DETAIL, "detail");
        return names;
    };

    std::vector<uint8_t> extra;
    const std::string planes = planesAt(t, src, extra, true);
    if (!planes.empty()) anyObject = true;

    InstanceData* inst = getInstance(effect);
    if (!inst) return kOfxStatFailed;
    std::lock_guard<std::mutex> lk(inst->lock);
    const std::vector<float>* alpha = nullptr;
    const std::vector<uint8_t>* tri = nullptr;
    const std::vector<uint8_t>* labels = nullptr;
    std::vector<float> frozen;
    const int ft = static_cast<int>(std::lround(t));
    const bool doTrack = trackingMode != kTrackNone &&
                         (!promptObjs.empty() || clipConnected(effect, CLIP_MASK_PROMPT) ||
                          clipConnected(effect, CLIP_DIRECT) || !clipConnected(effect, CLIP_DETAIL));
    const bool wantLabels = display == kDispOverlay || display == kDispColour;

    // Bake Tracking Cache: a frame already on disk is used as it is (frozen); new frames are written.
    const bool bakeHere = bakeOn && (!bakeLimit || (ft >= std::min(bakeFrom, bakeTo) && ft <= std::max(bakeFrom, bakeTo)));
    const std::string bakeFileU8 = bakeHere ? bakePath(bakeFolder, bakePrefix, ft, bakeFormat) : std::string();
    const std::wstring bakeFile = widen(bakeFileU8);
    if (bakeHere && fileExists(bakeFile)) {
        std::vector<float> raw;
        int bw = 0, bh = 0;
        if (readMask(bakeFile, raw, bw, bh)) {
            resizeMask(raw, bw, bh, frozen, W, H);
            alpha = &frozen;
            clearError(effect);
        }
    }

    if (!alpha && anyObject) {
        const int workScaled = std::max(64, static_cast<int>(std::lround(workSize * rs[0])));
        static const char* kCropNames[] = {"union", "object", "off"};
        const char* cropName = kCropNames[std::min(2, std::max(0, cropMode))];
        const std::string common = fmt(
            ",\"detail\":%d,\"score_threshold\":%.4f,\"iou_threshold\":%.4f,\"refine\":%s,"
            "\"erode\":%.3f,\"dilate\":%.3f,\"preblur\":%s,\"mask_grow\":%.3f,\"feather\":%.3f,"
            "\"working_size\":%d,\"want_trimap\":%s,\"want_labels\":%s,"
            "\"crop_mode\":\"%s\",\"crop_pad\":%.3f,\"crop_stab\":%.3f,\"crop_aspect\":%.3f,\"edge_pad\":%.3f,"
            "\"enrich\":%s,\"stabilize\":%s,\"stab_strength\":%.3f,\"stab_motion\":%.3f,\"tracker\":\"%s\",",
            detail, scoreThr, iouThr, maskOutput == 0 ? "true" : "false",
            erode * rs[0], dilate * rs[0], preblur ? "true" : "false", grow * rs[0], feather * rs[0],
            workScaled, showTri ? "true" : "false", wantLabels ? "true" : "false",
            cropName, cropPad, cropStab, cropAspect, edgePad * rs[0],
            enrich ? "true" : "false", (stabilize && doTrack) ? "true" : "false", stabStrength, stabMotion,
            "sam31") +
            fmt("\"bin_threshold\":%.3f,\"remove_sprinkles\":%.3f,\"fill_holes\":%.3f,\"edge_smooth\":%.3f,"
                "\"refine_size\":%d,\"guided_radius\":%.3f,\"guided_eps\":%.6f,\"debug\":%s,\"refiner\":\"%s\"}",
                binThr, sprinkles * rs[0] * rs[1], holes * rs[0] * rs[1], edgeSmooth * rs[0],
                refineAt == 0 ? static_cast<int>(std::lround(4096 * rs[0])) : 0, guidedR * rs[0], guidedEps,
                detailed ? "true" : "false",
                refinerModel == 2 ? "matanyone2" : refinerModel == 1 ? "comp" : "hair");

        // A tracking session is everything that shapes the masks, except visibility and edge settings.
        uint64_t sess = fnv1a(promptObjs.data(), promptObjs.size());
        const std::string sessParams = fmt("%d|%d|%d|%.4f|%.4f|%d|%d|%d|%d|%s|%s|%.3f|%.3f|%.3f|%.3f|%d|%d",
                                           initFrame, epoch, detail, scoreThr, iouThr, workScaled, W, H,
                                           clipConnected(effect, CLIP_MASK_PROMPT) ? 1 : 0, PLUGIN_IDENTIFIER,
                                           cropName, cropPad, cropStab, cropAspect, edgePad * rs[0], enrich,
                                           doTrack ? 1 : 0) +
                                       fmt("|%.4f|%.4f|%.4f", inBlack, inWhite, inGamma);  // the AI sees new pixels
        sess = fnv1a(sessParams.data(), sessParams.size(), sess);
        char sessHex[32];
        std::snprintf(sessHex, sizeof sessHex, "%016llx", static_cast<unsigned long long>(sess));

        auto makeJson = [&](int frame, bool step, const std::string& planeNames) {
            if (!doTrack)
                return "{\"mode\":\"objects\",\"objects\":[" + objs + "],\"planes\":[" + planeNames + "]" + common;
            return fmt("{\"mode\":\"track\",\"session\":\"%s\",\"init\":%d,\"frame\":%d,\"step\":%s,"
                       "\"mask_ram_gb\":%d,", sessHex, initFrame, frame, step ? "true" : "false", maskRam) +
                   "\"corrections\":[" + corrections + "],\"objects\":[" + objs + "],\"planes\":[" + planeNames + "]" +
                   common;
        };
        const std::string json = makeJson(ft, false, planes);

        std::vector<uint8_t> rgb;
        toRgb(src, rgb);

        uint64_t key = fnv1a(json.data(), json.size());
        key = fnv1a(&W, sizeof W, key);
        key = fnv1a(&H, sizeof H, key);
        key = fnv1a(rgb.data(), rgb.size(), key);
        if (!extra.empty()) key = fnv1a(extra.data(), extra.size(), key);

        const bool cached = inst->cacheKey == key && inst->cacheW == W && inst->cacheH == H &&
                            inst->cacheAlpha.size() == static_cast<size_t>(W) * H;
        if (!cached) {
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<float> fresh;
            std::vector<uint8_t> freshTri, freshLab;
            std::string msg;
            int status = -1;
            std::string err = runServer(effect, port, json, W, H, rgb, extra, fresh, showTri ? &freshTri : nullptr,
                                        &msg, &status, wantLabels ? &freshLab : nullptr);

            // Tracking: the server needs the frames between the last tracked one and this one, in order.
            long long budget = 1000000;
            std::string manualSkip;  // Manual mode: this frame is not reachable in one step
            while (err.empty() && status == kStatusNeed && budget > 0) {
                const int d = ft >= initFrame ? 1 : -1;
                int f = parseNeed(msg, initFrame);
                if (f == ft) { err = "AI server: tracking asked for the frame being rendered."; break; }
                if (trackingMode == kTrackManual && std::abs(ft - f) > 1) {
                    std::string range;
                    { std::lock_guard<std::mutex> g(inst->trackLock);
                      if (inst->haveRange) range = fmt(" (tracked: %d-%d)", inst->trackLo, inst->trackHi); }
                    manualSkip = fmt("Manual tracking: frame %d is not tracked yet%s, so its matte is empty. Move one "
                                     "frame at a time from the tracked frames or the Init Frame (%d), or press play "
                                     "from there.", ft, range.c_str(), initFrame);
                    break;
                }
                while (err.empty() && f != ft && budget-- > 0) {
                    if (hostAborted(effect)) return kOfxStatFailed;  // progress so far is kept by the server
                    ImageRef im;
                    if (fetchImage(effect, kOfxImageEffectSimpleSourceClipName, f, im) != kOfxStatOK) {
                        setError(effect, "Tracking: could not read source frame " + std::to_string(f) + ".");
                        return kOfxStatFailed;
                    }
                    std::vector<uint8_t> rgbF, extraF;
                    toRgb(im, rgbF);
                    const std::string namesF = planesAt(f, im, extraF, true);
                    std::vector<float> none;
                    err = runServer(effect, port, makeJson(f, true, namesF), im.bounds[2] - im.bounds[0],
                                    im.bounds[3] - im.bounds[1], rgbF, extraF, none, nullptr, &msg, &status);
                    if (!err.empty()) break;
                    if (status == kStatusNeed) { f = parseNeed(msg, initFrame); continue; }
                    f += d;
                }
                if (!err.empty()) break;
                err = runServer(effect, port, json, W, H, rgb, extra, fresh, showTri ? &freshTri : nullptr, &msg,
                                &status, wantLabels ? &freshLab : nullptr);
            }
            if (err == kAborted) return kOfxStatFailed;  // host cancelled this frame: no error message
            if (err.empty() && status != 0 && manualSkip.empty()) err = "AI server: unexpected tracking reply.";
            if (!err.empty()) { setError(effect, err); return kOfxStatFailed; }
            if (!manualSkip.empty()) {
                // Not an error (an error would stop the host rendering this node): empty matte + warning.
                setWarning(effect, manualSkip);
                inst->cacheKey = 0;
                inst->cacheAlpha.assign(static_cast<size_t>(W) * H, 0.f);
                inst->cacheTri.clear();
                inst->cacheLab.clear();
                goto write_output;
            }
            clearError(effect);
            if (detailed)
                logLine(fmt("frame %d %dx%d %s: %.0f ms", ft, W, H, doTrack ? "track" : "objects",
                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()));
            inst->cacheAlpha.swap(fresh);
            inst->cacheTri.swap(freshTri);
            inst->cacheLab.swap(freshLab);
            inst->cacheKey = key; inst->cacheW = W; inst->cacheH = H;

            // Boxes around each object's matte, for the overlay (tracked boxes, Auto Fit), canonical coords.
            int lo = ft, hi = ft;
            std::vector<TrackedBox> boxes;
            parseMeta(msg, lo, hi, boxes);
            for (TrackedBox& b : boxes) {
                const double ix0 = b.x0, iy0 = b.y0, ix1 = b.x1, iy1 = b.y1;
                b.x0 = (ix0 + x1) * par / rs[0]; b.x1 = (ix1 + x1) * par / rs[0];
                b.y1 = (y2 - iy0) / rs[1];       b.y0 = (y2 - iy1) / rs[1];
            }
            std::vector<std::array<double, 4>> crops;
            parseCrops(msg, crops);
            for (auto& r : crops) {
                const double ix0 = r[0], iy0 = r[1], ix1 = r[2], iy1 = r[3];
                r[0] = (ix0 + x1) * par / rs[0]; r[2] = (ix1 + x1) * par / rs[0];
                r[3] = (y2 - iy0) / rs[1];       r[1] = (y2 - iy1) / rs[1];
            }
            std::lock_guard<std::mutex> g(inst->trackLock);
            if (inst->trackSession != sess) {
                inst->tracked.clear(); inst->crops.clear(); inst->trackSession = sess; inst->haveRange = false;
            }
            inst->tracked[ft] = boxes;
            inst->crops[ft] = crops;
            if (doTrack) { inst->trackLo = lo; inst->trackHi = hi; inst->haveRange = true; }
        }
        alpha = &inst->cacheAlpha;
        if (showTri && inst->cacheTri.size() == static_cast<size_t>(W) * H) tri = &inst->cacheTri;
        if (wantLabels && inst->cacheLab.size() == static_cast<size_t>(W) * H) labels = &inst->cacheLab;

        // Bake: write the matte of this frame (full resolution renders only).
        if (bakeHere && rs[0] == 1.0 && rs[1] == 1.0 && !fileExists(bakeFile)) {
            if (!ensureFolder(cacheFolder(bakeFolder)) ||
                !writeMask(bakeFile, bakeFormat, bakeFloat != 0, inst->cacheAlpha, W, H))
                setError(effect, "Bake Tracking Cache: could not write " + bakeFileU8);
        }
    } else if (!alpha) {
        clearError(effect);
    }
write_output:

    // Object colours: 1st object red, 2nd blue, 3rd green, ... (by position in the object list).
    float colTab[256][3];
    for (int l = 0; l < 256; ++l) {
        const float* c = kObjCol[0];
        if (l == 255) { colTab[l][0] = static_cast<float>(ovR); colTab[l][1] = static_cast<float>(ovG); colTab[l][2] = static_cast<float>(ovB); continue; }
        if (l >= 1 && l <= static_cast<int>(sentToScene.size())) c = kObjCol[sentToScene[l - 1] % kNumObjCol];
        colTab[l][0] = c[0]; colTab[l][1] = c[1]; colTab[l][2] = c[2];
    }

    // Post Processing that needs no AI: output levels, offset, invert, composite with the Source's own alpha.
    const bool outLevels = outBlack != 0.0 || outWhite != 1.0 || outGamma != 1.0;
    const float oB = static_cast<float>(outBlack), oScale = static_cast<float>(1.0 / std::max(1e-6, outWhite - outBlack));
    const float oInvG = static_cast<float>(outGamma > 0 ? 1.0 / outGamma : 1.0);
    const int dxp = static_cast<int>(std::lround(offX * rs[0])), dyp = static_cast<int>(std::lround(offY * rs[1]));
    bool useSrcA = false;  // the Source has a real alpha (not missing / all solid)
    if (compMode != 3)
        for (int y = y1; y < y2 && !useSrcA; ++y) {
            const float* s = src.row(y);
            for (int x = 0; x < W; ++x)
                if (s[x * 4 + 3] < 0.999f) { useSrcA = true; break; }
        }

    // Write output inside the render window.
    const float ovA = static_cast<float>(ovOpacity), trA = static_cast<float>(triOpacity);
    for (int y = rw[1]; y < rw[3]; ++y) {
        if (y < dst.bounds[1] || y >= dst.bounds[3]) continue;
        float* d = dst.row(y);
        const bool srcRow = (y >= y1 && y < y2);
        const float* s = srcRow ? src.row(y) : nullptr;
        const size_t rowOff = srcRow ? static_cast<size_t>(y2 - 1 - y) * W : 0;
        for (int x = rw[0]; x < rw[2]; ++x) {
            if (x < dst.bounds[0] || x >= dst.bounds[2]) continue;
            float* o = d + static_cast<ptrdiff_t>(x - dst.bounds[0]) * 4;
            if (!srcRow || x < x1 || x >= x2) { o[0] = o[1] = o[2] = o[3] = 0.f; continue; }
            const size_t idx = rowOff + (x - x1);
            float a = 0.f;
            int lab = 0;
            {
                const int cx = x - x1 - dxp, ry = (y2 - 1 - y) + dyp;  // Mask Offset: sample the shifted matte
                if (cx >= 0 && cx < W && ry >= 0 && ry < H) {
                    const size_t si = static_cast<size_t>(ry) * W + cx;
                    a = alpha ? (*alpha)[si] : 0.f;
                    lab = labels ? (*labels)[si] : 1;
                }
            }
            if (outLevels) {
                a = (a - oB) * oScale;
                a = a < 0.f ? 0.f : (a > 1.f ? 1.f : a);
                if (oInvG != 1.f) a = std::pow(a, oInvG);
            }
            if (invert) a = 1.f - a;
            const float* p = s + static_cast<ptrdiff_t>(x - x1) * 4;
            if (useSrcA) {
                const float sa = p[3] < 0.f ? 0.f : (p[3] > 1.f ? 1.f : p[3]);
                if (compMode == 0) a = std::max(a, sa);
                else if (compMode == 1) a = sa * (1.f - a);
                else if (compMode == 2) a = a * sa;
            }
            const float* oc = colTab[lab];
            switch (display) {
                case kDispAlpha:    o[0] = o[1] = o[2] = o[3] = a; break;
                case kDispStraight: o[0] = p[0]; o[1] = p[1]; o[2] = p[2]; o[3] = a; break;
                case kDispPremult:  o[0] = p[0] * a; o[1] = p[1] * a; o[2] = p[2] * a; o[3] = a; break;
                case kDispColour:   o[0] = oc[0] * a; o[1] = oc[1] * a; o[2] = oc[2] * a; o[3] = a; break;
                default: {          // Matte Overlay: each object's matte tinted in its own colour
                    const float k = a * ovA;
                    for (int c = 0; c < 3; ++c) o[c] = p[c] * (1.f - k) + oc[c] * k;
                    o[3] = a;
                }
            }
            if (tri) {
                float tv = (*tri)[idx] / 255.f;
                for (int c = 0; c < 3; ++c) o[c] = o[c] * (1.f - trA) + tv * trA;
            }
        }
    }
    return kOfxStatOK;
}

// ================================================================ viewer overlay
//
// Drawn in canonical coordinates. Uses the host Draw Suite when the host passes a draw
// context (overlay V2), else OpenGL immediate mode (overlay V1).

struct Painter {
    OfxDrawContextHandle ctx = nullptr;  // non-null -> Draw Suite
    void colour(float r, float g, float b, float a) {
        if (ctx) { OfxRGBAColourF c{r, g, b, a}; gDraw->setColour(ctx, &c); }
        else glColor4f(r, g, b, a);
    }
    void width(float w) {
        if (ctx) gDraw->setLineWidth(ctx, w); else glLineWidth(w);
    }
    void dashed(bool on) {
        if (ctx) gDraw->setLineStipple(ctx, on ? kOfxDrawLineStipplePatternDash : kOfxDrawLineStipplePatternSolid);
        else if (on) { glEnable(GL_LINE_STIPPLE); glLineStipple(2, 0x0F0F); }
        else glDisable(GL_LINE_STIPPLE);
    }
    void lines(OfxDrawPrimitive prim, const std::vector<OfxPointD>& p) {
        if (ctx) { gDraw->draw(ctx, prim, p.data(), static_cast<int>(p.size())); return; }
        glBegin(prim == kOfxDrawPrimitiveLines ? GL_LINES : (prim == kOfxDrawPrimitiveLineStrip ? GL_LINE_STRIP : GL_LINE_LOOP));
        for (const auto& q : p) glVertex2d(q.x, q.y);
        glEnd();
    }
    void rect(double ax, double ay, double bx, double by) {  // filled
        if (ctx) { OfxPointD p[2] = {{ax, ay}, {bx, by}}; gDraw->draw(ctx, kOfxDrawPrimitiveRectangle, p, 2); return; }
        glBegin(GL_QUADS);
        glVertex2d(ax, ay); glVertex2d(bx, ay); glVertex2d(bx, by); glVertex2d(ax, by);
        glEnd();
    }
    void outline(double ax, double ay, double bx, double by) {
        lines(kOfxDrawPrimitiveLineLoop, {{ax, ay}, {bx, ay}, {bx, by}, {ax, by}});
    }
    void line(double ax, double ay, double bx, double by) { lines(kOfxDrawPrimitiveLines, {{ax, ay}, {bx, by}}); }
    void ellipse(double cx, double cy, double rx, double ry) {
        std::vector<OfxPointD> p;
        for (int i = 0; i < 16; ++i) {
            double a = i * 6.283185307 / 16;
            p.push_back({cx + rx * std::cos(a), cy + ry * std::sin(a)});
        }
        lines(kOfxDrawPrimitiveLineLoop, p);
    }
};

// 5x7 bitmap font: rows top->bottom, bit 4 = leftmost column.
static const uint8_t* glyph(char c) {
    static const uint8_t font[][7] = {
        {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11}, {0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E}, {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E},
        {0x1C,0x12,0x11,0x11,0x11,0x12,0x1C}, {0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F}, {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10},
        {0x0E,0x11,0x10,0x17,0x11,0x11,0x0F}, {0x11,0x11,0x11,0x1F,0x11,0x11,0x11}, {0x0E,0x04,0x04,0x04,0x04,0x04,0x0E},
        {0x07,0x02,0x02,0x02,0x02,0x12,0x0C}, {0x11,0x12,0x14,0x18,0x14,0x12,0x11}, {0x10,0x10,0x10,0x10,0x10,0x10,0x1F},
        {0x11,0x1B,0x15,0x15,0x11,0x11,0x11}, {0x11,0x11,0x19,0x15,0x13,0x11,0x11}, {0x0E,0x11,0x11,0x11,0x11,0x11,0x0E},
        {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10}, {0x0E,0x11,0x11,0x11,0x15,0x12,0x0D}, {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11},
        {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E}, {0x1F,0x04,0x04,0x04,0x04,0x04,0x04}, {0x11,0x11,0x11,0x11,0x11,0x11,0x0E},
        {0x11,0x11,0x11,0x11,0x11,0x0A,0x04}, {0x11,0x11,0x11,0x15,0x15,0x15,0x0A}, {0x11,0x11,0x0A,0x04,0x0A,0x11,0x11},
        {0x11,0x11,0x0A,0x04,0x04,0x04,0x04}, {0x1F,0x01,0x02,0x04,0x08,0x10,0x1F},
    };
    static const uint8_t digits[][7] = {
        {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E}, {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E}, {0x0E,0x11,0x01,0x02,0x04,0x08,0x1F},
        {0x1F,0x02,0x04,0x02,0x01,0x11,0x0E}, {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02}, {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E},
        {0x06,0x08,0x10,0x1E,0x11,0x11,0x0E}, {0x1F,0x01,0x02,0x04,0x08,0x08,0x08}, {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E},
        {0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C},
    };
    static const uint8_t dash[7] = {0, 0, 0, 0x1F, 0, 0, 0}, colon[7] = {0, 0x0C, 0x0C, 0, 0x0C, 0x0C, 0};
    static const uint8_t dot[7] = {0, 0, 0, 0, 0, 0x0C, 0x0C}, slash[7] = {0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10};
    c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    if (c >= 'A' && c <= 'Z') return font[c - 'A'];
    if (c >= '0' && c <= '9') return digits[c - '0'];
    if (c == '-') return dash;
    if (c == ':') return colon;
    if (c == '.') return dot;
    if (c == '/') return slash;
    return nullptr;
}

// Text with its bottom-left at (x, y); px/py = canonical size of one font pixel.
static void drawText(Painter& pt, double x, double y, const std::string& s, double px, double py) {
    for (size_t i = 0; i < s.size(); ++i) {
        const uint8_t* g = glyph(s[i]);
        if (!g) continue;
        for (int r = 0; r < 7; ++r)
            for (int b = 0; b < 5; ++b)
                if ((g[r] >> (4 - b)) & 1) {
                    double gx = x + (static_cast<double>(i) * 6 + b) * px, gy = y + (6 - r) * py;
                    pt.rect(gx, gy, gx + px, gy + py);
                }
    }
}

static double textWidth(const std::string& s, double px) { return (static_cast<double>(s.size()) * 6 - 1) * px; }

struct ICtx {
    OfxImageEffectHandle effect = nullptr;
    OfxParamSetHandle ps = nullptr;
    InstanceData* inst = nullptr;
    double t = 0, sx = 1, sy = 1;  // canonical units per screen pixel
    double rod[4] = {0, 0, 0, 0};
    bool hasRod = false;
};

static bool getICtx(OfxPropertySetHandle args, ICtx& c) {
    void* e = nullptr;
    gProp->propGetPointer(args, kOfxPropEffectInstance, 0, &e);
    if (!e) return false;
    c.effect = static_cast<OfxImageEffectHandle>(e);
    gEffect->getParamSet(c.effect, &c.ps);
    c.inst = getInstance(c.effect);
    if (!c.inst) return false;
    gProp->propGetDouble(args, kOfxPropTime, 0, &c.t);
    double scale[2] = {1, 1};
    gProp->propGetDoubleN(args, kOfxInteractPropPixelScale, 2, scale);
    c.sx = scale[0] > 0 ? scale[0] : 1; c.sy = scale[1] > 0 ? scale[1] : 1;
    double uiScale = 1.0;  // Canvas Overlay Scale: every on-screen size (handles, text, list) scales with it
    getParam(c.ps, "overlayScale", c.t, &uiScale);
    if (uiScale > 0.05) { c.sx *= uiScale; c.sy *= uiScale; }
    OfxImageClipHandle clip; OfxRectD r{};
    if (gEffect->clipGetHandle(c.effect, kOfxImageEffectSimpleSourceClipName, &clip, nullptr) == kOfxStatOK &&
        gEffect->clipGetRegionOfDefinition(clip, c.t, &r) == kOfxStatOK && r.x2 > r.x1 && r.y2 > r.y1) {
        c.rod[0] = r.x1; c.rod[1] = r.y1; c.rod[2] = r.x2; c.rod[3] = r.y2;
        c.hasRod = true;
    }
    return true;
}

// The object list drawn to the right of the image.
struct PanelGeom {
    double x0 = 0, x1 = 0, top = 0, rowH = 0;
    int rows = 0;
};
static const int kPanelHeaderRows = 4;  // OBJECTS, INIT FRAME, TRACKED, TOOL

// What the viewer shows at the current frame when tracking is on.
struct TrackView {
    int  mode = kTrackLocked;
    bool track = false;      // a tracking mode (not No Init Frame)
    bool atInit = true;      // current frame is the Init Frame (objects are edited here)
    bool locked = true;      // Locked Init Frame
    int  init = 1, frame = 0;
    bool haveBoxes = false;  // tracked boxes for this frame are known (it has been rendered)
    std::vector<TrackedBox> boxes;
    bool haveRange = false;
    int  lo = 0, hi = 0;
    std::vector<std::array<double, 4>> crops;  // AI crop windows of this frame
    const TrackedBox* box(int id) const {
        for (const TrackedBox& b : boxes) if (b.id == id) return &b;
        return nullptr;
    }
};

static TrackView trackView(const ICtx& c) {
    TrackView v;
    v.mode = getInt(c.ps, "trackingMode", kTrackLocked);
    v.track = v.mode != kTrackNone;
    v.locked = v.mode != kTrackDynamic;
    v.init = getInt(c.ps, "initFrame", 1);
    v.frame = static_cast<int>(std::lround(c.t));
    v.atInit = !v.track || v.frame == v.init;
    std::lock_guard<std::mutex> g(c.inst->trackLock);
    auto it = c.inst->tracked.find(v.frame);
    if (it != c.inst->tracked.end()) { v.haveBoxes = true; v.boxes = it->second; }
    auto ct = c.inst->crops.find(v.frame);
    if (ct != c.inst->crops.end()) v.crops = ct->second;
    v.haveRange = c.inst->haveRange; v.lo = c.inst->trackLo; v.hi = c.inst->trackHi;
    return v;
}

// The box shown (and transformed) for an object on the current frame, canonical coords.
// Init Frame: the box exactly as drawn. Tracked frames: the correction key if there is one, else the box
// around the tracked matte (Auto Fit), or the drawn size centred on it (Auto Fit off).
static bool shownBox(const ICtx& c, const Obj& o, const TrackView& tv, double r[4]) {
    if (tv.atInit) {
        if (o.type != kObjBox) return false;
        r[0] = o.x0; r[1] = o.y0; r[2] = o.x1; r[3] = o.y1;
        return true;
    }
    auto k = o.keys.find(tv.frame);
    if (k != o.keys.end()) { for (int i = 0; i < 4; ++i) r[i] = k->second[i]; return true; }
    const TrackedBox* b = tv.box(o.id);
    if (!b || !b->valid || b->x1 <= b->x0 || b->y1 <= b->y0) return false;
    r[0] = b->x0; r[1] = b->y0; r[2] = b->x1; r[3] = b->y1;
    if (o.type == kObjBox && !getInt(c.ps, "autoFitBox", 1)) {
        const double cx = (b->x0 + b->x1) / 2, cy = (b->y0 + b->y1) / 2;
        const double hw = std::abs(o.x1 - o.x0) / 2, hh = std::abs(o.y1 - o.y0) / 2;
        r[0] = cx - hw; r[2] = cx + hw; r[1] = cy - hh; r[3] = cy + hh;
    }
    return true;
}

// Box frame with its transform: round corner handles (resize) and a centre cross (move).
static void drawTransform(Painter& pt, const ICtx& c, const double r[4], const float* col, float a, bool sel, bool dashed) {
    pt.width(sel ? 2.5f : 1.5f);
    pt.dashed(dashed);
    pt.colour(col[0], col[1], col[2], a);
    pt.outline(r[0], r[1], r[2], r[3]);
    pt.dashed(false);
    const double rx = 5 * c.sx, ry = 5 * c.sy;
    const double cs[4][2] = {{r[0], r[1]}, {r[2], r[1]}, {r[0], r[3]}, {r[2], r[3]}};
    for (const auto& q : cs) {
        pt.width(3.f);
        pt.colour(0, 0, 0, 0.55f * a);
        pt.ellipse(q[0], q[1], rx, ry);
        pt.width(1.5f);
        if (sel) pt.colour(1.f, 1.f, 1.f, a); else pt.colour(col[0], col[1], col[2], a);
        pt.ellipse(q[0], q[1], rx, ry);
        if (sel) pt.rect(q[0] - 1.5 * c.sx, q[1] - 1.5 * c.sy, q[0] + 1.5 * c.sx, q[1] + 1.5 * c.sy);
    }
    const double mx = (r[0] + r[2]) / 2, my = (r[1] + r[3]) / 2, ax = 8 * c.sx, ay = 8 * c.sy;
    pt.width(3.f);
    pt.colour(0, 0, 0, 0.55f * a);
    pt.line(mx - ax, my, mx + ax, my);
    pt.line(mx, my - ay, mx, my + ay);
    pt.width(1.5f);
    if (sel) pt.colour(1.f, 1.f, 1.f, a); else pt.colour(col[0], col[1], col[2], a);
    pt.line(mx - ax, my, mx + ax, my);
    pt.line(mx, my - ay, mx, my + ay);
}

static const float* objColour(const Scene& s, const Obj& o) {
    return kObjCol[static_cast<size_t>(&o - s.objs.data()) % kNumObjCol];
}

// Dynamic Init Frame: editing away from the Init Frame restarts tracking here. Objects become
// boxes at their tracked position; text objects stay text; objects lost at this frame are dropped.
static bool rebaseScene(const ICtx& c, Scene& s, const TrackView& v) {
    if (!v.haveBoxes) return false;
    Scene n;
    n.init = v.frame;
    n.next = s.next;
    for (const Obj& o : s.objs) {
        if (o.type == kObjText) { n.objs.push_back(o); continue; }
        const TrackedBox* b = v.box(o.id);
        if (!b || !b->valid) continue;
        Obj r; r.id = o.id; r.type = kObjBox; r.vis = o.vis;
        r.x0 = b->x0; r.y0 = b->y0; r.x1 = b->x1; r.y1 = b->y1;
        n.objs.push_back(r);
    }
    s = n;
    setInitFrame(c.ps, v.frame);
    return true;
}

static bool panelGeom(const ICtx& c, const Scene& s, PanelGeom& g) {
    if (!getInt(c.ps, "showPanel", 1)) return false;
    if (getInt(c.ps, "pinPanel", 0) && c.inst->pinValid) {  // pinned to the viewer's top-left corner
        g.x0 = c.inst->pinX;
        g.top = c.inst->pinY;
    } else {
        if (!c.hasRod) return false;
        g.x0 = c.rod[2] + 14 * c.sx;
        g.top = c.rod[3];
    }
    g.x1 = g.x0 + 232 * c.sx;
    g.rowH = 20 * c.sy;
    g.rows = kPanelHeaderRows + static_cast<int>(s.objs.size());
    return true;
}


// OpenGL overlays: canonical coords of a point `margin` screen pixels in from the viewer's top-left corner.
static bool viewerTopLeft(double margin, double& x, double& y) {
    GLdouble mv[16], pr[16];
    GLint vp[4];
    glGetDoublev(GL_MODELVIEW_MATRIX, mv);
    glGetDoublev(GL_PROJECTION_MATRIX, pr);
    glGetIntegerv(GL_VIEWPORT, vp);
    if (vp[2] <= 0 || vp[3] <= 0) return false;
    double a[16];  // a = pr * mv (column-major)
    for (int col = 0; col < 4; ++col)
        for (int row = 0; row < 4; ++row) {
            double v = 0;
            for (int k = 0; k < 4; ++k) v += pr[k * 4 + row] * mv[col * 4 + k];
            a[col * 4 + row] = v;
        }
    if (std::abs(a[3]) > 1e-9 || std::abs(a[7]) > 1e-9 || std::abs(a[15]) < 1e-12) return false;  // not 2D
    const double nx = (-1.0 + 2.0 * margin / vp[2]) * a[15], ny = (1.0 - 2.0 * margin / vp[3]) * a[15];
    const double det = a[0] * a[5] - a[4] * a[1];
    if (std::abs(det) < 1e-18) return false;
    const double bx = nx - a[12], by = ny - a[13];
    x = (bx * a[5] - a[4] * by) / det;
    y = (a[0] * by - a[1] * bx) / det;
    return true;
}

static void drawOverlay(const ICtx& c, Painter& pt) {
    InstanceData& in = *c.inst;
    const TrackView tv = trackView(c);
    Scene s = in.editing ? in.edit : readScene(c.ps);
    const bool labels = getInt(c.ps, "showLabels", 1) != 0;
    double ui[4] = {0.0, 0.652, 1.0, 1.0};  // Overlay UI Color
    getParam(c.ps, "overlayUiColor", c.t, &ui[0], &ui[1], &ui[2], &ui[3]);
    const float ur = static_cast<float>(ui[0]), ug = static_cast<float>(ui[1]), ub = static_cast<float>(ui[2]);
    const float ua = static_cast<float>(ui[3]);
    in.pinValid = false;
    if (!pt.ctx && getInt(c.ps, "pinPanel", 0)) {
        double px = 0, py = 0;
        if (viewerTopLeft(12.0, px, py)) { in.pinX = px; in.pinY = py; in.pinValid = true; }
    }
    const double fpx = 1.6 * c.sx, fpy = 1.6 * c.sy;  // font pixel
    const double hs = 4 * c.sx, hsy = 4 * c.sy;      // point marker half-size

    // AI crop windows: the part of the frame the tracker looks at.
    for (const auto& r : tv.crops) {
        pt.width(1.f);
        pt.dashed(true);
        pt.colour(ur, ug, ub, 0.85f * ua);
        pt.outline(r[0], r[1], r[2], r[3]);
        pt.dashed(false);
        if (labels) drawText(pt, r[0] + 4 * c.sx, r[3] - 3 * c.sy - 7 * fpy, "AI CROP", fpx, fpy);
    }

    for (const Obj& o : s.objs) {
        const bool sel = o.id == in.sel;
        const float* col = objColour(s, o);
        const float a = o.vis ? 1.f : 0.45f;
        double r[4];
        const bool hasBox = shownBox(c, o, tv, r);
        const bool key = !tv.atInit && o.keys.count(tv.frame) != 0;
        if (hasBox) drawTransform(pt, c, r, col, a, sel, !o.vis);
        if (tv.atInit)
            for (const Pt& q : o.pts) {
                pt.colour(0, 0, 0, 0.8f * a);
                pt.rect(q.x - hs - c.sx, q.y - hsy - c.sy, q.x + hs + c.sx, q.y + hsy + c.sy);
                if (q.fg) pt.colour(0.2f, 0.95f, 0.35f, a); else pt.colour(1.0f, 0.25f, 0.25f, a);
                pt.rect(q.x - hs, q.y - hsy, q.x + hs, q.y + hsy);
            }
        if (labels && o.type != kObjText) {
            std::string name = objName(o) + (key ? " KEY" : "");
            double lx = 0, ly = 0;
            if (hasBox) { lx = r[0]; ly = r[3]; }
            else if (tv.atInit && !o.pts.empty()) { lx = o.pts[0].x + 8 * c.sx; ly = o.pts[0].y + 8 * c.sy; }
            else continue;
            double w = textWidth(name, fpx) + 8 * c.sx, h = 7 * fpy + 6 * c.sy;
            pt.colour(col[0] * 0.8f, col[1] * 0.8f, col[2] * 0.8f, 0.9f * a);
            pt.rect(lx, ly, lx + w, ly + h);
            pt.colour(1.f, 1.f, 1.f, a);
            drawText(pt, lx + 4 * c.sx, ly + 3 * c.sy, name, fpx, fpy);
        }
    }

    // Box being drawn.
    if (in.drag == kDragNewBox) {
        pt.width(1.5f);
        pt.dashed(true);
        const float* nc = kObjCol[s.objs.size() % kNumObjCol];
        pt.colour(nc[0], nc[1], nc[2], 1.f);
        pt.outline(in.sx, in.sy, in.cx, in.cy);
        pt.dashed(false);
    }

    // Object list.
    PanelGeom g;
    if (!panelGeom(c, s, g)) return;
    const double bottom = g.top - g.rows * g.rowH;
    pt.colour(0.08f, 0.08f, 0.09f, 0.85f);
    pt.rect(g.x0, bottom, g.x1, g.top);
    pt.width(1.f);
    pt.colour(ur, ug, ub, 0.8f * ua);
    pt.outline(g.x0, bottom, g.x1, g.top);
    auto rowY = [&](int r) { return g.top - (r + 1) * g.rowH; };
    const double ty = (g.rowH - 7 * fpy) / 2;
    pt.colour(ur, ug, ub, ua);
    drawText(pt, g.x0 + 8 * c.sx, rowY(0) + ty, "OBJECTS " + std::to_string(s.objs.size()), fpx, fpy);
    pt.colour(0.6f, 0.6f, 0.62f, 1.f);
    drawText(pt, g.x0 + 8 * c.sx, rowY(1) + ty, tv.track
        ? "INIT FRAME " + std::to_string(tv.init) +
          (tv.mode == kTrackDynamic ? " DYNAMIC" : tv.mode == kTrackManual ? " MANUAL" : " LOCKED")
        : std::string("NO INIT FRAME"), fpx, fpy);
    drawText(pt, g.x0 + 8 * c.sx, rowY(2) + ty, !tv.track ? std::string("PER FRAME")
        : (tv.haveRange && !s.objs.empty()) ? "TRACKED " + std::to_string(tv.lo) + "-" + std::to_string(tv.hi)
        : std::string("TRACKED -"), fpx, fpy);
    {
        const int tool = currentTool(c.ps);
        std::string row = "TOOL " + std::string(tool == kToolBox ? "ADD BOX" : tool == kToolPoint ? "ADD POINT" :
                                                tool == kToolRefine ? "REFINE FG/BG" : "SELECT");
        if (!tv.atInit && tool != kToolSelect && tv.mode != kTrackDynamic) {
            pt.colour(1.f, 0.75f, 0.3f, 1.f);
            row = "ADD AT INIT FRAME " + std::to_string(tv.init);
        } else if (!tv.atInit) {
            row += " - DRAG = KEY";
        }
        drawText(pt, g.x0 + 8 * c.sx, rowY(3) + ty, row, fpx, fpy);
    }
    for (size_t i = 0; i < s.objs.size(); ++i) {
        const Obj& o = s.objs[i];
        const double y = rowY(kPanelHeaderRows + static_cast<int>(i));
        const bool sel = o.id == in.sel;
        if (sel) { pt.colour(0.25f, 0.35f, 0.55f, 0.9f); pt.rect(g.x0 + c.sx, y, g.x1 - c.sx, y + g.rowH); }
        // eye
        const double ex = g.x0 + 16 * c.sx, ey = y + g.rowH / 2;
        pt.colour(0.9f, 0.9f, 0.9f, o.vis ? 1.f : 0.4f);
        pt.width(1.2f);
        pt.ellipse(ex, ey, 7 * c.sx, 4 * c.sy);
        if (o.vis) pt.rect(ex - 2 * c.sx, ey - 2 * c.sy, ex + 2 * c.sx, ey + 2 * c.sy);
        else pt.line(ex - 7 * c.sx, ey - 5 * c.sy, ex + 7 * c.sx, ey + 5 * c.sy);
        // name
        std::string name = objName(o);
        if (o.type == kObjText) name += " " + o.text.substr(0, 10);
        const TrackedBox* tb = tv.atInit ? nullptr : tv.box(o.id);
        if (!tv.atInit && o.keys.count(tv.frame)) name += " KEY";
        else if (tv.haveBoxes && !tv.atInit && o.type != kObjText && (!tb || !tb->valid)) name += " LOST";
        const float* oc = objColour(s, o);  // colour swatch = this object's matte colour
        pt.colour(oc[0], oc[1], oc[2], o.vis ? 1.f : 0.4f);
        pt.rect(g.x0 + 30 * c.sx, ey - 4 * c.sy, g.x0 + 38 * c.sx, ey + 4 * c.sy);
        pt.colour(1.f, 1.f, 1.f, o.vis ? 1.f : 0.5f);
        drawText(pt, g.x0 + 44 * c.sx, y + ty, name, fpx, fpy);
        // delete X
        const double xx = g.x1 - 14 * c.sx;
        pt.colour(1.f, 0.4f, 0.4f, 1.f);
        pt.width(1.5f);
        pt.line(xx - 4 * c.sx, ey - 4 * c.sy, xx + 4 * c.sx, ey + 4 * c.sy);
        pt.line(xx - 4 * c.sx, ey + 4 * c.sy, xx + 4 * c.sx, ey - 4 * c.sy);
    }
}

static void commitScene(const ICtx& c, Scene s, const char* what) {
    if (!s.objs.empty() && readScene(c.ps).objs.empty()) {
        s.init = static_cast<int>(std::lround(c.t));
        setInitFrame(c.ps, s.init);
    }
    editScene(c.inst, c.ps, s, what);
}

static bool isNear(double ax, double ay, double bx, double by, const ICtx& c, double px = 8) {
    return std::abs(ax - bx) <= px * c.sx && std::abs(ay - by) <= px * c.sy;
}

static OfxStatus penDown(const ICtx& c, double px, double py) {
    InstanceData& in = *c.inst;
    Scene s = readScene(c.ps);

    // Object list clicks.
    PanelGeom g;
    if (panelGeom(c, s, g) && px >= g.x0 && px <= g.x1 && py <= g.top && py >= g.top - g.rows * g.rowH) {
        int row = static_cast<int>((g.top - py) / g.rowH) - kPanelHeaderRows;
        if (row >= 0 && row < static_cast<int>(s.objs.size())) {
            Obj& o = s.objs[row];
            if (px < g.x0 + 28 * c.sx) { o.vis = !o.vis; editScene(c.inst, c.ps, s, o.vis ? "Show Object" : "Hide Object"); }
            else if (px > g.x1 - 26 * c.sx) { if (in.sel == o.id) in.sel = -1; s.remove(o.id); editScene(c.inst, c.ps, s, "Delete Object"); }
            else in.sel = o.id;
        }
        return kOfxStatOK;
    }

    TrackView tv = trackView(c);
    const int tool = currentTool(c.ps);
    const bool onTracked = tv.track && !tv.atInit;
    in.sx = in.cx = px; in.sy = in.cy = py; in.moved = false; in.keyFrame = INT_MIN;

    // Transform handles (round corners = resize, centre cross = move) work with every tool;
    // Select / Edit also moves a box by its inside. On a tracked frame the drag sets a correction key.
    auto grab = [&](const Obj& o, bool interior) -> bool {
        double r[4];
        if (!shownBox(c, o, tv, r)) return false;
        int kind = kDragNone, corner = 0;
        const double cs[4][2] = {{r[0], r[1]}, {r[2], r[1]}, {r[0], r[3]}, {r[2], r[3]}};
        for (int k = 0; k < 4 && kind == kDragNone; ++k)
            if (isNear(cs[k][0], cs[k][1], px, py, c, 9)) { kind = kDragCorner; corner = k; }
        if (kind == kDragNone && isNear((r[0] + r[2]) / 2, (r[1] + r[3]) / 2, px, py, c, 10)) kind = kDragMove;
        if (kind == kDragNone && interior && px >= r[0] && px <= r[2] && py >= r[1] && py <= r[3]) kind = kDragMove;
        if (kind == kDragNone) return false;
        in.sel = o.id; in.drag = kind; in.corner = corner; in.edit = s; in.editing = true; in.orig = o;
        for (int i = 0; i < 4; ++i) in.ob[i] = r[i];
        in.keyFrame = onTracked ? tv.frame : INT_MIN;
        return true;
    };
    if (const Obj* o = s.find(in.sel)) if (grab(*o, false)) return kOfxStatOK;
    for (auto it = s.objs.rbegin(); it != s.objs.rend(); ++it) if (grab(*it, false)) return kOfxStatOK;
    if (tool == kToolSelect) {
        if (const Obj* o = s.find(in.sel)) if (grab(*o, true)) return kOfxStatOK;
        for (auto it = s.objs.rbegin(); it != s.objs.rend(); ++it) if (grab(*it, true)) return kOfxStatOK;
    }

    // Away from the Init Frame nothing else is edited there; Dynamic mode moves the Init Frame here to add objects.
    if (onTracked && !s.objs.empty()) {
        if (tool == kToolSelect) {
            if (in.sel != -1) { in.sel = -1; return kOfxStatOK; }
            return kOfxStatReplyDefault;  // let the host pan/select
        }
        if (tv.mode != kTrackDynamic || !rebaseScene(c, s, tv)) return kOfxStatReplyDefault;
        editScene(c.inst, c.ps, s, "New Init Frame");
    }

    if (tool == kToolBox) {
        in.drag = kDragNewBox;
        return kOfxStatOK;
    }
    if (tool == kToolPoint || (tool == kToolRefine && !s.find(in.sel))) {
        Obj o; o.id = s.next++; o.type = kObjPoint;
        o.pts.push_back({px, py, 1});
        s.objs.push_back(o);
        in.sel = o.id;
        commitScene(c, s, "Add Point Object");
        return kOfxStatOK;
    }
    if (tool == kToolRefine) {
        Obj* o = s.find(in.sel);
        if (o->type == kObjText) return kOfxStatOK;
        for (Pt& q : o->pts)
            if (isNear(q.x, q.y, px, py, c)) {
                if (o->type == kObjPoint && &q == &o->pts[0]) return kOfxStatOK;  // keep the main click FG
                q.fg = !q.fg;
                commitScene(c, s, "Flip Refine Point");
                return kOfxStatOK;
            }
        o->pts.push_back({px, py, in.shift ? 0 : 1});
        commitScene(c, s, in.shift ? "Add BG Point" : "Add FG Point");
        return kOfxStatOK;
    }

    // Select / Edit on the Init Frame: drag a point (selected object first, then any object).
    auto grabPoint = [&](const Obj& o) -> bool {
        for (size_t k = 0; k < o.pts.size(); ++k)
            if (isNear(o.pts[k].x, o.pts[k].y, px, py, c)) {
                in.sel = o.id;
                in.drag = o.type == kObjPoint && k == 0 && o.pts.size() == 1 ? kDragMove : kDragPoint;
                in.ptIdx = static_cast<int>(k); in.edit = s; in.editing = true; in.orig = o;
                in.ob[0] = o.x0; in.ob[1] = o.y0; in.ob[2] = o.x1; in.ob[3] = o.y1;
                return true;
            }
        return false;
    };
    if (const Obj* o = s.find(in.sel)) if (grabPoint(*o)) return kOfxStatOK;
    for (auto it = s.objs.rbegin(); it != s.objs.rend(); ++it) if (grabPoint(*it)) return kOfxStatOK;
    if (in.sel != -1) { in.sel = -1; return kOfxStatOK; }
    return kOfxStatReplyDefault;  // let the host pan/select
}

static OfxStatus penMotion(const ICtx& c, double px, double py) {
    InstanceData& in = *c.inst;
    if (in.drag == kDragNone) return kOfxStatReplyDefault;
    in.cx = px; in.cy = py;
    if (!isNear(px, py, in.sx, in.sy, c, 2)) in.moved = true;
    if (in.drag == kDragNewBox) return kOfxStatOK;
    Obj* o = in.edit.find(in.orig.id);
    if (!o) return kOfxStatOK;
    const double dx = px - in.sx, dy = py - in.sy;
    if (in.drag == kDragMove || in.drag == kDragCorner) {
        double r[4] = {in.ob[0], in.ob[1], in.ob[2], in.ob[3]};
        if (in.drag == kDragMove) { r[0] += dx; r[2] += dx; r[1] += dy; r[3] += dy; }
        else { (in.corner & 1 ? r[2] : r[0]) += dx; (in.corner & 2 ? r[3] : r[1]) += dy; }
        if (in.keyFrame != INT_MIN) {
            o->keys[in.keyFrame] = {r[0], r[1], r[2], r[3]};
        } else {
            *o = in.orig;
            if (o->type == kObjBox) { o->x0 = r[0]; o->y0 = r[1]; o->x1 = r[2]; o->y1 = r[3]; }
            if (in.drag == kDragMove) for (Pt& q : o->pts) { q.x += dx; q.y += dy; }
        }
    } else if (in.drag == kDragPoint && in.ptIdx >= 0 && in.ptIdx < static_cast<int>(o->pts.size())) {
        o->pts[in.ptIdx].x = in.orig.pts[in.ptIdx].x + dx;
        o->pts[in.ptIdx].y = in.orig.pts[in.ptIdx].y + dy;
    }
    return kOfxStatOK;
}

static OfxStatus penUp(const ICtx& c, double px, double py) {
    InstanceData& in = *c.inst;
    if (in.drag == kDragNone) return kOfxStatReplyDefault;
    penMotion(c, px, py);
    const int drag = in.drag;
    in.drag = kDragNone;
    if (drag == kDragNewBox) {
        if (std::abs(px - in.sx) > 4 * c.sx && std::abs(py - in.sy) > 4 * c.sy) {
            Scene s = readScene(c.ps);
            Obj o; o.id = s.next++; o.type = kObjBox;
            o.x0 = std::min(in.sx, px); o.x1 = std::max(in.sx, px);
            o.y0 = std::min(in.sy, py); o.y1 = std::max(in.sy, py);
            s.objs.push_back(o);
            in.sel = o.id;
            commitScene(c, s, "Add Box Object");
        }
        return kOfxStatOK;
    }
    if (in.editing && in.moved) {
        const char* what = drag == kDragMove ? "Move Object" : "Edit Object";
        if (Obj* o = in.edit.find(in.orig.id)) {
            if (in.keyFrame != INT_MIN) {
                auto& k = o->keys[in.keyFrame];
                if (k[0] > k[2]) std::swap(k[0], k[2]);
                if (k[1] > k[3]) std::swap(k[1], k[3]);
                what = "Correct Object";
                // Boxes shown beyond the corrected frame are out of date until those frames render again.
                const int init = getInt(c.ps, "initFrame", 1), d = in.keyFrame > init ? 1 : -1;
                std::lock_guard<std::mutex> lk(in.trackLock);
                for (auto it = in.tracked.begin(); it != in.tracked.end();)
                    it = (it->first - in.keyFrame) * d > 0 ? in.tracked.erase(it) : std::next(it);
            } else {
                if (o->x0 > o->x1) std::swap(o->x0, o->x1);
                if (o->y0 > o->y1) std::swap(o->y0, o->y1);
                if (drag == kDragMove && o->type == kObjBox && getInt(c.ps, "reassignOnDrag", 0)) o->pts.clear();
            }
        }
        editScene(c.inst, c.ps, in.edit, what);
    }
    in.editing = false;
    in.keyFrame = INT_MIN;
    return kOfxStatOK;
}

static OfxStatus overlayMain(const char* action, const void* handle, OfxPropertySetHandle inArgs,
                             OfxPropertySetHandle /*outArgs*/) {
    try {
        OfxInteractHandle interact = (OfxInteractHandle)handle;
        if (!std::strcmp(action, kOfxActionDescribe)) {
            if (gInteract) {
                OfxPropertySetHandle props;
                if (gInteract->interactGetPropertySet(interact, &props) == kOfxStatOK)
                {
                    static const char* kSlave[] = {"scene", "showOverlay", "showLabels", "showPanel", "pinPanel",
                                                   "overlayUiColor", "overlayScale", "trackingMode", "initFrame"};
                    for (int i = 0; i < static_cast<int>(sizeof kSlave / sizeof kSlave[0]); ++i)
                        gProp->propSetString(props, kOfxInteractPropSlaveToParam, i, kSlave[i]);
                }
            }
            return kOfxStatOK;
        }
        if (!std::strcmp(action, kOfxActionCreateInstance) || !std::strcmp(action, kOfxActionDestroyInstance))
            return kOfxStatOK;

        ICtx c;
        if (!inArgs || !getICtx(inArgs, c)) return kOfxStatReplyDefault;
        if (!getInt(c.ps, "showOverlay", 1)) return kOfxStatReplyDefault;
        auto redraw = [&] { if (gInteract) gInteract->interactRedraw(interact); };

        if (!std::strcmp(action, kOfxInteractActionDraw)) {
            Painter pt;
            void* dc = nullptr;
            if (gDraw && gProp->propGetPointer(inArgs, kOfxInteractPropDrawContext, 0, &dc) == kOfxStatOK && dc)
                pt.ctx = static_cast<OfxDrawContextHandle>(dc);
            if (!pt.ctx) {
                glPushAttrib(GL_ALL_ATTRIB_BITS);
                glEnable(GL_BLEND);
                glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
                glDisable(GL_TEXTURE_2D);
                glEnable(GL_LINE_SMOOTH);
            }
            drawOverlay(c, pt);
            if (!pt.ctx) glPopAttrib();
            return kOfxStatOK;
        }
        if (!std::strcmp(action, kOfxInteractActionPenDown) || !std::strcmp(action, kOfxInteractActionPenMotion) ||
            !std::strcmp(action, kOfxInteractActionPenUp)) {
            double pos[2] = {0, 0};
            gProp->propGetDoubleN(inArgs, kOfxInteractPropPenPosition, 2, pos);
            OfxStatus st = !std::strcmp(action, kOfxInteractActionPenDown) ? penDown(c, pos[0], pos[1])
                         : !std::strcmp(action, kOfxInteractActionPenUp)   ? penUp(c, pos[0], pos[1])
                                                                          : penMotion(c, pos[0], pos[1]);
            if (st == kOfxStatOK) redraw();
            return st;
        }
        if (!std::strcmp(action, kOfxInteractActionKeyDown) || !std::strcmp(action, kOfxInteractActionKeyUp)) {
            int sym = 0;
            gProp->propGetInt(inArgs, kOfxPropKeySym, 0, &sym);
            const bool down = !std::strcmp(action, kOfxInteractActionKeyDown);
            if (sym == kOfxKey_Shift_L || sym == kOfxKey_Shift_R) { c.inst->shift = down; return kOfxStatReplyDefault; }
            if (sym == kOfxKey_Control_L || sym == kOfxKey_Control_R) { c.inst->ctrl = down; return kOfxStatReplyDefault; }
            if (down && c.inst->ctrl && (sym == kOfxKey_z || sym == kOfxKey_Z || sym == kOfxKey_y || sym == kOfxKey_Y)) {
                const bool redo = sym == kOfxKey_y || sym == kOfxKey_Y || c.inst->shift;
                if (undoRedo(c.inst, c.ps, redo)) { redraw(); return kOfxStatOK; }
                return kOfxStatReplyDefault;
            }
            if (down && (sym == kOfxKey_Delete || sym == kOfxKey_BackSpace) && c.inst->sel != -1) {
                Scene s = readScene(c.ps);
                if (Obj* o = s.find(c.inst->sel)) {
                    const TrackView tv = trackView(c);
                    if (!tv.atInit && o->keys.erase(tv.frame)) {
                        editScene(c.inst, c.ps, s, "Remove Correction Key");
                    } else {
                        s.remove(c.inst->sel);
                        c.inst->sel = -1;
                        editScene(c.inst, c.ps, s, "Delete Object");
                    }
                    redraw();
                    return kOfxStatOK;
                }
            }
            return kOfxStatReplyDefault;
        }
        if (!std::strcmp(action, kOfxInteractActionLoseFocus)) {
            c.inst->shift = false;
            c.inst->ctrl = false;
            return kOfxStatReplyDefault;
        }
    } catch (...) {
        return kOfxStatFailed;
    }
    return kOfxStatReplyDefault;
}

// ================================================================ entry points

static OfxStatus mainEntry(const char* action, const void* handle,
                           OfxPropertySetHandle inArgs, OfxPropertySetHandle outArgs) {
    OfxImageEffectHandle effect = (OfxImageEffectHandle)handle;
    try {
        if (!std::strcmp(action, kOfxActionLoad)) return onLoad();
        if (!std::strcmp(action, kOfxActionUnload)) return onUnload();
        if (!std::strcmp(action, kOfxActionDescribe)) return describe(effect);
        if (!std::strcmp(action, kOfxImageEffectActionDescribeInContext)) return describeInContext(effect);
        if (!std::strcmp(action, kOfxActionCreateInstance)) return createInstance(effect);
        if (!std::strcmp(action, kOfxActionDestroyInstance)) return destroyInstance(effect);
        if (!std::strcmp(action, kOfxImageEffectActionGetClipPreferences)) return getClipPreferences(effect, outArgs);
        if (!std::strcmp(action, kOfxActionInstanceChanged)) return instanceChanged(effect, inArgs);
        if (!std::strcmp(action, kOfxImageEffectActionRender)) return render(effect, inArgs);
        if (!std::strcmp(action, kOfxImageEffectActionGetFramesNeeded)) return getFramesNeeded(effect, inArgs, outArgs);
    } catch (const std::bad_alloc&) {
        return kOfxStatErrMemory;
    } catch (...) {
        return kOfxStatFailed;
    }
    return kOfxStatReplyDefault;
}

static void setHost(OfxHost* host) { gHost = host; }

static OfxPlugin gPlugin = {
    kOfxImageEffectPluginApi, 1, PLUGIN_IDENTIFIER,
    PLUGIN_VERSION_MAJOR, PLUGIN_VERSION_MINOR, setHost, mainEntry
};

OfxExport int OfxGetNumberOfPlugins(void) { return 1; }
OfxExport OfxPlugin* OfxGetPlugin(int nth) { return nth == 0 ? &gPlugin : nullptr; }
