// ---------------------------------------------------------------- CorridorKey tab
// CorridorKey 2.0 (Corridor Digital) keys green and blue screens. It runs from its own install, in its own
// Python, like the CorridorKey 2.0 node for Nuke: Run writes the plate (and the CK Hint matte) to EXR files in
// the Cache Folder, infer.py keys the whole range in the background, and the key is read back from the Cache
// Folder. Use AI MATTE / Use CorridorKey pick what this node shows: the AI MATTE result or the CorridorKey key.
// Included by FreeAiMatte.cpp (needs its helpers); CkJob is declared there, before InstanceData.

static const char* kCkCacheRequired =
    "Set a Cache Folder first (CorridorKey tab).\n\nCorridorKey saves the plate frames and the key there: "
    "choose a folder on your PC, then press Run CorridorKey again. Use one folder per node.";

static std::string ckNorm(std::string p) {
    std::replace(p.begin(), p.end(), '/', '\\');
    while (!p.empty() && (p.back() == '\\' || p.back() == ' ')) p.pop_back();
    while (!p.empty() && p.front() == ' ') p.erase(p.begin());
    return p;
}

static std::string ckEnv(const char* name) {
    const char* v = std::getenv(name);
    return v ? v : "";
}

static std::string ckReadText(const std::string& path) {
    FILE* fp = _wfopen(widen(path).c_str(), L"rb");
    if (!fp) return "";
    std::string s;
    char buf[4096];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, fp)) > 0) s.append(buf, n);
    std::fclose(fp);
    return s;
}

static bool ckWriteText(const std::string& path, const std::string& text) {
    FILE* fp = _wfopen(widen(path).c_str(), L"wb");
    if (!fp) return false;
    bool ok = std::fwrite(text.data(), 1, text.size(), fp) == text.size();
    return (std::fclose(fp) == 0) && ok;
}

// "key": "value" from a small JSON file (CorridorKey's own config files).
static std::string ckJsonString(const std::string& txt, const char* key) {
    const std::string k = std::string("\"") + key + "\"";
    size_t i = txt.find(k);
    if (i == std::string::npos) return "";
    i = txt.find(':', i + k.size());
    if (i == std::string::npos) return "";
    i = txt.find_first_not_of(" \t\r\n", i + 1);
    if (i == std::string::npos || txt[i] != '"') return "";
    std::string out;
    for (++i; i < txt.size() && txt[i] != '"'; ++i) {
        if (txt[i] == '\\' && i + 1 < txt.size()) ++i;
        out += txt[i];
    }
    return out;
}

static bool ckJsonInt(const std::string& txt, const char* key, int& v) {
    const std::string k = std::string("\"") + key + "\"";
    size_t i = txt.find(k);
    if (i == std::string::npos) return false;
    i = txt.find(':', i + k.size());
    if (i == std::string::npos) return false;
    return std::sscanf(txt.c_str() + i + 1, " %d", &v) == 1;
}

static bool ckIsFile(const std::string& p) { return !p.empty() && fileExists(widen(p)); }

struct CkPaths { std::string backend, python, ffmpeg; };

// The CorridorKey 2.0 install: the CorridorKey Folder setting, CORRIDORKEY_BACKEND, the CorridorKey Nuke
// plugin's corridorkey_config.json, or %USERPROFILE%\CorridorKey2.0 (the same order as that plugin).
static CkPaths ckFindBackend(const std::string& userFolder) {
    CkPaths r;
    const std::string home = ckEnv("USERPROFILE");
    const std::string cfg = ckReadText(home + "\\.nuke\\CorridorKey\\corridorkey_config.json");
    const std::string cfgBackend = ckNorm(ckJsonString(cfg, "backend"));
    for (const std::string& c : {ckNorm(userFolder), ckNorm(ckEnv("CORRIDORKEY_BACKEND")), cfgBackend,
                                 home + "\\CorridorKey2.0"})
        if (!c.empty() && ckIsFile(c + "\\infer.py")) { r.backend = c; break; }
    if (r.backend.empty()) return r;

    const bool sameAsCfg = !cfgBackend.empty() && _stricmp(cfgBackend.c_str(), r.backend.c_str()) == 0;
    std::vector<std::string> py;
    if (sameAsCfg) py.push_back(ckNorm(ckJsonString(cfg, "python")));
    py.push_back(r.backend + "\\_conda\\envs\\corridorkey\\python.exe");
    if (r.backend.size() > 2 && r.backend[1] == ':')
        py.push_back(r.backend.substr(0, 2) + "\\CorridorKey_conda\\envs\\corridorkey\\python.exe");
    py.push_back(r.backend + "\\venv\\Scripts\\python.exe");
    for (const std::string& p : py)
        if (ckIsFile(p)) { r.python = p; break; }

    const std::string pyDir = r.python.empty() ? "" : r.python.substr(0, r.python.find_last_of('\\'));
    std::vector<std::string> ff;
    if (sameAsCfg) ff.push_back(ckNorm(ckJsonString(cfg, "ffmpeg")));
    if (!pyDir.empty()) { ff.push_back(pyDir + "\\Library\\bin\\ffmpeg.exe"); ff.push_back(pyDir + "\\ffmpeg.exe"); }
    r.ffmpeg = "ffmpeg";
    for (const std::string& p : ff)
        if (ckIsFile(p)) { r.ffmpeg = p; break; }
    return r;
}

// Folders put on PATH so the environment's Python and its DLLs work without "conda activate".
static std::vector<std::string> ckPythonDirs(const std::string& python) {
    const std::string root = python.substr(0, python.find_last_of('\\'));
    std::string leaf = root.substr(root.find_last_of('\\') + 1);
    std::transform(leaf.begin(), leaf.end(), leaf.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (leaf == "scripts") return {root};
    return {root, root + "\\Library\\mingw-w64\\bin", root + "\\Library\\usr\\bin", root + "\\Library\\bin",
            root + "\\Scripts"};
}

struct CkCiLess {
    bool operator()(const std::wstring& a, const std::wstring& b) const { return _wcsicmp(a.c_str(), b.c_str()) < 0; }
};

// Nuke's environment without its Python settings, plus what CorridorKey's Python needs.
static std::vector<wchar_t> ckEnvironment(const std::vector<std::string>& pathDirs, const std::string& hfHome) {
    std::map<std::wstring, std::wstring, CkCiLess> vars;
    if (LPWCH env = GetEnvironmentStringsW()) {
        for (LPWCH p = env; *p; p += wcslen(p) + 1) {
            std::wstring e(p);
            size_t eq = e.find(L'=', 1);
            if (eq != std::wstring::npos) vars[e.substr(0, eq)] = e.substr(eq + 1);
        }
        FreeEnvironmentStringsW(env);
    }
    for (const wchar_t* k : {L"PYTHONPATH", L"PYTHONHOME", L"PYTHONSTARTUP", L"PYTHONUSERBASE"}) vars.erase(k);
    vars[L"PYTHONUNBUFFERED"] = L"1";
    vars[L"PYTHONIOENCODING"] = L"utf-8";
    vars[L"PYTHONNOUSERSITE"] = L"1";
    vars[L"OPENCV_IO_ENABLE_OPENEXR"] = L"1";
    vars[L"HF_HOME"] = widen(hfHome);
    std::wstring path;
    for (const std::string& d : pathDirs) path += widen(d) + L";";
    vars[L"PATH"] = path + vars[L"PATH"];
    std::vector<wchar_t> block;
    for (const auto& kv : vars) {
        const std::wstring e = kv.first + L"=" + kv.second;
        block.insert(block.end(), e.begin(), e.end());
        block.push_back(0);
    }
    block.push_back(0);
    return block;
}

static std::string ckQuote(const std::string& a) {
    if (!a.empty() && a.find_first_of(" \t\"") == std::string::npos) return a;
    std::string q = "\"";
    for (char c : a) { if (c == '"') q += '\\'; q += c; }
    return q + "\"";
}

static void ckSetStatus(CkJob& job, const std::string& s) {
    std::lock_guard<std::mutex> g(job.m);
    if (job.status != s) { job.status = s; job.statusDirty = true; }
}

static int ckCountFiles(const std::string& dir, const wchar_t* ext) {
    std::error_code ec;
    int n = 0;
    for (const auto& e : std::filesystem::directory_iterator(widen(dir), ec)) {
        std::error_code ec2;
        if (e.is_regular_file(ec2) && _wcsicmp(e.path().extension().wstring().c_str(), ext) == 0) ++n;
    }
    return n;
}

// Runs one command with its output going to the log; each output line (tqdm's \r updates too) to onLine.
// Returns the exit code, or -1 if it could not start.
static int ckRunProcess(CkJob& job, const std::vector<std::string>& args, const std::string& cwd,
                        const std::vector<wchar_t>& env, FILE* log,
                        const std::function<void(const std::string&)>& onLine) {
    std::string cmd;
    for (const std::string& a : args) cmd += (cmd.empty() ? "" : " ") + ckQuote(a);
    if (log) { std::fprintf(log, "%s\n\n", cmd.c_str()); std::fflush(log); }
    SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
    HANDLE rd = nullptr, wr = nullptr;
    if (!CreatePipe(&rd, &wr, &sa, 0)) return -1;
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    HANDLE nul = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr);
    STARTUPINFOW si{};
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = nul;
    si.hStdOutput = wr;
    si.hStdError = wr;
    PROCESS_INFORMATION pi{};
    std::wstring wcmd = widen(cmd);
    std::vector<wchar_t> buf(wcmd.begin(), wcmd.end());
    buf.push_back(0);
    const BOOL ok = CreateProcessW(nullptr, buf.data(), nullptr, nullptr, TRUE,
                                   CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT,
                                   const_cast<wchar_t*>(env.data()), widen(cwd).c_str(), &si, &pi);
    const DWORD startErr = GetLastError();
    CloseHandle(wr);
    if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
    if (!ok) {
        CloseHandle(rd);
        if (log) std::fprintf(log, "Could not start it (Windows error %lu).\n", startErr);
        return -1;
    }
    CloseHandle(pi.hThread);
    {
        std::lock_guard<std::mutex> g(job.m);
        job.proc = pi.hProcess;
        if (job.cancel) TerminateProcess(pi.hProcess, 1);
    }
    std::string pending;
    char chunk[4096];
    DWORD got = 0;
    while (ReadFile(rd, chunk, sizeof chunk, &got, nullptr) && got) {
        if (log) { std::fwrite(chunk, 1, got, log); std::fflush(log); }
        for (DWORD i = 0; i < got; ++i) {
            const char c = chunk[i];
            if (c == '\n' || c == '\r') { if (!pending.empty()) onLine(pending); pending.clear(); }
            else pending += c;
        }
    }
    if (!pending.empty()) onLine(pending);
    CloseHandle(rd);
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    {
        std::lock_guard<std::mutex> g(job.m);
        job.proc = nullptr;
    }
    CloseHandle(pi.hProcess);
    return static_cast<int>(code);
}

// CorridorKey writes ZIP-compressed EXRs; its own Python turns them into plain half-float RGBA files
// ("CKH1", int32 width, int32 height, then rows top to bottom) that this plugin reads directly.
static const char* kCkConvertPy =
    "import glob, os, sys\n"
    "os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR', '1')\n"
    "import cv2, numpy as np\n"
    "src, dst = sys.argv[1], sys.argv[2]\n"
    "os.makedirs(dst, exist_ok=True)\n"
    "for f in sorted(glob.glob(os.path.join(src, '*.exr'))):\n"
    "    im = cv2.imread(f, cv2.IMREAD_UNCHANGED)\n"
    "    if im is None:\n"
    "        sys.exit('cannot read ' + f)\n"
    "    im = im.astype(np.float32)\n"
    "    if im.ndim == 2:\n"
    "        im = np.dstack([im, im, im, np.ones_like(im)])\n"
    "    elif im.shape[2] == 3:\n"
    "        im = np.dstack([im, np.ones(im.shape[:2], np.float32)])\n"
    "    im = np.ascontiguousarray(im[:, :, [2, 1, 0, 3]].astype(np.float16))\n"
    "    h, w = im.shape[:2]\n"
    "    name = os.path.splitext(os.path.basename(f))[0] + '.ckh'\n"
    "    with open(os.path.join(dst, name), 'wb') as o:\n"
    "        o.write(b'CKH1' + np.array([w, h], np.int32).tobytes())\n"
    "        o.write(im.tobytes())\n"
    "    print('converted', name, flush=True)\n";

// Background thread: infer.py, then reading the key back. convertOnly: only the reading back
// (Reload Result on a cache keyed earlier, e.g. by the CorridorKey node).
static void ckWorker(CkJob* jp, bool convertOnly) {
    CkJob& job = *jp;
    int first, last, hintMode, lowVram, window;
    double quality, despill, fps;
    std::string cache, backend, python, ffmpeg;
    {
        std::lock_guard<std::mutex> g(job.m);
        first = job.first; last = job.last; hintMode = job.hintMode; lowVram = job.lowVram; window = job.window;
        quality = job.hintQuality; despill = job.despill; fps = job.fps;
        cache = job.cache; backend = job.backend; python = job.python; ffmpeg = job.ffmpeg;
    }
    const int n = last - first + 1;
    const std::string exrDir = cache + "\\out\\plate_cutout_exr", keyDir = cache + "\\out\\ofx";
    const std::vector<wchar_t> env = ckEnvironment(ckPythonDirs(python), backend + "\\_cache\\hf");
    FILE* log = _wfopen(widen(cache + "\\corridorkey_log.txt").c_str(), convertOnly ? L"ab" : L"wb");
    std::vector<std::string> tail;
    int code = 0;
    if (!convertOnly) {
        std::vector<std::string> args = {
            python, "-u", backend + "\\infer.py", "--input", cache + "\\plate", "--output_dir", cache + "\\out",
            "--frame_dir_fps", fmt("%g", fps), "--output_format", "exr", "--outputs", "cutout",
            "--despill_strength", fmt("%.3f", despill), "--temp_dir", cache + "\\tmp", "--ffmpeg_bin", ffmpeg};
        if (hintMode == 1)
            args.insert(args.end(), {"--hint_first_frame", cache + fmt("\\hint\\hint.%06d.exr", first),
                                     "--hint_quality", fmt("%.3f", quality)});
        else if (hintMode == 2)
            args.insert(args.end(), {"--hint_video", cache + "\\hint", "--hint_quality", fmt("%.3f", quality)});
        int chunk = window;
        if (lowVram) { args.push_back("--low_vram"); if (chunk <= 0) chunk = 4; }
        if (chunk > 0)
            args.insert(args.end(), {"--hann_chunk", std::to_string(chunk), "--hann_stride",
                                     std::to_string(std::max(1, chunk / 2))});
        ckSetStatus(job, "CorridorKey: loading model...");
        code = ckRunProcess(job, args, backend, env, log, [&](const std::string& s) {
            tail.push_back(s);
            if (tail.size() > 12) tail.erase(tail.begin());
            const size_t w = s.find("window ");
            int a = 0, b = 0;
            if (w != std::string::npos && std::sscanf(s.c_str() + w + 7, "%d/%d", &a, &b) == 2)
                ckSetStatus(job, fmt("CorridorKey: temporal pass %d/%d", a, b));
            else if (s.find("prepass") != std::string::npos)
                ckSetStatus(job, "CorridorKey: " + s.substr(s.find_first_not_of(' ')));
            const int done = ckCountFiles(exrDir, L".exr");
            if (done > 0) ckSetStatus(job, fmt("CorridorKey: writing frames %d/%d", done, n));
        });
    }
    bool cancelled, ok = false;
    {
        std::lock_guard<std::mutex> g(job.m);
        cancelled = job.cancel;
    }
    std::string final;
    const int exrCount = ckCountFiles(exrDir, L".exr");
    if (cancelled) {
        final = "cancelled";
    } else if (code != 0 || exrCount == 0) {
        final = code == -1 ? "FAILED - CorridorKey's Python did not start, see corridorkey_log.txt in the cache folder"
                           : fmt("FAILED (exit %d) - see corridorkey_log.txt in the cache folder", code);
        if (convertOnly) final = "No CorridorKey result in the cache folder yet. Press Run CorridorKey.";
    } else {
        ckSetStatus(job, "reading the key back...");
        const std::string script = cache + "\\ck_to_ofx.py";
        std::error_code ec;
        std::filesystem::remove_all(widen(keyDir), ec);
        int conv = 0;
        if (!ckWriteText(script, kCkConvertPy)) {
            code = -1;
        } else {
            code = ckRunProcess(job, {python, "-u", script, exrDir, keyDir}, cache, env, log, [&](const std::string& s) {
                if (s.rfind("converted", 0) == 0) ckSetStatus(job, fmt("reading the key back %d/%d", ++conv, exrCount));
            });
        }
        const int count = ckCountFiles(keyDir, L".ckh");
        {
            std::lock_guard<std::mutex> g(job.m);
            cancelled = job.cancel;
        }
        if (cancelled) {
            final = "cancelled";
        } else if (code != 0 || count == 0) {
            final = fmt("FAILED reading the key back (exit %d) - see corridorkey_log.txt in the cache folder", code);
        } else {
            ok = true;
            final = fmt("keyed %d frames (%d-%d)", count, first, first + count - 1);
            std::lock_guard<std::mutex> g(job.m);
            job.keyedFirst = first;
            job.keyedCount = count;
        }
    }
    if (log) {
        if (!ok && !tail.empty()) {
            std::fprintf(log, "\n--- last lines ---\n");
            for (const std::string& s : tail) std::fprintf(log, "%s\n", s.c_str());
        }
        std::fprintf(log, "\n%s\n", final.c_str());
        std::fclose(log);
    }
    logLine("CorridorKey: " + final + " (" + cache + ")");
    ckSetStatus(job, final);
    std::lock_guard<std::mutex> g(job.m);
    job.failed = !ok && !cancelled;
    job.success = ok;
    job.finished = true;
    job.state = kCkIdle;
}

// ---- UI-thread timer: shows progress in Status and shows the key when the job is done.

static std::mutex gCkTimersLock;
static std::map<UINT_PTR, OfxImageEffectHandle> gCkTimers;

static void ckSetParamStr(OfxParamSetHandle ps, const char* name, const std::string& v) {
    if (OfxParamHandle h = ph(ps, name)) gParam->paramSetValue(h, v.c_str());
}
static void ckSetParamInt(OfxParamSetHandle ps, const char* name, int v) {
    if (OfxParamHandle h = ph(ps, name)) gParam->paramSetValue(h, v);
}

static void CALLBACK ckTimerProc(HWND, UINT, UINT_PTR id, DWORD) {
    OfxImageEffectHandle effect = nullptr;
    {
        std::lock_guard<std::mutex> g(gCkTimersLock);
        auto it = gCkTimers.find(id);
        if (it == gCkTimers.end()) { KillTimer(nullptr, id); return; }
        effect = it->second;
    }
    InstanceData* inst = getInstance(effect);
    if (!inst) return;
    CkJob& job = inst->ck;
    std::string status;
    bool dirty, finished, success, keep, idle;
    int kFirst, kCount;
    {
        std::lock_guard<std::mutex> g(job.m);
        dirty = job.statusDirty; job.statusDirty = false;
        finished = job.finished; job.finished = false;
        success = job.success; keep = job.keepStart;
        status = job.status;
        kFirst = job.keyedFirst; kCount = job.keyedCount;
        idle = job.state == kCkIdle;
    }
    OfxParamSetHandle ps;
    gEffect->getParamSet(effect, &ps);
    if (dirty) ckSetParamStr(ps, "ckStatus", status);
    if (finished) {
        if (success) {
            const bool same = getInt(ps, "ckCount") > 0 && getInt(ps, "ckKeyedFirst") == kFirst;
            ckSetParamInt(ps, "ckKeyedFirst", kFirst);
            ckSetParamInt(ps, "ckCount", kCount);
            if (!(keep && same)) ckSetParamInt(ps, "ckKeyStart", kFirst);
        }
        ckSetParamInt(ps, "ckRefresh", getInt(ps, "ckRefresh") + 1);  // show the key (or the error) now
    }
    if (idle && !dirty && !finished) {
        KillTimer(nullptr, id);
        std::lock_guard<std::mutex> g(gCkTimersLock);
        gCkTimers.erase(id);
        std::lock_guard<std::mutex> g2(job.m);
        job.timer = 0;
    }
}

static void ckStartTimer(OfxImageEffectHandle effect, InstanceData* inst) {
    std::lock_guard<std::mutex> g(gCkTimersLock);
    if (inst->ck.timer) return;
    const UINT_PTR id = SetTimer(nullptr, 0, 400, ckTimerProc);
    if (!id) return;
    gCkTimers[id] = effect;
    std::lock_guard<std::mutex> g2(inst->ck.m);
    inst->ck.timer = id;
}

// destroyInstance: stop the timer, the job and its thread.
static void ckShutdown(OfxImageEffectHandle effect, InstanceData* inst) {
    {
        std::lock_guard<std::mutex> g(gCkTimersLock);
        for (auto it = gCkTimers.begin(); it != gCkTimers.end();) {
            if (it->second == effect) { KillTimer(nullptr, it->first); it = gCkTimers.erase(it); }
            else ++it;
        }
    }
    {
        std::lock_guard<std::mutex> g(inst->ck.m);
        inst->ck.cancel = true;
        if (inst->ck.proc) TerminateProcess(inst->ck.proc, 1);
    }
    if (inst->ck.worker.joinable()) inst->ck.worker.join();
}

// ---- files

// Uncompressed half-float OpenEXR with channels B, G, R (interleaved RGB rows top to bottom in `rgb`).
static bool ckWriteExrRgb(const std::wstring& path, const std::vector<float>& rgb, int w, int h) {
    std::string hdr;
    auto put = [&](const void* d, size_t n) { hdr.append(static_cast<const char*>(d), n); };
    auto i32 = [&](int32_t v) { put(&v, 4); };
    auto f32 = [&](float v) { put(&v, 4); };
    auto attr = [&](const char* name, const char* type, int32_t size) {
        hdr += name; hdr += '\0'; hdr += type; hdr += '\0'; i32(size);
    };
    attr("channels", "chlist", 3 * 18 + 1);
    for (const char* c : {"B", "G", "R"}) { hdr += c; hdr += '\0'; i32(1); hdr.append(4, '\0'); i32(1); i32(1); }
    hdr += '\0';
    attr("compression", "compression", 1); hdr += '\0';
    attr("dataWindow", "box2i", 16); i32(0); i32(0); i32(w - 1); i32(h - 1);
    attr("displayWindow", "box2i", 16); i32(0); i32(0); i32(w - 1); i32(h - 1);
    attr("lineOrder", "lineOrder", 1); hdr += '\0';
    attr("pixelAspectRatio", "float", 4); f32(1.f);
    attr("screenWindowCenter", "v2f", 8); f32(0.f); f32(0.f);
    attr("screenWindowWidth", "float", 4); f32(1.f);
    hdr += '\0';

    const size_t lineData = 3 * static_cast<size_t>(w) * 2;
    FILE* fp = _wfopen(path.c_str(), L"wb");
    if (!fp) return false;
    const uint8_t magic[8] = {0x76, 0x2f, 0x31, 0x01, 2, 0, 0, 0};
    bool ok = std::fwrite(magic, 1, 8, fp) == 8 && std::fwrite(hdr.data(), 1, hdr.size(), fp) == hdr.size();
    uint64_t off = 8 + hdr.size() + 8ull * h;
    for (int y = 0; ok && y < h; ++y, off += 8 + lineData) ok = std::fwrite(&off, 8, 1, fp) == 1;
    std::vector<uint8_t> line(8 + lineData);
    for (int y = 0; ok && y < h; ++y) {
        int32_t yy = y, sz = static_cast<int32_t>(lineData);
        std::memcpy(&line[0], &yy, 4);
        std::memcpy(&line[4], &sz, 4);
        for (int c = 0; c < 3; ++c) {
            const int src = 2 - c;  // B, G, R
            for (int x = 0; x < w; ++x) {
                const uint16_t hv = toHalf(rgb[(static_cast<size_t>(y) * w + x) * 3 + src]);
                std::memcpy(&line[8 + (static_cast<size_t>(c) * w + x) * 2], &hv, 2);
            }
        }
        ok = std::fwrite(line.data(), 1, line.size(), fp) == line.size();
    }
    ok = (std::fclose(fp) == 0) && ok;
    if (!ok) DeleteFileW(path.c_str());
    return ok;
}

static bool ckReadKey(const std::wstring& path, std::vector<float>& rgba, int& w, int& h) {
    FILE* fp = _wfopen(path.c_str(), L"rb");
    if (!fp) return false;
    char magic[4];
    int32_t wh[2] = {0, 0};
    bool ok = std::fread(magic, 1, 4, fp) == 4 && std::memcmp(magic, "CKH1", 4) == 0 && std::fread(wh, 4, 2, fp) == 2 &&
              wh[0] > 0 && wh[1] > 0 && wh[0] < 65536 && wh[1] < 65536;
    if (ok) {
        w = wh[0]; h = wh[1];
        std::vector<uint16_t> hv(static_cast<size_t>(w) * h * 4);
        ok = std::fread(hv.data(), 2, hv.size(), fp) == hv.size();
        if (ok) {
            rgba.resize(hv.size());
            for (size_t i = 0; i < hv.size(); ++i) rgba[i] = fromHalf(hv[i]);
        }
    }
    std::fclose(fp);
    return ok;
}

static void ckCleanDir(const std::string& path) {
    std::error_code ec;
    std::filesystem::remove_all(widen(path), ec);
    ensureFolder(path);
}

// ---- buttons (instanceChanged, UI thread)

static void ckRun(OfxImageEffectHandle effect, InstanceData* inst, OfxParamSetHandle ps) {
    CkJob& job = inst->ck;
    {
        std::lock_guard<std::mutex> g(job.m);
        if (job.state != kCkIdle) { showMessage(effect, "CorridorKey is already running for this node."); return; }
    }
    if (job.worker.joinable()) job.worker.join();  // the last job's thread has finished (state is idle)
    const CkPaths paths = ckFindBackend(getStr(ps, "ckBackend"));
    if (paths.backend.empty() || paths.python.empty()) {
        showMessage(effect, "CorridorKey 2.0 not found" +
                                std::string(paths.backend.empty() ? "." : " (no Python environment in " + paths.backend + ").") +
                                "\n\nInstall CorridorKey 2.0 (with its CorridorKey node for Nuke), or set the "
                                "CORRIDORKEY_BACKEND environment variable to the CorridorKey2.0 folder that contains infer.py.");
        return;
    }
    if (!clipConnected(effect, kOfxImageEffectSimpleSourceClipName)) {
        showMessage(effect, "Connect a plate (green/blue screen) to the Source input.");
        return;
    }
    const int first = getInt(ps, "ckFirst", 1), last = getInt(ps, "ckLast", 1);
    if (last < first) { showMessage(effect, "Frame range: Last is before First."); return; }
    const int hintMode = getInt(ps, "ckHintMode");
    if (hintMode && !clipConnected(effect, CLIP_CK_HINT)) {
        showMessage(effect, "Hint is on but nothing is connected to the CK Hint input.");
        return;
    }
    const std::string cache = ckNorm(getStr(ps, "ckCacheDir"));
    if (cache.empty()) {
        ckSetParamStr(ps, "ckStatus", "not run - set a cache folder first");
        showMessage(effect, kCkCacheRequired);
        return;
    }
    if (!ensureFolder(cache)) {
        ckSetParamStr(ps, "ckStatus", "not run - cache folder can't be created");
        showMessage(effect, "Can't create the cache folder:\n" + cache + "\n\nPick a folder on a drive that exists.");
        return;
    }
    for (const char* sub : {"plate", "hint", "out", "tmp"}) ckCleanDir(cache + "\\" + sub);
    ckSetParamInt(ps, "ckCount", 0);  // the old key is gone: show the plate until the new one is ready

    double fps = 24.0;
    {
        OfxImageClipHandle clip; OfxPropertySetHandle cp;
        if (gEffect->clipGetHandle(effect, kOfxImageEffectSimpleSourceClipName, &clip, &cp) == kOfxStatOK)
            gProp->propGetDouble(cp, kOfxImageEffectPropFrameRate, 0, &fps);
        if (!(fps > 0)) fps = 24.0;
    }
    const int lut = getInt(ps, "applyLut", kLutAuto);
    {
        std::lock_guard<std::mutex> g(job.m);
        job.first = first; job.last = last; job.next = first;
        job.hintMode = hintMode; job.hintChannel = getInt(ps, "ckHintChannel");
        double q = 0.95, d = 0.5;
        getParam(ps, "ckHintQuality", 0.0, &q);
        getParam(ps, "ckDespill", 0.0, &d);
        job.hintQuality = q; job.despill = d;
        job.lowVram = getInt(ps, "ckMemory"); job.window = getInt(ps, "ckWindow");
        job.fps = fps;
        job.linearIn = lut == kLutOn || (lut == kLutAuto && gHostIsLinear);
        job.cache = cache; job.backend = paths.backend; job.python = paths.python; job.ffmpeg = paths.ffmpeg;
        job.cancel = false; job.failed = false; job.success = false; job.finished = false; job.keepStart = false;
        job.canvas[0] = job.canvas[1] = job.canvas[2] = job.canvas[3] = 0;
        job.status = fmt("caching the plate (frames %d-%d) - keep the Viewer on this node", first, last);
        job.statusDirty = true;
        job.state = kCkArmed;
    }
    logLine(fmt("CorridorKey: Run, frames %d-%d, cache %s, backend %s", first, last, cache.c_str(), paths.backend.c_str()));
    ckStartTimer(effect, inst);
    ckSetParamInt(ps, "ckRefresh", getInt(ps, "ckRefresh") + 1);  // asks the host to render: the plate is cached there
}

static void ckCancel(OfxImageEffectHandle effect, InstanceData* inst) {
    CkJob& job = inst->ck;
    std::lock_guard<std::mutex> g(job.m);
    if (job.state == kCkIdle) { showMessage(effect, "No CorridorKey job is running for this node."); return; }
    job.cancel = true;
    if (job.proc) TerminateProcess(job.proc, 1);
    if (job.state == kCkArmed) {  // still caching the plate: stop here
        job.state = kCkIdle;
        job.status = "cancelled";
        job.statusDirty = true;
    }
}

static void ckReload(OfxImageEffectHandle effect, InstanceData* inst, OfxParamSetHandle ps) {
    CkJob& job = inst->ck;
    {
        std::lock_guard<std::mutex> g(job.m);
        if (job.state != kCkIdle) { showMessage(effect, "CorridorKey is still running for this node."); return; }
    }
    const std::string cache = ckNorm(getStr(ps, "ckCacheDir"));
    if (cache.empty()) { showMessage(effect, kCkCacheRequired); return; }
    const std::string info = ckReadText(cache + "\\ck_info.json");
    int first = getInt(ps, "ckKeyedFirst", 1);
    ckJsonInt(info, "first", first);
    const int exr = ckCountFiles(cache + "\\out\\plate_cutout_exr", L".exr");
    const int ckh = ckCountFiles(cache + "\\out\\ofx", L".ckh");
    if (exr == 0 && ckh == 0) {
        showMessage(effect, "No CorridorKey result in the cache folder yet. Press Run CorridorKey.");
        return;
    }
    std::string owner = ckJsonString(info, "node");
    if (!owner.empty() && owner != "AI MATTE")
        showMessage(effect, "Note: this cache was last keyed by " + owner + ". The key shown may not be this node's own key.");
    if (ckh == exr || exr == 0) {  // already read back
        const bool keep = getInt(ps, "ckCount") > 0 && getInt(ps, "ckKeyedFirst") == first;
        ckSetParamInt(ps, "ckKeyedFirst", first);
        ckSetParamInt(ps, "ckCount", ckh);
        if (!keep) ckSetParamInt(ps, "ckKeyStart", first);
        ckSetParamStr(ps, "ckStatus", fmt("keyed %d frames (%d-%d)", ckh, first, first + ckh - 1));
        ckSetParamInt(ps, "ckRefresh", getInt(ps, "ckRefresh") + 1);
        return;
    }
    const CkPaths paths = ckFindBackend(getStr(ps, "ckBackend"));
    if (paths.python.empty()) {
        showMessage(effect, "CorridorKey 2.0 not found: its Python reads the key back. Install CorridorKey 2.0, "
                            "or set the CORRIDORKEY_BACKEND environment variable to its folder.");
        return;
    }
    if (job.worker.joinable()) job.worker.join();
    {
        std::lock_guard<std::mutex> g(job.m);
        job.first = first; job.last = first + exr - 1;
        job.cache = cache; job.backend = paths.backend; job.python = paths.python; job.ffmpeg = paths.ffmpeg;
        job.cancel = false; job.failed = false; job.success = false; job.finished = false; job.keepStart = true;
        job.status = "reading the key back...";
        job.statusDirty = true;
        job.state = kCkRunning;
    }
    ckStartTimer(effect, inst);
    job.worker = std::thread(ckWorker, &job, true);
}

// ---- render

// After Run: writes the plate (and hint) frames to the Cache Folder, then starts CorridorKey. It runs inside a
// render, where the host hands out any frame of the inputs; a render the host stops continues where it stopped.
static std::string ckCacheStep(OfxImageEffectHandle effect, InstanceData* inst, const double rs[2]) {
    CkJob& job = inst->ck;
    int first, last, next, hintMode, hintChannel;
    bool linearIn;
    std::string cache;
    {
        std::lock_guard<std::mutex> g(job.m);
        if (job.state != kCkArmed) return "";
        first = job.first; last = job.last; next = job.next; hintMode = job.hintMode; hintChannel = job.hintChannel;
        linearIn = job.linearIn; cache = job.cache;
    }
    if (std::fabs(rs[0] - 1.0) > 1e-6 || std::fabs(rs[1] - 1.0) > 1e-6) {
        const std::string m = "waiting - CorridorKey caches the plate at full resolution: turn proxy off and set the Viewer to full resolution";
        ckSetStatus(job, m);
        return m;
    }
    const int n = last - first + 1;
    for (int f = next; f <= last; ++f) {
        {
            std::lock_guard<std::mutex> g(job.m);
            if (job.cancel || job.state != kCkArmed) return "cancelled";
        }
        if (hostAborted(effect)) return fmt("caching stopped at frame %d - it continues on the next render", f);
        ImageRef im;
        if (fetchImage(effect, kOfxImageEffectSimpleSourceClipName, f, im) != kOfxStatOK) {
            const std::string m = fmt("FAILED - could not read source frame %d", f);
            std::lock_guard<std::mutex> g(job.m);
            job.state = kCkIdle; job.failed = true; job.status = m; job.statusDirty = true;
            return m;
        }
        int cv[4];
        {
            std::lock_guard<std::mutex> g(job.m);
            if (job.canvas[2] <= job.canvas[0]) std::memcpy(job.canvas, im.bounds, sizeof cv);  // the first frame's size
            std::memcpy(cv, job.canvas, sizeof cv);
        }
        const int w = cv[2] - cv[0], h = cv[3] - cv[1];
        std::vector<float> rgb(static_cast<size_t>(w) * h * 3, 0.f);
        for (int r = 0; r < h; ++r) {
            const int y = cv[3] - 1 - r;
            if (y < im.bounds[1] || y >= im.bounds[3]) continue;
            const float* row = im.row(y);
            for (int x = std::max(cv[0], im.bounds[0]); x < std::min(cv[2], im.bounds[2]); ++x) {
                const float* p = row + static_cast<ptrdiff_t>(x - im.bounds[0]) * im.comps;
                float* d = &rgb[(static_cast<size_t>(r) * w + (x - cv[0])) * 3];
                for (int c = 0; c < 3; ++c) {
                    float v = p[c];
                    if (linearIn)  // scene linear -> the display-referred picture the model was trained on
                        v = v <= 0.f ? 0.f : (v <= 0.0031308f ? 12.92f * v : 1.055f * std::pow(v, 1.f / 2.4f) - 0.055f);
                    d[c] = v;
                }
            }
        }
        if (!ckWriteExrRgb(widen(cache + fmt("\\plate\\plate.%06d.exr", f)), rgb, w, h)) {
            const std::string m = "FAILED - could not write the plate to the cache folder";
            std::lock_guard<std::mutex> g(job.m);
            job.state = kCkIdle; job.failed = true; job.status = m; job.statusDirty = true;
            return m;
        }
        if (hintMode == 2 || (hintMode == 1 && f == first)) {
            ImageRef hm;
            std::fill(rgb.begin(), rgb.end(), 0.f);
            if (fetchImage(effect, CLIP_CK_HINT, f, hm, true) == kOfxStatOK) {
                const int ch = hm.comps == 1 ? 0 : (hintChannel == 0 && hm.comps == 4 ? 3 : 0);
                for (int r = 0; r < h; ++r) {
                    const int y = cv[3] - 1 - r;
                    if (y < hm.bounds[1] || y >= hm.bounds[3]) continue;
                    const float* row = hm.row(y);
                    for (int x = std::max(cv[0], hm.bounds[0]); x < std::min(cv[2], hm.bounds[2]); ++x) {
                        float v = row[static_cast<ptrdiff_t>(x - hm.bounds[0]) * hm.comps + ch];
                        v = v < 0.f ? 0.f : (v > 1.f ? 1.f : v);
                        float* d = &rgb[(static_cast<size_t>(r) * w + (x - cv[0])) * 3];
                        d[0] = d[1] = d[2] = v;
                    }
                }
            }
            ckWriteExrRgb(widen(cache + fmt("\\hint\\hint.%06d.exr", f)), rgb, w, h);
        }
        ckSetStatus(job, fmt("caching the plate %d/%d", f - first + 1, n));
        std::lock_guard<std::mutex> g(job.m);
        job.next = f + 1;
    }
    ckWriteText(cache + "\\ck_info.json",
                fmt("{\n \"first\": %d,\n \"last\": %d,\n \"colour\": 0,\n \"colour_role\": \"srgb\",\n"
                    " \"node\": \"AI MATTE\",\n \"script\": \"\"\n}", first, last));
    if (job.worker.joinable()) job.worker.join();
    {
        std::lock_guard<std::mutex> g(job.m);
        if (job.cancel || job.state != kCkArmed) return "cancelled";
        job.state = kCkRunning;
    }
    job.worker = std::thread(ckWorker, &job, false);
    return "";
}

// Use CorridorKey on: the key for frame t from the Cache Folder, like the CorridorKey node's output.
static OfxStatus ckWriteOutput(OfxImageEffectHandle effect, InstanceData* inst, OfxParamSetHandle ps, OfxTime t,
                               const int rw[4], const ImageRef& src, const ImageRef& dst, bool linearIn,
                               const std::string& cacheMsg) {
    CkJob& job = inst->ck;
    const int count = getInt(ps, "ckCount"), keyStart = getInt(ps, "ckKeyStart", 1), mode = getInt(ps, "ckOutput");
    double cb = 0.0, cw = 1.0;
    getParam(ps, "ckClipBlack", t, &cb);
    getParam(ps, "ckClipWhite", t, &cw);
    const std::string cache = ckNorm(getStr(ps, "ckCacheDir"));
    const bool ready = count > 0 && !cache.empty();
    const int idx = static_cast<int>(std::lround(t)) - keyStart;

    const std::vector<float>* key = nullptr;
    int kw = 0, kh = 0;
    if (ready && idx >= 0 && idx < count) {
        const std::wstring path = widen(cache + fmt("\\out\\ofx\\cutout_%06d.ckh", idx));
        const int refresh = getInt(ps, "ckRefresh");
        std::lock_guard<std::mutex> g(job.readLock);
        if (job.readPath != path || job.readRefresh != refresh || job.readRgba.empty()) {
            job.readPath.clear();
            if (ckReadKey(path, job.readRgba, job.readW, job.readH)) { job.readPath = path; job.readRefresh = refresh; }
            else job.readRgba.clear();
        }
        if (!job.readRgba.empty()) { key = &job.readRgba; kw = job.readW; kh = job.readH; }
    }

    // Messages: progress while it runs, an error if it failed.
    {
        int state;
        bool failed;
        std::string status;
        {
            std::lock_guard<std::mutex> g(job.m);
            state = job.state; failed = job.failed; status = job.status;
        }
        if (!cacheMsg.empty()) setWarning(effect, "CorridorKey: " + cacheMsg);
        else if (state == kCkArmed || state == kCkRunning)
            setWarning(effect, "CorridorKey is keying in the background (" + status + "). The key shows here when it is done.");
        else if (failed) setWarning(effect, "CorridorKey " + status);
        else if (ready && idx >= 0 && idx < count && !key)
            setWarning(effect, "CorridorKey: key frame " + std::to_string(idx) + " not found in the cache folder - press Reload Result.");
        else clearError(effect);
    }

    const int x1 = src.bounds[0], y1 = src.bounds[1], x2 = src.bounds[2], y2 = src.bounds[3];
    const int W = x2 - x1, H = y2 - y1;
    const float b = static_cast<float>(cb), scale = static_cast<float>(1.0 / std::max(1e-6, cw - cb));
    auto toDisplay = [](float v) {
        return v <= 0.f ? v : (v <= 0.0031308f ? 12.92f * v : 1.055f * std::pow(v, 1.f / 2.4f) - 0.055f);
    };
    for (int y = rw[1]; y < rw[3]; ++y) {
        if (y < dst.bounds[1] || y >= dst.bounds[3]) continue;
        float* d = dst.row(y);
        const bool srcRow = y >= y1 && y < y2;
        const float* s = srcRow ? src.row(y) : nullptr;
        for (int x = rw[0]; x < rw[2]; ++x) {
            if (x < dst.bounds[0] || x >= dst.bounds[2]) continue;
            float* o = d + static_cast<ptrdiff_t>(x - dst.bounds[0]) * 4;
            if (!srcRow || x < x1 || x >= x2) { o[0] = o[1] = o[2] = o[3] = 0.f; continue; }
            const float* p = s + static_cast<ptrdiff_t>(x - x1) * 4;
            if (!ready) { o[0] = p[0]; o[1] = p[1]; o[2] = p[2]; o[3] = p[3]; continue; }  // not keyed yet: the plate
            float k[4] = {0.f, 0.f, 0.f, 0.f};  // outside the keyed frames: black, like the CorridorKey node
            if (key) {
                const int kx = std::min(kw - 1, std::max(0, static_cast<int>((x - x1 + 0.5) * kw / W)));
                const int ky = std::min(kh - 1, std::max(0, static_cast<int>((y2 - 1 - y + 0.5) * kh / H)));
                const float* q = &(*key)[(static_cast<size_t>(ky) * kw + kx) * 4];
                k[0] = q[0]; k[1] = q[1]; k[2] = q[2]; k[3] = q[3];
                if (!linearIn) for (int c = 0; c < 3; ++c) k[c] = toDisplay(k[c]);  // display-referred host
            }
            float a = (k[3] - b) * scale;  // Clip Black / Clip White
            a = a < 0.f ? 0.f : (a > 1.f ? 1.f : a);
            switch (mode) {
                case 1:  o[0] = k[0]; o[1] = k[1]; o[2] = k[2]; o[3] = a; break;            // straight FG
                case 2:  o[0] = o[1] = o[2] = o[3] = a; break;                               // matte only
                case 3:  o[0] = p[0]; o[1] = p[1]; o[2] = p[2]; o[3] = a; break;            // plate + alpha
                default: o[0] = k[0] * a; o[1] = k[1] * a; o[2] = k[2] * a; o[3] = a; break;  // premultiplied FG
            }
        }
    }
    return kOfxStatOK;
}
