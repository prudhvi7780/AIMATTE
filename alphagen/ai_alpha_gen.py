"""AI ALPHA GEN for Nuke.

Creates an "AI ALPHA GEN" group node. Press "Generate Alpha": the plate is rendered to a cache folder,
the LTX-2.5 Alpha-Gen IC-LoRA runs in the background through a headless ComfyUI (the user's own
ComfyUI install with ComfyUI-LTXVideo and the LTX-2.5 models), and the matte is read back into the node.

The model needs no prompt and no mask: it decides on its own what the foreground is. It works on
whole clips (windows of up to 145 frames, at most 1920x1088); longer shots are cut into overlapping
windows and cross-faded.

LTX-2.5 and the Alpha-Gen IC-LoRA are by Lightricks, under the LTX-2.x Community License.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

import nuke

__version__ = "1.0.0"

PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(PLUGIN_DIR, "ai_alpha_gen_config.json")
ENGINE = os.path.join(PLUGIN_DIR, "alphagen_engine.py")
PORT = 8199

QUALITY = ["1024 (fast)", "1536", "1920 (most detail)"]
QUALITY_PX = [1024, 1536, 1920]
AUTO_WINDOW = [81, 41, 41]   # frames per window that fit a 24 GB GPU at each quality (tested on an RTX 4090)
OUTPUTS = ["plate + alpha", "premultiplied", "matte only"]
MODEL_COLOURS = ["viewer look (recommended)", "sRGB texture (no tone map)"]
MODEL_ROLES = ["color_picking", "matte_paint"]
MATTE_FILE = "[value parent.cache_dir]/out/matte.######.png"

HELP_HTML = """<b>AI ALPHA GEN - how to use</b><br><br>
Makes an alpha matte for a whole shot with the LTX-2.5 Alpha-Gen model.<br>
No prompt and no mask: the model decides what the foreground is (people, hair,<br>
smoke, glass...). To choose ONE object, use AI MATTE instead.<br><br>
<b>1. Plate</b> - connect your plate to the input.<br><br>
<b>2. Cache folder</b> - where the plate frames and the matte are saved.<br>
One folder per node. <b>Required</b>.<br><br>
<b>3. Frame range</b> - <i>from input</i> or the Viewer's <i>in/out</i>, then<br>
press <b>Generate Alpha</b> and watch the progress bar.<br>
The first run loads about 65 GB of models from disk (a few minutes).<br><br>
<b>4. Quality</b> - the size the model works at. On an RTX 4090, 74 frames take<br>
about 3 min at 1024, 6 min at 1536 and 7 min at 1920 (with model loading).<br>
<i>window</i>: frames the model sees at once (0 = automatic: 81 at 1024, 41 at<br>
1536 / 1920). Longer shots are cut into windows that overlap by <i>overlap</i><br>
frames and are blended, with no jump at the joins.<br><br>
<b>5. Output</b> - changes instantly, no re-run: plate + alpha, premultiplied,<br>
or matte only. <i>clip black / white</i> clean the matte live.<br><br>
Needs ComfyUI with ComfyUI-LTXVideo and the LTX-2.5 files (distilled transformer,<br>
Gemma 4 12B text encoder, video + audio VAE) and<br>
ltx-2.5-22b-ic-lora-alpha-gen-0.9.safetensors in models/loras.<br>
Set the ComfyUI folder with Nodes &gt; CorridorKey &gt; AI ALPHA GEN: set ComfyUI folder.<br><br>
LTX-2.5 and Alpha-Gen are by Lightricks (LTX-2.x Community License)."""

CACHE_REQUIRED_MSG = ("Set a cache folder first.\n\n"
                      "AI ALPHA GEN saves the plate frames and the matte there: click the folder icon next to "
                      "'cache folder' (or type a path), then press Generate Alpha again.\n\n"
                      "Use one folder per node.")

_jobs: dict = {}


# --------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------

def _config() -> dict:
    try:
        with open(CONFIG_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def comfy_root() -> str:
    """ComfyUI install folder: the one holding python_embeded and ComfyUI (Easy-Install / portable)."""
    for c in (os.environ.get("AI_ALPHA_GEN_COMFYUI", ""), _config().get("comfyui", "")):
        if c and os.path.isfile(os.path.join(c, "ComfyUI", "main.py")):
            return os.path.normpath(c)
    return ""


def comfy_python() -> str:
    root = comfy_root()
    return os.path.join(root, "python_embeded", "python.exe") if root else ""


def choose_comfyui():
    path = nuke.getFilename("ComfyUI folder (the one with python_embeded and ComfyUI inside)", " ", type="open")
    if not path:
        return
    path = path.rstrip("/\\")
    if not os.path.isfile(os.path.join(path, "ComfyUI", "main.py")):
        nuke.message("That folder has no ComfyUI\\main.py inside.\n\nPick the folder that holds both "
                     "'python_embeded' and 'ComfyUI'.")
        return
    cfg = _config()
    cfg["comfyui"] = os.path.normpath(path).replace("\\", "/")
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1)
    nuke.message("AI ALPHA GEN will use:\n" + cfg["comfyui"])


def _comfy_call(path, data=None):
    body = None if data is None else json.dumps(data).encode()
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=5) as f:
        return f.read()


def free_gpu():
    """Unload the LTX models from GPU memory (the headless ComfyUI keeps running)."""
    try:
        _comfy_call("/free", {"unload_models": True, "free_memory": True})
        nuke.message("AI ALPHA GEN: models unloaded from GPU memory.")
    except Exception:
        nuke.message("AI ALPHA GEN's ComfyUI is not running - nothing to unload.")


def stop_engine():
    """Stop the headless ComfyUI that AI ALPHA GEN started (only the one on its own port)."""
    if sys.platform != "win32":
        return
    ps = ("Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and "
          "$_.CommandLine -like '*ComfyUI*main.py*--port " + str(PORT) + "*' } | "
          "ForEach-Object { Stop-Process -Id $_.ProcessId -Force; $_.ProcessId }")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.strip()
    nuke.message("AI ALPHA GEN: ComfyUI stopped." if out else "AI ALPHA GEN's ComfyUI was not running.")


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_") or "untitled"


def _cache_dir(node) -> str:
    return (node["cache_dir"].evaluate() or "").strip().replace("\\", "/").rstrip("/")


def _inner(node, name):
    return nuke.toNode(f"{node.fullName()}.{name}")


def _status(node, text: str):
    try:
        node["status"].setValue(text)
    except Exception:
        pass


def _norm(path: str) -> str:
    return os.path.normcase(os.path.normpath(path.strip().rstrip("/\\"))) if path else ""


def _cache_sharers(node, cache):
    me = _norm(cache)
    return [n for n in nuke.allNodes(recurseGroups=True)
            if n is not node and n.knob("ag_first") is not None and n.knob("cache_dir") is not None
            and _cache_dir(n) and _norm(_cache_dir(n)) == me]


def _clean_dir(path: str):
    if os.path.isdir(path):
        shutil.rmtree(path, ignore_errors=True)
    os.makedirs(path, exist_ok=True)


def _result_info(node, cache):
    """(first frame, frame count) of the matte on disk."""
    first = int(node["ag_first"].value())
    if not cache:
        return first, 0
    out = os.path.join(cache, "out")
    count = len([f for f in os.listdir(out) if f.lower().endswith(".png")]) if os.path.isdir(out) else 0
    try:
        with open(os.path.join(cache, "ag_info.json"), encoding="utf-8") as f:
            first = int(json.load(f)["first"])
    except Exception:
        pass
    return first, count


def _knob(group, knob):
    group.addKnob(knob)
    return knob


# --------------------------------------------------------------------------
# node creation
# --------------------------------------------------------------------------

def create():
    """Create an AI ALPHA GEN node (where you last clicked, or under the selected node and connected)."""
    try:
        upstream = nuke.selectedNode()
    except ValueError:
        upstream = None
    downstream = []
    if upstream is not None:
        downstream = [(d, i) for d in upstream.dependent(nuke.INPUTS | nuke.HIDDEN_INPUTS, forceEvaluate=False)
                      for i in range(d.inputs()) if d.input(i) is upstream]
    g = nuke.createNode("Group", inpanel=False)
    g.setName("AI_ALPHA_GEN1", uncollide=True)
    g["tile_color"].setValue(0x7A3FB0FF)
    g["note_font"].setValue("Bold")

    _knob(g, nuke.Tab_Knob("aialphagen", "AI ALPHA GEN"))
    _knob(g, nuke.Text_Knob("about", "", "<b>AI ALPHA GEN</b> &nbsp; LTX-2.5 Alpha-Gen: whole-shot alpha, no prompt"))
    k = _knob(g, nuke.File_Knob("cache_dir", "cache folder"))
    k.setTooltip("Where the plate frames and the matte are stored - one folder per node. Required.")
    _knob(g, nuke.PyScript_Knob("open_cache", "open", "import ai_alpha_gen; ai_alpha_gen.open_cache(nuke.thisNode())"))
    k = _knob(g, nuke.PyScript_Knob("generate", "  Generate Alpha  ",
                                    "import ai_alpha_gen; ai_alpha_gen.run(nuke.thisNode())"))
    k.setFlag(nuke.STARTLINE)
    _knob(g, nuke.PyScript_Knob("cancel_job", "Cancel", "import ai_alpha_gen; ai_alpha_gen.cancel(nuke.thisNode())"))
    _knob(g, nuke.PyScript_Knob("reload_result", "Reload result",
                                "import ai_alpha_gen; ai_alpha_gen.reload(nuke.thisNode())"))
    k = _knob(g, nuke.Text_Knob("status", "status", "no matte yet - set a cache folder, then press Generate Alpha"))
    k.setFlag(nuke.STARTLINE)

    _knob(g, nuke.Text_Knob("div_range", "frame range"))
    k = _knob(g, nuke.Int_Knob("range_first", "first"))
    k.setValue(int(nuke.root()["first_frame"].value()))
    k = _knob(g, nuke.Int_Knob("range_last", "last"))
    k.setValue(int(nuke.root()["last_frame"].value()))
    k.clearFlag(nuke.STARTLINE)
    _knob(g, nuke.PyScript_Knob("range_from_input", "from input",
                                "import ai_alpha_gen; ai_alpha_gen.range_from_input(nuke.thisNode())"))
    k = _knob(g, nuke.PyScript_Knob("range_from_viewer", "in/out",
                                    "import ai_alpha_gen; ai_alpha_gen.range_from_viewer(nuke.thisNode())"))
    k.setTooltip("Use the in/out points set in the Viewer timeline.")

    _knob(g, nuke.Text_Knob("div_model", "model"))
    k = _knob(g, nuke.Enumeration_Knob("quality", "quality", QUALITY))
    k.setTooltip("Long side of the picture the model works at (the matte is scaled back to the plate). "
                 "1920 = the model's full size: most detail, slowest.")
    k = _knob(g, nuke.Int_Knob("win_frames", "window"))
    k.setValue(0)
    k.setTooltip("Frames the model sees at once (8n+1, max 145). 0 = automatic: 81 at 1024, 41 at 1536 and "
                 "1920 (what fits a 24 GB GPU). More frames = steadier matte but much more memory and time.")
    k = _knob(g, nuke.Int_Knob("overlap", "overlap"))
    k.setValue(16)
    k.clearFlag(nuke.STARTLINE)
    k.setTooltip("Frames shared by neighbouring windows; blended so there is no jump.")
    k = _knob(g, nuke.Int_Knob("seed", "seed"))
    k.setValue(1234)
    k = _knob(g, nuke.Enumeration_Knob("model_colour", "model colour", MODEL_COLOURS))
    k.setTooltip("What the model sees. 'viewer look' = your plate through the OCIO color_picking role "
                 "(the display look the model was trained on).")
    k = _knob(g, nuke.Boolean_Knob("keep_loaded", "keep models in GPU memory"))
    k.setFlag(nuke.STARTLINE)
    k.setTooltip("Off (default): the models leave the GPU when the matte is done, so Nuke and AI MATTE get it "
                 "back. On: the next Generate starts faster.")

    _knob(g, nuke.Text_Knob("div_out", "output"))
    _knob(g, nuke.Enumeration_Knob("output", "output", OUTPUTS))
    k = _knob(g, nuke.Int_Knob("matte_start", "matte starts at"))
    k.setValue(1)
    k.setTooltip("Nuke frame where the first matte frame is shown. Set after every run.")
    k = _knob(g, nuke.Double_Knob("clip_black", "clip black"))
    k.setRange(0, 0.5)
    k.setTooltip("Live: alpha below this becomes 0.")
    k = _knob(g, nuke.Double_Knob("clip_white", "clip white"))
    k.setRange(0.5, 1)
    k.setValue(1.0)
    k.setTooltip("Live: alpha above this becomes 1.")

    for name, val in (("ag_first", 1), ("ag_count", 0), ("ag_ready", 0), ("ag_rendering", 0)):
        k = _knob(g, nuke.Int_Knob(name, name))
        k.setValue(val)
        k.setFlag(nuke.INVISIBLE)

    _knob(g, nuke.Tab_Knob("howto", "How to use"))
    _knob(g, nuke.Text_Knob("help_text", "", HELP_HTML))
    g["knobChanged"].setValue("import ai_alpha_gen; ai_alpha_gen.knob_changed(nuke.thisNode(), nuke.thisKnob())")

    with g:
        plate = nuke.nodes.Input(name="Plate", number=0, xpos=0, ypos=-400)

        # plate cache: working space -> display-referred (what the model expects), written raw
        to_model = nuke.nodes.OCIOColorSpace(name="To_model", inputs=[plate], xpos=200, ypos=-340)
        to_model["in_colorspace"].setValue("scene_linear")
        to_model["out_colorspace"].setValue(MODEL_ROLES[0])
        crop = nuke.nodes.Crop(name="Crop_plate", inputs=[to_model], xpos=200, ypos=-300, reformat=False, crop=True)
        crop["box"].setExpression("input.width", 2)
        crop["box"].setExpression("input.height", 3)
        wp = nuke.nodes.Write(name="Write_plate", inputs=[crop], xpos=200, ypos=-240)
        wp["file_type"].setValue("png")          # display-referred plate: 16-bit PNG keeps it exactly
        wp["channels"].setValue("rgb")
        wp["raw"].setValue(True)
        wp["datatype"].setValue("16 bit")
        wp["create_directories"].setValue(True)
        wp["file"].setValue("[value parent.cache_dir]/plate/plate.%06d.png")
        wp["disable"].setExpression("!parent.ag_rendering")

        # matte: grey 16-bit PNG from the engine (matte in r/g/b), numbered from 0
        rd = nuke.nodes.Read(name="Read_matte", xpos=-200, ypos=-300)
        rd["file"].setValue("")
        rd["raw"].setValue(True)
        rd["first"].setExpression("0")
        rd["last"].setExpression("max(0, parent.ag_count - 1)")
        rd["origfirst"].setExpression("0")
        rd["origlast"].setExpression("max(0, parent.ag_count - 1)")
        rd["frame_mode"].setValue("start at")
        rd["frame"].setValue("1")
        rd["before"].setValue("black")
        rd["after"].setValue("black")
        rd["on_error"].setValue("black")
        rd["disable"].setExpression("!parent.ag_ready")
        rd_ch = nuke.nodes.AddChannels(name="AddChannels_matte", inputs=[rd], channels="rgba", xpos=-200, ypos=-270)
        to_a = nuke.nodes.Shuffle2(name="Red_to_alpha", inputs=[rd_ch], xpos=-200, ypos=-240)
        to_a["mappings"].setValue([("rgba.red", "rgba.red"), ("rgba.red", "rgba.green"),
                                   ("rgba.red", "rgba.blue"), ("rgba.red", "rgba.alpha")])
        clip = nuke.nodes.Grade(name="Clip_matte", inputs=[to_a], xpos=-200, ypos=-210)
        clip["channels"].setValue("alpha")
        clip["blackpoint"].setExpression("parent.clip_black")
        clip["whitepoint"].setExpression("parent.clip_white")
        clip["black_clamp"].setValue(True)
        clip["white_clamp"].setValue(True)

        plate_ch = nuke.nodes.AddChannels(name="AddChannels_plate", inputs=[plate], channels="rgba", xpos=0, ypos=-210)
        plate_a = nuke.nodes.Copy(name="Plate_alpha", inputs=[plate_ch, clip], xpos=0, ypos=-150)
        plate_a["from0"].setValue("rgba.alpha")
        plate_a["to0"].setValue("rgba.alpha")
        premult = nuke.nodes.Premult(name="Premult", inputs=[plate_a], xpos=100, ypos=-110)
        matte = nuke.nodes.Expression(name="Matte_only", inputs=[clip], xpos=-200, ypos=-150)
        matte["channel0"].setValue("rgb")
        matte["expr0"].setValue("a")

        sw_out = nuke.nodes.Switch(name="Switch_output", inputs=[plate_a, premult, matte], xpos=0, ypos=-60)
        sw_out["which"].setExpression("parent.output")
        sw_ready = nuke.nodes.Switch(name="Switch_ready", inputs=[plate, sw_out], xpos=0, ypos=0)
        sw_ready["which"].setExpression("parent.ag_ready")
        nuke.nodes.Output(name="Output1", inputs=[sw_ready], xpos=0, ypos=100)

    if upstream is not None and g.input(0) is None and upstream is not g:
        g.setInput(0, upstream)
    for d, i in downstream:
        if d is not g and d.input(i) is upstream:
            d.setInput(i, g)
    g.setSelected(True)
    if nuke.GUI:
        g.showControlPanel()
    return g


# --------------------------------------------------------------------------
# buttons
# --------------------------------------------------------------------------

def range_from_input(node):
    src = node.input(0)
    if src is None:
        nuke.message("Connect a plate to the AI ALPHA GEN node first.")
        return
    node["range_first"].setValue(int(src.firstFrame()))
    node["range_last"].setValue(int(src.lastFrame()))


def range_from_viewer(node):
    viewer = nuke.activeViewer()
    vn = viewer.node() if viewer is not None else None
    if vn is None:
        nuke.message("Open a Viewer and set its in/out points first.")
        return
    try:
        rng = vn.playbackRange()
        first, last = int(rng.first()), int(rng.last())
    except Exception:
        first, last = int(nuke.root()["first_frame"].value()), int(nuke.root()["last_frame"].value())
    node["range_first"].setValue(first)
    node["range_last"].setValue(last)


def open_cache(node):
    path = _cache_dir(node)
    if not path:
        nuke.message(CACHE_REQUIRED_MSG)
        return
    os.makedirs(path, exist_ok=True)
    if sys.platform == "win32":
        os.startfile(os.path.normpath(path))
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", path])


def _point_read(node, first, count):
    node["ag_first"].setValue(first)
    node["ag_count"].setValue(count)
    node["ag_ready"].setValue(1)
    node["matte_start"].setValue(int(first))
    _apply_start(node)
    rd = _inner(node, "Read_matte")
    if rd is not None:
        rd["file"].setValue(MATTE_FILE)
        rd["reload"].execute()


def _apply_start(node):
    rd = _inner(node, "Read_matte")
    if rd is not None:
        rd["frame"].setValue(str(int(node["matte_start"].value())))


def knob_changed(node, knob):
    if knob is not None and knob.name() == "matte_start":
        _apply_start(node)


def reload(node):
    cache = _cache_dir(node)
    if not cache:
        nuke.message(CACHE_REQUIRED_MSG)
        return
    first, count = _result_info(node, cache)
    if count == 0:
        nuke.message("No matte in the cache folder yet. Press Generate Alpha.")
        return
    _point_read(node, first, count)
    _status(node, f"matte: {count} frames ({first}-{first + count - 1})")


def cancel(node):
    job = _jobs.get(node.fullName())
    if job is None or not job.running:
        nuke.message("AI ALPHA GEN is not running for this node.")
        return
    job.cancel()


def run(node):
    job = _jobs.get(node.fullName())
    if job is not None and job.running:
        nuke.message("AI ALPHA GEN is already running for this node.")
        return
    if any(j.running for j in _jobs.values()):
        nuke.message("Another AI ALPHA GEN node is generating. Wait for it to finish (one at a time on the GPU).")
        return
    prepared = prepare(node)
    if prepared is None:
        return
    cmd, cache, first, n_frames = prepared
    job = _Job(node, cmd, cache, first, n_frames)
    _jobs[node.fullName()] = job
    job.start()


def prepare(node):
    """Render the plate cache and return (cmd, cache, first, n_frames), or None."""
    py = comfy_python()
    if not py or not os.path.isfile(py):
        nuke.message("ComfyUI not found.\n\nAI ALPHA GEN runs the LTX-2.5 model through your ComfyUI install. "
                     "Use Nodes > CorridorKey > AI ALPHA GEN: set ComfyUI folder... and pick the folder that holds "
                     "'python_embeded' and 'ComfyUI'.")
        return None
    if node.input(0) is None:
        nuke.message("Connect a plate to the AI ALPHA GEN node.")
        return None
    first = int(node["range_first"].value())
    last = int(node["range_last"].value())
    if last < first:
        nuke.message("Frame range: last is before first.")
        return None
    cache = _cache_dir(node)
    if not cache:
        _status(node, "not run - set a cache folder first")
        nuke.message(CACHE_REQUIRED_MSG)
        return None
    try:
        os.makedirs(cache, exist_ok=True)
    except OSError as exc:
        nuke.message(f"Can't create the cache folder:\n{cache}\n\n{exc}")
        return None
    sharers = _cache_sharers(node, cache)
    if sharers:
        names = ", ".join(n.name() for n in sharers)
        own = f"{cache.rstrip('/')}/{_safe_name(node.name())}"
        if not nuke.ask(f"{names} uses the same cache folder:\n{cache}\n\n"
                        f"Use a separate folder for {node.name()} instead?\n{own}"):
            _status(node, "not run - cache folder is shared with " + names)
            return None
        node["cache_dir"].setValue(own)
        cache = own

    node["ag_ready"].setValue(0)
    rd = _inner(node, "Read_matte")
    if rd is not None:
        rd["file"].setValue("")
    for sub in ("plate", "out", "tmp"):
        _clean_dir(os.path.join(cache, sub))
    colour = int(node["model_colour"].getValue())
    _inner(node, "To_model")["out_colorspace"].setValue(MODEL_ROLES[colour])

    _status(node, "rendering plate to cache...")
    node["ag_rendering"].setValue(1)
    proxy_was_on = bool(nuke.root()["proxy"].value())
    if proxy_was_on:
        nuke.root()["proxy"].setValue(False)
    try:
        nuke.execute(_inner(node, "Write_plate"), first, last, 1)
    except RuntimeError as exc:
        _status(node, f"render failed / cancelled: {exc}")
        return None
    finally:
        node["ag_rendering"].setValue(0)
        if proxy_was_on:
            nuke.root()["proxy"].setValue(True)

    with open(os.path.join(cache, "ag_info.json"), "w", encoding="utf-8") as f:
        json.dump({"first": first, "last": last, "node": node.fullName(), "script": nuke.root().name(),
                   "quality": QUALITY_PX[int(node["quality"].getValue())]}, f, indent=1)
    cmd = [py, "-I", "-u", ENGINE,
           "--input", os.path.join(cache, "plate"),
           "--output", os.path.join(cache, "out"),
           "--tmp", os.path.join(cache, "tmp"),
           "--comfy-root", comfy_root(),
           "--port", str(PORT),
           "--res", str(QUALITY_PX[int(node["quality"].getValue())]),
           "--window", str(int(node["win_frames"].value()) or AUTO_WINDOW[int(node["quality"].getValue())]),
           "--overlap", str(int(node["overlap"].value())),
           "--fps", str(nuke.root()["fps"].value()),
           "--seed", str(int(node["seed"].value()))]
    if node["keep_loaded"].value():
        cmd.append("--keep-loaded")
    return cmd, cache, first, last - first + 1


def _env():
    env = dict(os.environ)
    for var in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONUSERBASE", "CUDA_PATH", "CUDA_HOME"):
        env.pop(var, None)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["OPENCV_IO_ENABLE_OPENEXR"] = "1"
    return env


# --------------------------------------------------------------------------
# background job
# --------------------------------------------------------------------------

class _Job:
    def __init__(self, node, cmd, cache, first, n_frames):
        self.node_name = node.fullName()
        self.cmd = cmd
        self.cache = cache
        self.first = first
        self.n_frames = n_frames
        self.proc = None
        self.running = False
        self.cancelled = False
        self.log_path = os.path.join(cache, "ai_alpha_gen_log.txt")

    def _node(self):
        return nuke.toNode(self.node_name)

    def _set_status(self, text):
        def apply(t):
            n = self._node()
            if n is not None:
                _status(n, t)
        nuke.executeInMainThread(apply, (text,))

    def start(self):
        self.proc = subprocess.Popen(
            self.cmd, cwd=PLUGIN_DIR, env=_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.running = True
        self._set_status("AI ALPHA GEN: starting...")
        threading.Thread(target=self._watch, daemon=True).start()

    def cancel(self):
        self.cancelled = True
        try:
            _comfy_call("/interrupt", {})          # stop the window ComfyUI is working on
        except Exception:
            pass
        if self.proc and self.proc.poll() is None:
            self.proc.kill()

    def _watch(self):
        task = nuke.ProgressTask(f"AI ALPHA GEN  {self.node_name}")
        tail, lines_q = [], []
        n_win, cur_win, frames_done = 1, 0, 0

        def reader():
            for line in self.proc.stdout:
                lines_q.append(line)
        rt = threading.Thread(target=reader, daemon=True)
        rt.start()
        task.setMessage("loading the LTX-2.5 models...")
        with open(self.log_path, "w", encoding="utf-8") as log:
            log.write(" ".join(f'"{c}"' if " " in c else c for c in self.cmd) + "\n\n")
            while True:
                if task.isCancelled() and not self.cancelled:
                    self.cancel()
                while lines_q:
                    line = lines_q.pop(0)
                    log.write(line)
                    log.flush()
                    s = line.strip()
                    if s:
                        tail = (tail + [s])[-25:]
                    m = re.search(r"window (\d+)/(\d+)", s)
                    if m:
                        cur_win, n_win = int(m.group(1)), int(m.group(2))
                        task.setMessage(f"window {cur_win}/{n_win}")
                        self._set_status(f"AI ALPHA GEN: window {cur_win}/{n_win}")
                    m = re.search(r"frames (\d+)/(\d+)", s)
                    if m:
                        frames_done = int(m.group(1))
                    if s.startswith("starting ComfyUI"):
                        task.setMessage("starting ComfyUI...")
                        self._set_status("AI ALPHA GEN: starting ComfyUI...")
                pct = 3 + 95 * (max(0, cur_win - 1) + (0.5 if cur_win else 0)) / max(1, n_win)
                pct = max(pct, 3 + 95 * frames_done / max(1, self.n_frames))
                task.setProgress(int(min(99, pct)))
                if self.proc.poll() is not None and not rt.is_alive() and not lines_q:
                    break
                time.sleep(0.25)
        code = self.proc.returncode
        self.running = False
        del task
        out_dir = os.path.join(self.cache, "out")
        done = len([f for f in os.listdir(out_dir) if f.endswith(".png")]) if os.path.isdir(out_dir) else 0
        if self.cancelled:
            self._set_status("cancelled")
            return
        if code != 0 or done == 0:
            err = next((t for t in reversed(tail) if t.startswith("ERROR")), "\n".join(tail[-10:]))
            self._set_status(f"FAILED - see ai_alpha_gen_log.txt in the cache folder")
            nuke.executeInMainThread(nuke.message, (f"AI ALPHA GEN failed.\n\n{err}\n\nLog: {self.log_path}",))
            return

        def finish(count, first):
            n = self._node()
            if n is None:
                return
            _point_read(n, first, count)
            _status(n, f"matte: {count} frames ({first}-{first + count - 1})")
        nuke.executeInMainThread(finish, (done, self.first))
