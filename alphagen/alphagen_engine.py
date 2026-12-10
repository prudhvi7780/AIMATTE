"""AI ALPHA GEN engine: LTX-2.5 Alpha-Gen IC-LoRA, run by the Nuke node for one job, then it exits.

No ComfyUI server, window or port: this process loads ComfyUI's code from the user's ComfyUI install
as a library (only ComfyUI-LTXVideo among the custom nodes), runs the official LTX-2.5 V2V IC-LoRA
graph with ComfyUI's own executor, and quits. Nothing keeps running when the matte is done.

Low GPU memory:
- the 22B transformer is kept in fp8 (half of bf16);
- the prompt is always empty, so the Gemma 12B text encoder runs once ever: its output is saved next to
  this file and every later job skips the 25 GB encoder;
- ComfyUI may use only --vram-gb of GPU memory; the rest of the weights stream from system RAM.

Run with ComfyUI's own Python (python_embeded). Reads the plate frames the node cached (display-referred
16-bit PNG), cuts the shot into overlapping windows (8n+1 frames), cross-fades the overlaps, writes one
16-bit matte PNG per frame. Progress lines for the node: "window i/n", "step s/8", "frames done/total".
"""
import argparse
import asyncio
import glob
import os
import sys
import time

import cv2
import numpy as np

SIGMAS = "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"
TRANSFORMER = "ltx-2.5-22b-distilled-transformer-bf16.safetensors"
TEXT_ENCODER = "gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"
VIDEO_VAE = "ltx-2.5-video-vae-bf16.safetensors"
AUDIO_VAE = "ltx-2.5-audio-vae-bf16.safetensors"
LORA_FILE = "ltx-2.5-22b-ic-lora-alpha-gen-0.9.safetensors"
HERE = os.path.dirname(os.path.abspath(__file__))
COND_CACHE = os.path.join(HERE, "empty_prompt_ltx25.pt")
CUDA_OVERHEAD_GB = 1.0   # CUDA context, kernels and ComfyUI's own buffers outside the model budget (measured ~0.9)

_store = {}          # tensors passed in and out of the graph, by key


def say(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------- ComfyUI as a library

def gpu_total_gb():
    """Total memory of GPU 0, from nvidia-smi (torch must not be imported before ComfyUI's set-up)."""
    import subprocess
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits", "-i", "0"],
                           capture_output=True, text=True, timeout=20,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        return float(o.strip().splitlines()[0]) / 1024.0
    except Exception:
        return 24.0


def load_comfy(comfy_dir, vram_gb):
    """Import ComfyUI like its own start-up does, without the server; return (nodes, execution, mm)."""
    total = gpu_total_gb()                               # before torch: ComfyUI sets up CUDA itself
    work = max(2.5, vram_gb - CUDA_OVERHEAD_GB)          # the budget counts CUDA's own memory too
    reserve = max(0.6, total - work)                     # everything above the budget is left to Nuke & co.
    sys.argv = ["main.py", "--disable-all-custom-nodes", "--whitelist-custom-nodes", "ComfyUI-LTXVideo",
                "--fp8_e4m3fn-unet", "--reserve-vram", "%.2f" % reserve, "--disable-auto-launch",
                "--windows-standalone-build"]
    os.chdir(comfy_dir)
    sys.path.insert(0, comfy_dir)
    import main  # noqa: F401  (ComfyUI's own set-up: paths, memory management, attention)
    import nodes
    import execution
    import comfy.model_management as mm
    import comfy.utils
    # ComfyUI plans every load, offload and tile with this reserve, exactly as on a card with `work` GB
    asyncio.run(nodes.init_extra_nodes(init_custom_nodes=True, init_api_nodes=False))

    class AGImages:                       # frames of the current window, straight from this process
        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"key": ("STRING", {"default": ""})}}
        RETURN_TYPES = ("IMAGE",)
        FUNCTION = "run"
        CATEGORY = "aialphagen"

        @classmethod
        def IS_CHANGED(cls, **kw):          # never served from ComfyUI's cache: the data lives in _store
            return float("nan")

        def run(self, key):
            return (_store[key],)

    class AGConditioning:                 # the cached empty-prompt conditioning
        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"key": ("STRING", {"default": ""})}}
        RETURN_TYPES = ("CONDITIONING", "CONDITIONING")
        FUNCTION = "run"
        CATEGORY = "aialphagen"

        @classmethod
        def IS_CHANGED(cls, **kw):          # never served from ComfyUI's cache: the data lives in _store
            return float("nan")

        def run(self, key):
            return _store[key]

    class AGLatent:                       # a latent made by the sampling graph
        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"key": ("STRING", {"default": ""})}}
        RETURN_TYPES = ("LATENT",)
        FUNCTION = "run"
        CATEGORY = "aialphagen"

        @classmethod
        def IS_CHANGED(cls, **kw):          # never served from ComfyUI's cache: the data lives in _store
            return float("nan")

        def run(self, key):
            return (_store[key],)

    class AGCapture:                      # take an output back into this process
        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"key": ("STRING", {"default": ""})},
                    "optional": {"images": ("IMAGE",), "latent": ("LATENT",),
                                 "positive": ("CONDITIONING",), "negative": ("CONDITIONING",)}}
        RETURN_TYPES = ()
        FUNCTION = "run"
        OUTPUT_NODE = True
        CATEGORY = "aialphagen"

        @classmethod
        def IS_CHANGED(cls, **kw):
            return float("nan")

        def run(self, key, images=None, latent=None, positive=None, negative=None):
            if images is not None:
                _store[key] = images.float().cpu()
            elif latent is not None:
                _store[key] = {k: (v.cpu() if hasattr(v, "cpu") else v) for k, v in latent.items()}
            else:
                _store[key] = (positive, negative)
            return {}

    nodes.NODE_CLASS_MAPPINGS.update({"AGImages": AGImages, "AGConditioning": AGConditioning, "AGLatent": AGLatent,
                                    "AGCapture": AGCapture})

    def progress(value, total, preview=None, **kw):
        if total == 8:
            say("step %d/%d" % (value, total))
    comfy.utils.set_progress_bar_global_hook(progress)
    return nodes, execution, mm


class _Server:
    """What ComfyUI's executor expects of its server, for a run with no server."""
    client_id = None
    last_node_id = None
    last_prompt_id = None
    sockets_metadata = {}

    def send_sync(self, event, data, sid=None):
        if event == "execution_error":
            _store["__error__"] = data

    def queue_updated(self):
        pass


def run_graph(execution, executor, graph, outputs, label):
    _store.pop("__error__", None)
    run = executor.execute(graph, "ag-%d" % int(time.time() * 1000), {}, outputs)
    err = _store.get("__error__")
    for event, data in getattr(run, "status_messages", []) or []:
        if event == "execution_error":
            err = data
    if err is not None or not getattr(run, "success", True):
        err = err or {}
        msg = (err.get("exception_message") or "unknown error").strip().splitlines()[0][:400]
        where = err.get("node_type", "")
        if "out of memory" in msg.lower():
            msg = ("not enough GPU memory%s. Use a lower quality, a smaller window or a higher "
                   "'GPU memory' value. (%s)" % (" in " + where if where else "", msg[:160]))
        raise SystemExit("%s failed: %s" % (label, msg))


def lora_name(folder_paths):
    for n in folder_paths.get_filename_list("loras"):
        if os.path.basename(n.replace("\\", "/")) == LORA_FILE:
            return n
    raise SystemExit("The Alpha-Gen LoRA %s is not in ComfyUI's models/loras folder." % LORA_FILE)


def empty_prompt(execution, executor, mm):
    """The conditioning of the empty prompt: from the cache file, or made once with the text encoder."""
    import torch
    if os.path.isfile(COND_CACHE):
        try:
            return torch.load(COND_CACHE, weights_only=False)
        except Exception:
            pass
    say("first run: encoding the empty prompt once (the text encoder is not needed after this)")
    g = {
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": TEXT_ENCODER, "type": "ltxv"}},
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": ""}},
        "neg": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": ""}},
        "cap": {"class_type": "AGCapture", "inputs": {"key": "cond", "positive": ["pos", 0], "negative": ["neg", 0]}},
    }
    run_graph(execution, executor, g, ["cap"], "text encoder")
    pos, neg = _store.pop("cond")

    def to_cpu(c):
        return [[t.cpu(), {k: (v.cpu() if hasattr(v, "cpu") else v) for k, v in d.items()}] for t, d in c]
    pos, neg = to_cpu(pos), to_cpu(neg)
    try:
        torch.save((pos, neg), COND_CACHE)
    except OSError:                        # read-only plugin folder: encode again next time
        say("note: can't save %s (read-only folder?)" % COND_CACHE)
    executor.reset()                       # drop the 25 GB text encoder from the executor's cache
    mm.unload_all_models()
    mm.soft_empty_cache()
    return pos, neg


def graph(key, n, w, h, fps, lora, seed, enc_tile, out_key="latent"):
    """Sampling graph: plate window -> cropped video latent (captured as "latent")."""
    return {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": TRANSFORMER, "weight_dtype": "fp8_e4m3fn"}},
        "lora": {"class_type": "LTXICLoRALoaderModelOnly",
                 "inputs": {"model": ["unet", 0], "lora_name": lora, "strength_model": 1.0}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": VIDEO_VAE}},
        "avae": {"class_type": "VAELoader", "inputs": {"vae_name": AUDIO_VAE}},
        "text": {"class_type": "AGConditioning", "inputs": {"key": "empty_prompt"}},
        "cond": {"class_type": "LTXVConditioning",
                 "inputs": {"positive": ["text", 0], "negative": ["text", 1], "frame_rate": float(fps)}},
        "src": {"class_type": "AGImages", "inputs": {"key": key}},
        "empty": {"class_type": "EmptyLTXVLatentVideo", "inputs": {"width": w, "height": h, "length": n, "batch_size": 1}},
        "i2v": {"class_type": "LTXVImgToVideoInplace",
                "inputs": {"vae": ["vae", 0], "image": ["src", 0], "latent": ["empty", 0], "strength": 0.7, "bypass": True}},
        "guide": {"class_type": "LTXAddVideoICLoRAGuide",
                  "inputs": {"positive": ["cond", 0], "negative": ["cond", 1], "vae": ["vae", 0], "latent": ["i2v", 0],
                             "image": ["src", 0], "frame_idx": 0, "strength": 1.0,
                             "latent_downscale_factor": ["lora", 1], "crop": "disabled", "use_tiled_encode": True,
                             "tile_size": enc_tile[0], "tile_overlap": enc_tile[1], "use_streaming": False, "tile_frames": 97}},
        "silence": {"class_type": "EmptyAudio", "inputs": {"duration": n / float(fps), "sample_rate": 44100, "channels": 2}},
        "aenc": {"class_type": "VAEEncodeAudio", "inputs": {"audio": ["silence", 0], "vae": ["avae", 0]}},
        "aref": {"class_type": "LTXVSetAudioRefTokens",
                 "inputs": {"positive": ["cond", 0], "negative": ["cond", 1], "audio_latent": ["aenc", 0]}},
        "av": {"class_type": "LTXVConcatAVLatent", "inputs": {"video_latent": ["guide", 2], "audio_latent": ["aref", 2]}},
        "guider": {"class_type": "CFGGuider",
                   "inputs": {"model": ["lora", 0], "positive": ["guide", 0], "negative": ["guide", 1], "cfg": 1.0}},
        "sampler": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler_ancestral"}},
        "sigmas": {"class_type": "ManualSigmas", "inputs": {"sigmas": SIGMAS}},
        "noise": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
        "sample": {"class_type": "SamplerCustomAdvanced",
                   "inputs": {"noise": ["noise", 0], "guider": ["guider", 0], "sampler": ["sampler", 0],
                              "sigmas": ["sigmas", 0], "latent_image": ["av", 0]}},
        "sep": {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["sample", 0]}},
        "crop": {"class_type": "LTXVCropGuides",
                 "inputs": {"positive": ["guide", 0], "negative": ["guide", 1], "latent": ["sep", 0]}},
        "out": {"class_type": "AGCapture", "inputs": {"key": out_key, "latent": ["crop", 2]}},
    }


def decode_graph(tiles, key="latent"):
    """Decoding graph, run after the transformer has left the GPU: latent -> matte frames."""
    return {
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": VIDEO_VAE}},
        "lat": {"class_type": "AGLatent", "inputs": {"key": key}},
        "dec": {"class_type": "VAEDecodeTiled",       # wide overlaps (1/4 of the tile): no seams
                "inputs": {"samples": ["lat", 0], "vae": ["vae", 0], "tile_size": tiles[0], "overlap": tiles[1],
                           "temporal_size": tiles[2], "temporal_overlap": tiles[3]}},
        "out": {"class_type": "AGCapture", "inputs": {"key": "matte", "images": ["dec", 0]}},
    }


# ---------------------------------------------------------------- frames

def windows(total, size, overlap):
    """[(start, count)] covering 0..total-1; neighbours share at least `overlap` frames."""
    if total <= size:
        return [(0, total)]
    step = max(1, size - overlap)
    out, s = [], 0
    while True:
        if s + size >= total:
            out.append((max(0, total - size), min(size, total)))
            break
        out.append((s, size))
        s += step
    return out


def read_plate(path):
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise SystemExit("can't read %s" % path)
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    im = im[:, :, :3].astype(np.float32) / (65535.0 if im.dtype == np.uint16 else 255.0)
    return np.ascontiguousarray(im[:, :, ::-1])            # BGR -> RGB, 0..1


def main_():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="folder of plate PNGs (display-referred)")
    ap.add_argument("--output", required=True, help="folder for matte PNGs")
    ap.add_argument("--comfy-root", required=True, help="ComfyUI install (holds python_embeded and ComfyUI)")
    ap.add_argument("--res", type=int, default=1024, help="long side the model works at (max 1920)")
    ap.add_argument("--window", type=int, default=81, help="frames per window (8n+1, max 145)")
    ap.add_argument("--overlap", type=int, default=16)
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--vram-gb", type=float, default=8.0, help="GPU memory this job may use")
    a = ap.parse_args()
    a.input, a.output = os.path.abspath(a.input), os.path.abspath(a.output)

    files = sorted(glob.glob(os.path.join(a.input, "*.png")))
    if not files:
        raise SystemExit("no plate frames in %s" % a.input)
    os.makedirs(a.output, exist_ok=True)
    total = len(files)
    win = max(9, min(145, (a.window - 1) // 8 * 8 + 1))
    ov = max(0, min(a.overlap, win // 2))
    H, W = read_plate(files[0]).shape[:2]
    k = min(1.0, min(1920, max(256, a.res)) / float(max(W, H)))
    sw, sh = max(32, int(round(W * k))), max(32, int(round(H * k)))
    w, h = -(-sw // 32) * 32, -(-sh // 32) * 32             # pad (not stretch) up to a multiple of 32

    t0 = time.time()
    say("loading ComfyUI code (no server) ...")
    comfy_dir = os.path.join(a.comfy_root, "ComfyUI")
    if not os.path.isfile(os.path.join(comfy_dir, "main.py")):
        raise SystemExit("ComfyUI not found in %s" % a.comfy_root)
    nodes, execution, mm = load_comfy(comfy_dir, a.vram_gb)
    import folder_paths
    import torch
    executor = execution.PromptExecutor(_Server(), cache_type=execution.CacheType.CLASSIC,
                                        cache_args={"lru": 0, "ram": 0, "ram_inactive": 0})
    lora = lora_name(folder_paths)
    _store["empty_prompt"] = empty_prompt(execution, executor, mm)

    # guide-encode and decode tiles that fit the budget (measured at 1920x1024, 41 frames, RTX 4090):
    # decode 1024/256 x32 frames 9.5 GB, 768/192 x16 4.0 GB, 512/128 x16 2.8 GB; no seams at any of them
    enc_tile = (256, 64) if a.vram_gb < 12 else (512, 128)
    dec_t = ((1024, 256, 32, 8) if a.vram_gb >= 16 else
             (768, 192, 16, 4) if a.vram_gb >= 8 else (512, 128, 16, 4))
    plan = windows(total, win, ov)
    say("plate %dx%d, %d frames -> model %dx%d, %d window(s) of up to %d frames, GPU budget %.0f GB"
        % (W, H, total, w, h, len(plan), win, a.vram_gb))
    acc = np.zeros((total, H, W), np.float32)
    wsum = np.zeros(total, np.float32)
    done = 0
    for wi, (s, cnt) in enumerate(plan):
        say("window %d/%d (frames %d-%d)" % (wi + 1, len(plan), s, s + cnt - 1))
        n = (cnt - 1 + 7) // 8 * 8 + 1                     # 8n+1: repeat the last frame
        frames = np.zeros((n, h, w, 3), np.float32)
        for i in range(n):
            im = read_plate(files[s + min(i, cnt - 1)])
            im = cv2.resize(im, (sw, sh), interpolation=cv2.INTER_AREA) if (sw, sh) != (W, H) else im
            frames[i] = cv2.copyMakeBorder(im, 0, h - sh, 0, w - sw, cv2.BORDER_REPLICATE)
        key = "win%d" % wi
        _store[key] = torch.from_numpy(frames)
        tw = time.time()
        torch.cuda.reset_peak_memory_stats()
        run_graph(execution, executor, graph(key, n, w, h, a.fps, lora, a.seed, enc_tile, "lat%d" % wi), ["out"],
                  "window %d" % (wi + 1))
        _store.pop(key, None)
        peak_s = torch.cuda.max_memory_reserved() / 2 ** 30
        mm.unload_all_models()                              # the transformer leaves the GPU before decoding
        mm.soft_empty_cache()
        torch.cuda.reset_peak_memory_stats()
        run_graph(execution, executor, decode_graph(dec_t, "lat%d" % wi), ["out"],
                  "decoding window %d" % (wi + 1))
        _store.pop("lat%d" % wi, None)
        peak_d = torch.cuda.max_memory_reserved() / 2 ** 30
        mm.unload_all_models()
        mm.soft_empty_cache()
        mats = _store.pop("matte")[:, :sh, :sw].mean(dim=-1).numpy()     # grey video -> matte, float
        if mats.shape[0] < cnt:
            raise SystemExit("window %d: got %d frames, expected %d" % (wi + 1, mats.shape[0], cnt))
        for i in range(cnt):
            m = cv2.resize(mats[i], (W, H), interpolation=cv2.INTER_CUBIC) if (sw, sh) != (W, H) else mats[i]
            wt = 1.0                                        # cross-fade over the overlap with a neighbour
            if wi > 0 and i < ov:
                wt = (i + 1) / float(ov + 1)
            if wi < len(plan) - 1 and i >= cnt - ov:
                wt = min(wt, (cnt - i) / float(ov + 1))
            acc[s + i] += np.clip(m, 0, 1) * wt
            wsum[s + i] += wt
        nxt = plan[wi + 1][0] if wi + 1 < len(plan) else total
        for j in range(done, nxt):                          # frames no later window touches any more
            m16 = (np.clip(acc[j] / max(wsum[j], 1e-6), 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16)
            cv2.imwrite(os.path.join(a.output, "matte.%06d.png" % j), np.dstack([m16, m16, m16]))
            acc[j] = 0
        done = nxt
        say("frames %d/%d  (window %.0fs, GPU peak: sampling %.1f GB, decoding %.1f GB)"
            % (done, total, time.time() - tw, peak_s, peak_d))
    say("done: %d frames in %.0fs" % (total, time.time() - t0))


if __name__ == "__main__":
    try:
        main_()
    except SystemExit as e:
        if e.code not in (None, 0):
            print("ERROR: %s" % e.code, flush=True)
            sys.stdout.flush()
            os._exit(1)
        raise
    sys.stdout.flush()
    os._exit(0)                     # leave at once: nothing of ComfyUI stays behind
