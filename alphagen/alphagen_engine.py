"""AI ALPHA GEN engine: LTX-2.5 Alpha-Gen IC-LoRA through a headless ComfyUI.

Run with ComfyUI's own Python (it has OpenCV and NumPy). Reads the plate frames the Nuke node cached
(display-referred 16-bit PNG), cuts the clip into overlapping windows the model can take (8n+1 frames, up to
--window), sends each window through the official LTX-2.5 V2V IC-LoRA graph (empty prompt, distilled
8-step sampler, guide frames from the plate), and writes one 16-bit matte PNG per frame (matte in R, G and B),
cross-fading where windows overlap.

Progress lines for the Nuke node: "window i/n", "frames done/total".
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid

import cv2
import numpy as np

SIGMAS = "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"
TRANSFORMER = "ltx-2.5-22b-distilled-transformer-bf16.safetensors"
TEXT_ENCODER = "gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"
VIDEO_VAE = "ltx-2.5-video-vae-bf16.safetensors"
AUDIO_VAE = "ltx-2.5-audio-vae-bf16.safetensors"
LORA_FILE = "ltx-2.5-22b-ic-lora-alpha-gen-0.9.safetensors"


def say(msg):
    print(msg, flush=True)


class Comfy:
    def __init__(self, root, port):
        self.root = root                       # ComfyUI-Easy-Install folder (has python_embeded and ComfyUI)
        self.url = "http://127.0.0.1:%d" % port
        self.port = port

    def _req(self, path, data=None, timeout=30):
        body = None if data is None else json.dumps(data).encode()
        r = urllib.request.Request(self.url + path, body, {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(r, timeout=timeout) as f:
                raw = f.read()
        except urllib.error.HTTPError as e:          # ComfyUI says why it refused (e.g. a node's input)
            detail = e.read().decode("utf-8", "replace")[:1500]
            raise SystemExit("ComfyUI refused %s (%s): %s" % (path, e.code, detail))
        return json.loads(raw) if raw[:1] in (b"{", b"[") else raw

    def alive(self):
        try:
            self._req("/system_stats", timeout=3)
            return True
        except Exception:
            return False

    def start(self, log_path):
        """Start ComfyUI headless (no window, no browser) if it is not running on our port yet."""
        if self.alive():
            return
        py = os.path.join(self.root, "python_embeded", "python.exe")
        main = os.path.join(self.root, "ComfyUI", "main.py")
        if not (os.path.isfile(py) and os.path.isfile(main)):
            raise SystemExit("ComfyUI not found in %s (needs python_embeded and ComfyUI\\main.py)" % self.root)
        env = {k: v for k, v in os.environ.items()
               if k not in ("PYTHONPATH", "PYTHONHOME", "CUDA_PATH", "CUDA_HOME", "VIRTUAL_ENV")}
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "DETACHED_PROCESS", 0) \
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        say("starting ComfyUI on port %d ..." % self.port)
        subprocess.Popen([py, "-I", "-W", "ignore::FutureWarning", main, "--windows-standalone-build",
                          "--listen", "127.0.0.1", "--port", str(self.port), "--disable-auto-launch"],
                         cwd=self.root, env=env, stdin=subprocess.DEVNULL,
                         stdout=open(log_path, "ab"), stderr=subprocess.STDOUT, creationflags=flags,
                         close_fds=True)
        t = time.time()
        while not self.alive():
            if time.time() - t > 600:
                raise SystemExit("ComfyUI did not start in 10 minutes - see %s" % log_path)
            time.sleep(2)
        say("ComfyUI ready")

    def lora_name(self):
        """The Alpha-Gen LoRA as ComfyUI lists it (it may sit in a subfolder of models/loras)."""
        info = self._req("/object_info/LTXICLoRALoaderModelOnly")
        spec = info["LTXICLoRALoaderModelOnly"]["input"]["required"]["lora_name"]
        names = spec[0] if isinstance(spec[0], list) else spec[1].get("options", [])
        for n in names:
            if os.path.basename(n.replace("\\", "/")) == LORA_FILE:
                return n
        raise SystemExit("The Alpha-Gen LoRA %s is not in ComfyUI's models/loras folder." % LORA_FILE)

    def run(self, graph, label):
        pid = self._req("/prompt", {"prompt": graph, "client_id": "aialphagen"})["prompt_id"]
        while True:
            hist = self._req("/history/" + pid)
            if pid in hist:
                break
            time.sleep(1.5)
        st = hist[pid].get("status", {})
        if st.get("status_str") != "success":
            msgs = [m for m in st.get("messages", []) if m and m[0] == "execution_error"]
            err = msgs[0][1].get("exception_message", "") if msgs else json.dumps(st)[:800]
            raise SystemExit("%s failed in ComfyUI: %s" % (label, err.strip()))
        return [im for o in hist[pid]["outputs"].values() for im in o.get("images", [])]

    def fetch(self, im):
        """One output image as 8-bit grey, and delete ComfyUI's copy of it."""
        path = os.path.join(self.root, "ComfyUI", im["type"], im.get("subfolder", ""), im["filename"])
        a = cv2.imread(path, cv2.IMREAD_GRAYSCALE) if os.path.isfile(path) else None
        if a is None:
            q = "/view?filename=%s&subfolder=%s&type=%s" % (im["filename"], im.get("subfolder", "").replace("\\", "/"),
                                                            im["type"])
            a = cv2.imdecode(np.frombuffer(self._req(q, timeout=60), np.uint8), cv2.IMREAD_GRAYSCALE)
        try:
            os.remove(path)
        except OSError:
            pass
        return a

    def free(self):
        try:
            self._req("/free", {"unload_models": True, "free_memory": True})
        except Exception:
            pass


def graph(src_dir, n, w, h, fps, lora, seed, prefix):
    return {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": TRANSFORMER, "weight_dtype": "default"}},
        "lora": {"class_type": "LTXICLoRALoaderModelOnly",
                 "inputs": {"model": ["unet", 0], "lora_name": lora, "strength_model": 1.0}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": TEXT_ENCODER, "type": "ltxv"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": VIDEO_VAE}},
        "avae": {"class_type": "VAELoader", "inputs": {"vae_name": AUDIO_VAE}},
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": ""}},
        "neg": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": ""}},
        "cond": {"class_type": "LTXVConditioning",
                 "inputs": {"positive": ["pos", 0], "negative": ["neg", 0], "frame_rate": float(fps)}},
        "src": {"class_type": "VHS_LoadImagesPath",
                "inputs": {"directory": src_dir, "image_load_cap": n, "skip_first_images": 0, "select_every_nth": 1}},
        "empty": {"class_type": "EmptyLTXVLatentVideo", "inputs": {"width": w, "height": h, "length": n, "batch_size": 1}},
        "i2v": {"class_type": "LTXVImgToVideoInplace",
                "inputs": {"vae": ["vae", 0], "image": ["src", 0], "latent": ["empty", 0], "strength": 0.7, "bypass": True}},
        "guide": {"class_type": "LTXAddVideoICLoRAGuide",
                  "inputs": {"positive": ["cond", 0], "negative": ["cond", 1], "vae": ["vae", 0], "latent": ["i2v", 0],
                             "image": ["src", 0], "frame_idx": 0, "strength": 1.0,
                             "latent_downscale_factor": ["lora", 1], "crop": "disabled", "use_tiled_encode": False,
                             "tile_size": 256, "tile_overlap": 64, "use_streaming": False, "tile_frames": 97}},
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
        "dec": {"class_type": "VAEDecodeTiled",
                "inputs": {"samples": ["crop", 2], "vae": ["vae", 0], "tile_size": 1024, "overlap": 256,
                           "temporal_size": 128, "temporal_overlap": 48}},   # big, wide-overlap tiles: no seams
        "save": {"class_type": "SaveImage", "inputs": {"images": ["dec", 0], "filename_prefix": prefix}},
    }


def windows(total, size, overlap):
    """[(start, count)] covering 0..total-1; neighbours share `overlap` frames."""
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
    im = im[:, :, :3]
    if im.dtype == np.uint16:                   # 16-bit display-referred plate -> 8 bit for the model
        im = ((im.astype(np.float32) / 257.0) + 0.5).astype(np.uint8)
    elif im.dtype != np.uint8:
        im = (np.clip(im.astype(np.float32), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="folder of plate PNGs (display-referred)")
    ap.add_argument("--output", required=True, help="folder for matte PNGs")
    ap.add_argument("--tmp", required=True)
    ap.add_argument("--comfy-root", required=True)
    ap.add_argument("--port", type=int, default=8199)
    ap.add_argument("--res", type=int, default=1024, help="long side the model works at (max 1920)")
    ap.add_argument("--window", type=int, default=121, help="frames per window (8n+1, max 145)")
    ap.add_argument("--overlap", type=int, default=16)
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--keep-loaded", action="store_true", help="leave the models in GPU memory afterwards")
    a = ap.parse_args()
    a.input, a.output, a.tmp = (os.path.abspath(x) for x in (a.input, a.output, a.tmp))   # ComfyUI needs full paths

    files = sorted(glob.glob(os.path.join(a.input, "*.png")))
    if not files:
        raise SystemExit("no plate frames in %s" % a.input)
    os.makedirs(a.output, exist_ok=True)
    os.makedirs(a.tmp, exist_ok=True)
    total = len(files)
    win = max(9, min(145, (a.window - 1) // 8 * 8 + 1))
    ov = max(0, min(a.overlap, win // 2))

    first = read_plate(files[0])
    H, W = first.shape[:2]
    k = min(1.0, min(1920, max(256, a.res)) / float(max(W, H)))
    sw, sh = max(32, int(round(W * k))), max(32, int(round(H * k)))
    w, h = -(-sw // 32) * 32, -(-sh // 32) * 32         # pad (not stretch) up to a multiple of 32
    if max(w, h) > 1920 or min(w, h) > 1088:
        raise SystemExit("working size %dx%d is over the model's 1920x1088" % (w, h))

    comfy = Comfy(a.comfy_root, a.port)
    comfy.start(os.path.join(a.tmp, "comfyui_log.txt"))
    lora = comfy.lora_name()

    plan = windows(total, win, ov)
    say("plate %dx%d, %d frames -> model %dx%d, %d window(s) of up to %d frames" % (W, H, total, w, h, len(plan), win))
    acc = np.zeros((total, H, W), np.float32)
    wsum = np.zeros(total, np.float32)
    done = 0
    t0 = time.time()
    for wi, (s, cnt) in enumerate(plan):
        say("window %d/%d (frames %d-%d)" % (wi + 1, len(plan), s, s + cnt - 1))
        n = (cnt - 1 + 7) // 8 * 8 + 1                     # 8n+1: repeat the last frame
        src = os.path.join(a.tmp, "win%03d" % wi)
        os.makedirs(src, exist_ok=True)
        for f in glob.glob(os.path.join(src, "*.png")):
            os.remove(f)
        for i in range(n):
            im = read_plate(files[s + min(i, cnt - 1)])
            im = cv2.resize(im, (sw, sh), interpolation=cv2.INTER_AREA) if (sw, sh) != (W, H) else im
            im = cv2.copyMakeBorder(im, 0, h - sh, 0, w - sw, cv2.BORDER_REPLICATE)
            cv2.imwrite(os.path.join(src, "%05d.png" % i), im)
        tw = time.time()
        imgs = comfy.run(graph(src, n, w, h, a.fps, lora, a.seed, "aialphagen/" + uuid.uuid4().hex[:10]),
                         "window %d" % (wi + 1))
        if len(imgs) < cnt:
            raise SystemExit("window %d: ComfyUI returned %d frames, expected %d" % (wi + 1, len(imgs), cnt))
        for i in range(cnt):
            m = comfy.fetch(imgs[i])[:sh, :sw].astype(np.float32) / 255.0
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_CUBIC) if (sw, sh) != (W, H) else m
            # cross-fade weight: ramps over the overlap at window edges that have a neighbour
            wt = 1.0
            if wi > 0 and i < ov:
                wt = (i + 1) / float(ov + 1)
            if wi < len(plan) - 1 and i >= cnt - ov:
                wt = min(wt, (cnt - i) / float(ov + 1))
            acc[s + i] += np.clip(m, 0, 1) * wt
            wsum[s + i] += wt
        for im in imgs[cnt:]:
            comfy.fetch(im)                                   # padding frames: just remove them
        # write every frame that no later window touches any more
        nxt = plan[wi + 1][0] if wi + 1 < len(plan) else total
        for j in range(done, nxt):
            m = acc[j] / max(wsum[j], 1e-6)
            m16 = (np.clip(m, 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16)
            cv2.imwrite(os.path.join(a.output, "matte.%06d.png" % j), np.dstack([m16, m16, m16]))
            acc[j] = 0
        done = nxt
        say("frames %d/%d  (window %.0fs)" % (done, total, time.time() - tw))
    if not a.keep_loaded:
        comfy.free()
    say("done: %d frames in %.0fs" % (total, time.time() - t0))


if __name__ == "__main__":
    try:
        main()
    except SystemExit as e:
        if e.code not in (None, 0):
            print("ERROR: %s" % e.code, flush=True)
            sys.exit(1)
        raise
    except urllib.error.URLError as e:
        print("ERROR: lost ComfyUI (%s)" % e, flush=True)
        sys.exit(1)
