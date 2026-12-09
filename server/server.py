"""FreeAiMatte local AI server: SAM 3 (mask) + ViTMatte (edge refinement).

Listens on 127.0.0.1 only. One request per TCP connection (see plugin/FreeAiMatte.cpp):
  request : b"FAM1" u32 jsonLen json u32 w u32 h  w*h*3 bytes RGB8 (rows top->bottom)
  response: b"FAM1" i32 status u32 msgLen msg
            [status==0: w*h float32 alpha (+ w*h uint8 trimap if want_trimap) (+ w*h uint8 labels if want_labels)]
  modes: text / point / box (one prompt), objects (scene), track (scene followed from an init frame),
         ping. Track replies status 3 {"need": frame} when frames must be sent in order first.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import logging
import logging.handlers
import socket
import socketserver
import struct
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path

if sys.platform == "win32":
    # When Nuke starts this server, Windows hands down Nuke's DLL folder (SetDllDirectory), and Nuke
    # ships its own older PyTorch / CUDA / OpenMP DLLs. PyTorch would load those and fail
    # ("WinError 1114 ... c10.dll"). Reset it before anything loads.
    import ctypes
    ctypes.windll.kernel32.SetDllDirectoryW(None)

import cv2
import numpy as np
import torch
from PIL import Image

# The server runs with "python -I" (isolated), which leaves its own folder off the import path.
sys.path.insert(0, str(Path(__file__).resolve().parent))

MAGIC = b"FAM1"
STATUS_NEED = 3      # track: send the frame named in msg {"need": n} first
STATUS_STEPPED = 5   # track step done, no image in the reply
MAX_PIXELS = 16384 * 16384
log = logging.getLogger("freeaimatte")


class TrackGroup:
    """Objects tracked together on one crop: a forward and a backward streaming tracker."""

    def __init__(self, ids):
        self.ids = list(ids)                  # our object ids
        self.streams: dict[int, object] = {}  # +1 forward, -1 backward -> Sam2VideoInferenceSession
        self.count = {1: 0, -1: 0}            # next tracker frame index per stream
        self.tid: dict[int, object] = {}      # tracker object index -> our object id
        self.crop: dict[int, list] = {}       # last crop per direction, full-res [x0, y0, x1, y1]
        self.kind = "sam2"                    # tracker model: "sam2" (SAM 2.1) or "sam31" (SAM 3.1)


class TrackSession:
    """One scene being tracked from its init frame (Crop Mode: one group, or one per object)."""

    def __init__(self, key: str, init: int):
        self.key, self.init = key, init
        self.frames: dict[int, dict] = {}   # frame -> {"hash", "masks": {id: png}, "boxes": {id: [x0,y0,x1,y1]}}
        self.groups: list[TrackGroup] = []
        self.last = {1: init, -1: init}
        self.warm = None                     # frame whose finished matte edge stabilization asked for
        self.corr: dict = {}                 # frame -> {object id: box (working-size px)}: correction keys
        # MatAnyone 2 refiner (Refiner Model = MatAnyone 2): one video-matting stream per direction from
        # the init frame, the init frame's picture + mask that start them, and the mattes made so far.
        self.ma2: dict[int, dict] = {}       # direction -> {"proc": InferenceCore, "last": frame}
        self.ma2_init = None                 # (working-size RGB, mask) of the init frame
        self.ma2_alpha: dict[int, bytes] = {}  # frame -> 8-bit PNG matte (working size)
        self.ma2_sig = None                  # settings the streams were started with


# GPU memory the AI may use (set in main); SAM 3.1 + the edge refiner did not fit in 4 GB on the
# hair test, so cards below 8 GB (limit 4 GB) track with SAM 2.1.
GPU_LIMIT_GB = None
SAM31_MIN_GB = 5.0


class Models:
    """Loads models lazily; all GPU work is serialized by `lock`."""

    SAM3_RETRY_SECONDS = 1800  # re-check SAM 3 access every 30 min while on the backup
    # Edge refiners (request "refiner"): hair = trained on Distinctions-646 (much better on hair strands),
    # comp = the original Composition-1k weights.
    MATTES = {"hair": "hustvl/vitmatte-base-distinctions-646", "comp": "hustvl/vitmatte-base-composition-1k"}

    def __init__(self, device: str, sam_id: str, matte_id: str, backend: str = "auto",
                 dino_id: str = "IDEA-Research/grounding-dino-base",
                 sam2_id: str = "facebook/sam2.1-hiera-large"):
        self.device = device
        self.sam_id = sam_id
        self.matte_id = matte_id
        self.backend = backend          # "auto" | "sam3" | "backup"
        self.dino_id = dino_id
        self.sam2_id = sam2_id
        self.lock = threading.Lock()
        self._sam = self._sam_proc = None
        self._trk = self._trk_proc = None
        self._vm = self._vm_proc = None
        self._vm_id = None
        self._ma2 = None
        self._ma2_ok: bool | None = None
        self._dino = self._dino_proc = None
        self._sam2 = self._sam2_proc = None
        self._vid = self._vid_proc = None
        self._v31 = None
        self._v31_error = None
        self._tracks: OrderedDict[str, TrackSession] = OrderedDict()
        self._sam3_ok: bool | None = None
        self._sam3_failed_at = 0.0
        self._mask_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._alpha_cache: OrderedDict[tuple, tuple] = OrderedDict()
        # bfloat16 on GPUs that have it (RTX 30 series and newer); older GPUs (RTX 20 / GTX 16) run in full
        # precision, which is slower and uses more memory but gives the same result.
        bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported(including_emulation=False)
        self.amp = dict(device_type="cuda", dtype=torch.bfloat16) if bf16 else None
        if device.startswith("cuda") and not bf16:
            log.warning("This GPU has no bfloat16 support: running in full precision (slower, more GPU memory).")

    # -- loading -----------------------------------------------------------
    def sam(self):
        if self._sam is None:
            from transformers import Sam3Model, Sam3Processor
            t = time.time()
            log.info("Loading SAM 3 (text) from %s ...", self.sam_id)
            self._sam_proc = Sam3Processor.from_pretrained(self.sam_id)
            self._sam = Sam3Model.from_pretrained(self.sam_id).to(self.device).eval()
            log.info("SAM 3 (text) ready in %.1fs", time.time() - t)
        return self._sam, self._sam_proc

    def tracker(self):
        if self._trk is None:
            from transformers import Sam3TrackerModel, Sam3TrackerProcessor
            t = time.time()
            log.info("Loading SAM 3 (points) from %s ...", self.sam_id)
            self._trk_proc = Sam3TrackerProcessor.from_pretrained(self.sam_id)
            self._trk = Sam3TrackerModel.from_pretrained(self.sam_id).to(self.device).eval()
            log.info("SAM 3 (points) ready in %.1fs", time.time() - t)
        return self._trk, self._trk_proc

    HAIR_MATTE = "comp"     # refiner for the hair pass: keeps background out of see-through hair best
    def hair_net(self):
        """The hair pass's ViTMatte, kept loaded next to the main refiner (no reload per frame)."""
        mid = self.MATTES[self.HAIR_MATTE]
        if self._vm is not None and self._vm_id == mid:
            return self._vm, self._vm_proc
        if getattr(self, "_hair_vm_id", None) != mid:
            from transformers import VitMatteForImageMatting, VitMatteImageProcessor
            t = time.time()
            log.info("Loading hair-pass ViTMatte from %s ...", mid)
            self._hair_vm = (VitMatteForImageMatting.from_pretrained(mid).to(self.device).eval(),
                             VitMatteImageProcessor.from_pretrained(mid))
            self._hair_vm_id = mid
            log.info("Hair-pass ViTMatte ready in %.1fs", time.time() - t)
        return self._hair_vm

    def vitmatte(self, matte_id=None):
        mid = matte_id or self.matte_id
        if self._vm is None or self._vm_id != mid:
            from transformers import VitMatteForImageMatting, VitMatteImageProcessor
            self._vm = self._vm_proc = None            # one refiner on the GPU at a time
            if str(self.device).startswith("cuda"):
                torch.cuda.empty_cache()
            t = time.time()
            log.info("Loading ViTMatte from %s ...", mid)
            self._vm_proc = VitMatteImageProcessor.from_pretrained(mid)
            self._vm = VitMatteForImageMatting.from_pretrained(mid).to(self.device).eval()
            self._vm_id = mid
            log.info("ViTMatte ready in %.1fs", time.time() - t)
        return self._vm, self._vm_proc

    def matte_for(self, p) -> str:
        return self.MATTES.get(str(p.get("refiner", "")), self.matte_id)

    # -- MatAnyone 2 (Refiner Model = MatAnyone 2) -------------------------
    # Video matting of people from a first-frame mask (S-Lab License 1.0: non-commercial use).
    MA2_REPO = "PeiqingYang/MatAnyone2"
    MA2_WARMUP = 11      # first-frame passes, as in MatAnyone 2's own process_video (1 + 10 warm-up frames)
    MA2_KEYS = ("working_size", "bin_threshold", "remove_sprinkles", "fill_holes", "edge_smooth",
                "mask_grow", "shrink_grow")   # settings that change the mask MatAnyone 2 starts from

    def ma2_available(self) -> bool:
        if self._ma2_ok is None:
            import importlib.util
            self._ma2_ok = importlib.util.find_spec("matanyone2") is not None
            if not self._ma2_ok:
                log.warning("MatAnyone 2 is not installed (run SETUP.bat again): using ViTMatte Hair instead.")
        return self._ma2_ok

    def use_ma2(self, p) -> bool:
        return str(p.get("refiner", "")) == "matanyone2" and bool(p.get("refine", True)) and self.ma2_available()

    def matanyone2(self):
        if self._ma2 is None:
            from matanyone2 import MatAnyone2
            t = time.time()
            log.info("Loading MatAnyone 2 from %s ...", self.MA2_REPO)
            self._ma2 = MatAnyone2.from_pretrained(self.MA2_REPO).to(self.device).eval()
            log.info("MatAnyone 2 ready in %.1fs", time.time() - t)
        return self._ma2

    def _ma2_stream(self):
        from matanyone2 import InferenceCore
        net = self.matanyone2()
        return InferenceCore(net, cfg=net.cfg, device=self.device)

    def _ma2_frame(self, proc, rgb: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        """One MatAnyone 2 step on a working-size RGB frame. With `mask` the stream starts here
        (the mask, then the warm-up passes on the same frame); without, it follows from memory."""
        # Its memory grows with the frame: inside the default 6 GB (next to SAM 3.1) it works at up to
        # 720 px on the short side, with 10 GB or more (--max-vram-gb) at up to 1080 px.
        H, W = rgb.shape[:2]
        side = 1080 if GPU_LIMIT_GB is None or GPU_LIMIT_GB >= 10 else 720
        k = min(1.0, side / min(H, W))
        if k < 1.0:
            size = (max(16, round(W * k)), max(16, round(H * k)))
            rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
            if mask is not None:
                mask = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_LINEAR)
        img = torch.from_numpy(np.ascontiguousarray(rgb)).to(self.device).permute(2, 0, 1).float() / 255.0
        cuda = str(self.device).startswith("cuda")
        amp = torch.autocast("cuda", dtype=torch.float16) if cuda else contextlib.nullcontext()
        with torch.inference_mode(), amp:
            if mask is not None:
                # MatAnyone 2 takes the mask in 0..255, like the PNG masks its own tools read.
                m = torch.from_numpy(np.where(mask > 0.5, 255.0, 0.0).astype(np.float32)).to(self.device)
                proc.step(img, m, objects=[1])
                for _ in range(self.MA2_WARMUP):
                    prob = proc.step(img, first_frame_pred=True)
            else:
                prob = proc.step(img)
            a = proc.output_prob_to_mask(prob).float().clamp(0, 1)
        a = np.ascontiguousarray(a.cpu().numpy(), dtype=np.float32)
        if a.shape != (H, W):
            a = cv2.resize(a, (W, H), interpolation=cv2.INTER_LINEAR)
        return a

    def _ma2_single(self, small: np.ndarray, pre: np.ndarray) -> np.ndarray:
        """No tracking (a single frame): start a stream on this frame alone."""
        proc = self._ma2_stream()
        try:
            return self._ma2_frame(proc, small, pre)
        finally:
            del proc

    def dino(self):
        if self._dino is None:
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
            t = time.time()
            log.info("Loading Grounding DINO from %s ...", self.dino_id)
            self._dino_proc = AutoProcessor.from_pretrained(self.dino_id)
            self._dino = AutoModelForZeroShotObjectDetection.from_pretrained(self.dino_id).to(self.device).eval()
            log.info("Grounding DINO ready in %.1fs", time.time() - t)
        return self._dino, self._dino_proc

    def sam2(self):
        if self._sam2 is None:
            from transformers import Sam2Model, Sam2Processor
            t = time.time()
            log.info("Loading SAM 2.1 from %s ...", self.sam2_id)
            self._sam2_proc = Sam2Processor.from_pretrained(self.sam2_id)
            self._sam2 = Sam2Model.from_pretrained(self.sam2_id).to(self.device).eval()
            log.info("SAM 2.1 ready in %.1fs", time.time() - t)
        return self._sam2, self._sam2_proc

    def video(self):
        """SAM 2.1 video tracker (streaming: one frame at a time, memory of recent frames)."""
        if self._vid is None:
            from transformers import Sam2VideoModel, Sam2VideoProcessor
            t = time.time()
            log.info("Loading SAM 2.1 video tracker from %s ...", self.sam2_id)
            self._vid_proc = Sam2VideoProcessor.from_pretrained(self.sam2_id)
            self._vid = Sam2VideoModel.from_pretrained(self.sam2_id).to(self.device).eval()
            log.info("SAM 2.1 video tracker ready in %.1fs", time.time() - t)
        return self._vid, self._vid_proc

    def video31(self):
        """SAM 3.1 video tracker (Meta's sam3 package), or None if it is not installed / failed to load."""
        if self._v31 is None and self._v31_error is None:
            try:
                import sam31_tracker
                if self.amp is None:
                    raise RuntimeError("SAM 3.1 needs a GPU with bfloat16 (RTX 30 series or newer)")
                if GPU_LIMIT_GB is not None and GPU_LIMIT_GB < SAM31_MIN_GB:
                    raise RuntimeError("SAM 3.1 needs an AI memory limit of %.0f GB or more (an 8 GB card or larger); "
                                       "this one is %.1f GB" % (SAM31_MIN_GB, GPU_LIMIT_GB))
                t = time.time()
                log.info("Loading SAM 3.1 video tracker from %s ...", sam31_tracker.REPO)
                self._v31 = sam31_tracker.load(self.device)
                log.info("SAM 3.1 video tracker ready in %.1fs", time.time() - t)
            except Exception as e:
                self._v31_error = "%s: %s" % (type(e).__name__, (str(e).strip().splitlines() or [""])[0][:200])
                log.warning("SAM 3.1 unavailable (%s). Tracking with SAM 2.1 instead.", self._v31_error)
        return self._v31

    def tracker_kind(self, p) -> str:
        """The tracker: always SAM 3.1 (re-finds objects after they are fully hidden). SAM 2.1 only as the
        backup where SAM 3.1 cannot run: no bfloat16 (RTX 20 / GTX 16), AI memory limit under 5 GB
        (6 GB cards), or no SAM 3.1 download. Whatever "tracker" an older node sends is ignored."""
        return "sam31" if self.video31() is not None else "sam2"

    def use_sam3(self) -> bool:
        """True if SAM 3 is usable; otherwise the backup (Grounding DINO + SAM 2.1) is used."""
        if self.backend == "backup":
            return False
        if (self._sam3_ok is False and self.backend == "auto"
                and time.time() - self._sam3_failed_at > self.SAM3_RETRY_SECONDS):
            self._sam3_ok = None  # time to check access again
        if self._sam3_ok is None:
            try:
                self.sam()
                self._sam3_ok = True
            except Exception as e:
                if self.backend == "sam3":
                    raise
                first = (str(e).strip().splitlines() or [""])[0][:200]
                log.warning("SAM 3 unavailable (%s: %s). Using backup: Grounding DINO + SAM 2.1.",
                            type(e).__name__, first)
                self._sam3_ok = False
                self._sam3_failed_at = time.time()
        return bool(self._sam3_ok)

    def _autocast(self):
        return torch.autocast(**self.amp) if self.amp else torch.autocast("cpu", enabled=False)

    # -- inference ---------------------------------------------------------
    @staticmethod
    def _pick(order: np.ndarray, instance: int) -> list:
        if instance <= 0:
            return list(order)
        return [order[instance - 1]] if instance - 1 < len(order) else []

    def mask_text(self, img: np.ndarray, prompt: str, threshold: float, instance: int) -> np.ndarray:
        if self.use_sam3():
            return self._mask_text_sam3(img, prompt, threshold, instance)
        return self._mask_text_backup(img, prompt, threshold, instance)

    def _mask_text_backup(self, img: np.ndarray, prompt: str, threshold: float, instance: int) -> np.ndarray:
        """Grounding DINO finds boxes for the text, SAM 2.1 turns each box into a mask."""
        h, w = img.shape[:2]
        pil = Image.fromarray(img)
        dino, dproc = self.dino()
        label = prompt.lower().strip().rstrip(".")
        inputs = dproc(images=pil, text=[[label]], return_tensors="pt").to(self.device)
        with torch.inference_mode():
            out = dino(**inputs)
        res = dproc.post_process_grounded_object_detection(
            out, input_ids=inputs.input_ids, threshold=threshold, text_threshold=0.25,
            target_sizes=[(h, w)])[0]
        boxes, scores = res["boxes"], res["scores"]
        if len(boxes) == 0:
            return np.zeros((h, w), np.float32)
        order = np.argsort(-scores.float().cpu().numpy())
        sel = self._pick(order, instance)
        if not sel:
            return np.zeros((h, w), np.float32)
        sel_boxes = boxes.float().cpu()[sel].tolist()

        sam2, sproc = self.sam2()
        inputs = sproc(images=pil, input_boxes=[sel_boxes], return_tensors="pt").to(self.device)
        with torch.inference_mode(), self._autocast():
            out = sam2(**inputs, multimask_output=False)
        masks = sproc.post_process_masks(out.pred_masks.float().cpu(), inputs["original_sizes"])[0]
        return masks[:, 0].float().numpy().max(axis=0).astype(np.float32)

    def _mask_text_sam3(self, img: np.ndarray, prompt: str, threshold: float, instance: int) -> np.ndarray:
        model, proc = self.sam()
        h, w = img.shape[:2]
        inputs = proc(images=Image.fromarray(img), text=prompt, return_tensors="pt").to(self.device)
        with torch.inference_mode(), self._autocast():
            out = model(**inputs)
        res = proc.post_process_instance_segmentation(
            out, threshold=threshold, mask_threshold=0.5,
            target_sizes=inputs.get("original_sizes").tolist())[0]
        masks, scores = res["masks"], res["scores"]
        if masks is None or len(masks) == 0:
            return np.zeros((h, w), np.float32)
        masks = masks.float().cpu().numpy()
        sel = self._pick(np.argsort(-scores.float().cpu().numpy()), instance)
        if not sel:
            return np.zeros((h, w), np.float32)
        return masks[sel].max(axis=0).astype(np.float32)

    def mask_point(self, img: np.ndarray, pos, neg) -> np.ndarray:
        # SAM 3's tracker and SAM 2.1 share the same point-prompt API.
        model, proc = self.tracker() if self.use_sam3() else self.sam2()
        pts = [list(map(float, pos))] + ([list(map(float, neg))] if neg is not None else [])
        lbl = [1] + ([0] if neg is not None else [])
        inputs = proc(images=Image.fromarray(img), input_points=[[pts]], input_labels=[[lbl]],
                      return_tensors="pt").to(self.device)
        with torch.inference_mode(), self._autocast():
            out = model(**inputs, multimask_output=True)
        masks = proc.post_process_masks(out.pred_masks.float().cpu(), inputs["original_sizes"])[0]
        masks = masks[0]                      # first object -> (num_masks, H, W)
        scores = out.iou_scores[0, 0].float().cpu()
        best = int(torch.argmax(scores)) if masks.shape[0] > 1 else 0
        return masks[best].float().numpy()

    def mask_box(self, img: np.ndarray, box) -> np.ndarray:
        """Box prompt [x0, y0, x1, y1] (pixels, origin top-left) -> mask."""
        model, proc = self.tracker() if self.use_sam3() else self.sam2()
        h, w = img.shape[:2]
        x0, y0, x1, y1 = box
        x0, x1 = sorted((min(max(x0, 0), w - 1), min(max(x1, 0), w - 1)))
        y0, y1 = sorted((min(max(y0, 0), h - 1), min(max(y1, 0), h - 1)))
        if x1 - x0 < 2 or y1 - y0 < 2:
            return np.zeros((h, w), np.float32)
        inputs = proc(images=Image.fromarray(img), input_boxes=[[[float(x0), float(y0), float(x1), float(y1)]]],
                      return_tensors="pt").to(self.device)
        with torch.inference_mode(), self._autocast():
            out = model(**inputs, multimask_output=False)
        masks = proc.post_process_masks(out.pred_masks.float().cpu(), inputs["original_sizes"])[0]
        return masks[0, 0].float().numpy()

    BOX_CUT_FRACTION = 0.12   # mask along this much of a box side = cut off by the box
    BOX_GROW = 0.25           # a cut side moves out by this much of the box size (per try, 2 tries)

    @staticmethod
    def _box_cut_sides(mask: np.ndarray, box, w: int, h: int) -> str:
        """Sides of the box ("l", "t", "r", "b") the mask runs along: the object went on past the box
        (a side on the picture's border never counts)."""
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        hard = mask > 0.5
        sides = ""
        span_y, span_x = slice(max(0, y0), min(h, y1)), slice(max(0, x0), min(w, x1))
        checks = (("l", x0 > 2, hard[span_y, max(0, x0):x0 + 3].any(axis=1) if x0 > 2 else None),
                  ("r", x1 < w - 3, hard[span_y, max(0, x1 - 3):x1].any(axis=1) if x1 < w - 3 else None),
                  ("t", y0 > 2, hard[max(0, y0):y0 + 3, span_x].any(axis=0) if y0 > 2 else None),
                  ("b", y1 < h - 3, hard[max(0, y1 - 3):y1, span_x].any(axis=0) if y1 < h - 3 else None))
        for name, inside, line in checks:
            if inside and line is not None and line.size and line.mean() > Models.BOX_CUT_FRACTION:
                sides += name
        return sides

    def mask_object(self, img: np.ndarray, box, points, detail: int = 0, iou_thr: float = 0.0) -> np.ndarray:
        """One object from a box and/or click points. A box drawn tighter than the object would cut
        the mask off in a straight line along its side (and tracking would carry that line through
        the shot): such a side is moved out and the object segmented again, as long as the new mask
        is the same object (it holds the old one and is not much larger)."""
        m = self._mask_object_once(img, box, points, detail, iou_thr)
        if box is None:
            return m
        h, w = img.shape[:2]
        x0, y0, x1, y1 = [float(v) for v in box]
        for _ in range(2):
            cut = self._box_cut_sides(m, (x0, y0, x1, y1), w, h)
            if not cut:
                break
            gx, gy = self.BOX_GROW * (x1 - x0), self.BOX_GROW * (y1 - y0)
            x0 = max(0.0, x0 - gx) if "l" in cut else x0
            x1 = min(float(w), x1 + gx) if "r" in cut else x1
            y0 = max(0.0, y0 - gy) if "t" in cut else y0
            y1 = min(float(h), y1 + gy) if "b" in cut else y1
            m2 = self._mask_object_once(img, [x0, y0, x1, y1], points, detail, iou_thr)
            old, new = m > 0.5, m2 > 0.5
            if (old & new).sum() < 0.9 * old.sum() or new.sum() > 2.0 * old.sum():
                break   # another object, or ran onto the background: keep the first mask
            n, lab = cv2.connectedComponents(new.astype(np.uint8))
            keep = np.unique(lab[old & new])
            keep = keep[keep > 0]
            m = np.where(np.isin(lab, keep), m2, 0.0).astype(np.float32)
        return m

    def _mask_object_once(self, img: np.ndarray, box, points, detail: int = 0, iou_thr: float = 0.0) -> np.ndarray:
        """One object from a box and/or click points (label 1 = include, 0 = exclude).

        detail: 0 = whole object, 1 = part, 2 = sub-part (picks among SAM's 3 candidate
        masks by size). Candidates whose predicted IoU is below iou_thr are skipped.
        """
        model, proc = self.tracker() if self.use_sam3() else self.sam2()
        h, w = img.shape[:2]
        kw = {}
        if box is not None:
            x0, y0, x1, y1 = box
            x0, x1 = sorted((min(max(x0, 0), w - 1), min(max(x1, 0), w - 1)))
            y0, y1 = sorted((min(max(y0, 0), h - 1), min(max(y1, 0), h - 1)))
            if x1 - x0 >= 2 and y1 - y0 >= 2:
                kw["input_boxes"] = [[[float(x0), float(y0), float(x1), float(y1)]]]
        points = [q for q in (points or []) if 0 <= q[0] < w and 0 <= q[1] < h]
        if points:
            kw["input_points"] = [[[[float(x), float(y)] for x, y, _ in points]]]
            kw["input_labels"] = [[[int(lab) for _, _, lab in points]]]
        if not kw:
            return np.zeros((h, w), np.float32)
        multi = "input_boxes" not in kw and len(points) == 1
        inputs = proc(images=Image.fromarray(img), return_tensors="pt", **kw).to(self.device)
        with torch.inference_mode(), self._autocast():
            out = model(**inputs, multimask_output=multi)
        masks = proc.post_process_masks(out.pred_masks.float().cpu(), inputs["original_sizes"])[0][0]
        masks = masks.float().numpy()
        fg = [(x, y) for x, y, lab in points if lab == 1]
        if "input_boxes" not in kw and fg:
            # Click objects: only the pieces of a mask that touch a clicked point, never a
            # separate object elsewhere in the picture.
            masks = np.stack([self._keep_clicked(m, fg) for m in masks])
        if masks.shape[0] == 1:
            return masks[0]
        scores = out.iou_scores[0, 0].float().cpu().numpy()
        areas = masks.reshape(masks.shape[0], -1).sum(1)
        # Only candidates the model is nearly as sure of as its best guess count; a large low-score
        # candidate usually spills onto neighbouring objects. Detail level then picks by size.
        good = [k for k in range(len(scores)) if scores[k] >= max(iou_thr, scores.max() - 0.15)]
        if not good:
            good = [int(np.argmax(scores))]
        good.sort(key=lambda k: -areas[k])            # largest (whole) first
        idx = good[min(max(detail, 0), len(good) - 1)]
        return masks[idx]

    @staticmethod
    def _keep_clicked(mask: np.ndarray, fg) -> np.ndarray:
        hard = (mask > 0.5).astype(np.uint8)
        n, lab = cv2.connectedComponents(hard, connectivity=8)
        if n <= 2:
            return mask
        h, w = hard.shape
        keep = set()
        for x, y in fg:
            xi, yi = int(min(max(x, 0), w - 1)), int(min(max(y, 0), h - 1))
            win = lab[max(0, yi - 3):yi + 4, max(0, xi - 3):xi + 4]
            keep.update(int(v) for v in np.unique(win) if v)
        if not keep:
            return mask
        return np.where(np.isin(lab, list(keep)), mask, 0).astype(np.float32)

    REFINE_TILE = 640       # ViTMatte tile size: keeps GPU memory small and fixed (attention grows
    REFINE_CONTEXT = 64     # with the 4th power of the tile side); + context pixels around each tile
    refine_tile = REFINE_TILE   # lowered for one retry after "GPU memory full"

    HAIR_DENSITY = 0.3   # share of the edge band the first pass found soft = hair there

    def _face_mask(self, img: np.ndarray) -> np.ndarray:
        """Faces in the picture (text detection "face" on a 1024 px copy). Never fails the matte."""
        h, w = img.shape[:2]
        k = min(1.0, 1024.0 / max(h, w))
        try:
            small = img if k >= 1.0 else cv2.resize(img, (max(1, round(w * k)), max(1, round(h * k))),
                                                     interpolation=cv2.INTER_AREA)
            with torch.inference_mode():
                m = self.mask_text(np.ascontiguousarray(small), "face", 0.35, 0)
            if m.shape != (h, w):
                m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            return m > 0.5
        except Exception as e:
            log.warning("hair pass: face check skipped (%s)", type(e).__name__)
            return np.zeros((h, w), bool)

    def _hair_pass(self, img, hardmask, trimap, alpha, erode, dilate, r, matte_id=None):
        """Second refiner pass for hair. The AI's mask runs round the outside of loose hair and often
        takes in the background seen through it, so with the normal band the hair mass stays solid
        white (background details inside it included) and strands past the band are cut off.
        Where the first pass found much soft edge (hair, not a clean edge), everything but a deep
        core of the object becomes unknown (the core: 7% of the picture size, at least 3x Trimap
        Erode, in from the mask's edge), the band reaches 1.5x Trimap Dilate outward, and that part
        is solved again from the picture twice: at full size (sharp strands) and at half size (each
        tile sees twice as much around a strand, which tells hair from background far better).
        The full-size strands are kept only where the half-size pass also sees hair."""
        band = (trimap == 128).astype(np.float32)
        if not band.any():
            return alpha
        soft = (band > 0) & (alpha > 0.04) & (alpha < 0.96)
        sig = max(4.0, 25.0 * r)
        bb = cv2.GaussianBlur(band, (0, 0), sig)
        dens = cv2.GaussianBlur(soft.astype(np.float32), (0, 0), sig) / np.maximum(bb, 1e-3)
        seed = ((dens > self.HAIR_DENSITY) & (bb > 0.05)).astype(np.uint8)
        if not seed.any():
            return alpha
        core = max(3 * erode, int(round(0.07 * max(img.shape[:2]))))
        out = max(dilate + dilate // 2, dilate + 2)
        # Round grow / shrink by distance (a large round kernel takes seconds per frame).
        dist = lambda m: cv2.distanceTransform((m == 0).astype(np.uint8), cv2.DIST_L2, 5)
        hard = (hardmask > 0.5).astype(np.uint8)
        # The hair area spreads along the edge too: where the AI mask took in background (a fence post
        # behind the hair) the first pass saw a clean edge there, not hair.
        zone = (dist(seed) <= core) & (dist(hard) <= out) & (dist(1 - hard) <= core)
        # A face is never see-through: hair (bangs) along a face's edge would otherwise open the face up
        # too, and against a busy background the refiner can make skin half transparent.
        keep = self._face_mask(img) & (trimap == 255)
        zone &= ~keep
        grow = zone & (trimap != 128)
        if not grow.any():
            return alpha
        tri2 = trimap.copy()
        tri2[grow] = 128
        net = self.hair_net()
        a2 = self.refine_trimap(img, tri2, net=net)
        h, w = tri2.shape
        if max(h, w) >= 2 * self.refine_tile:
            hs = (max(1, w // 2), max(1, h // 2))
            ah = self.refine_trimap(cv2.resize(img, hs, interpolation=cv2.INTER_AREA),
                                    cv2.resize(tri2, hs, interpolation=cv2.INTER_NEAREST), net=net)
            ah = cv2.resize(ah, (w, h), interpolation=cv2.INTER_LINEAR)
            # x2 and a 7 px reach: a thin strand is fainter at half size, background is near 0 there.
            cap = np.clip(2.0 * cv2.dilate(ah, np.ones((7, 7), np.uint8)), 0.0, 1.0)
            a2 = np.minimum(a2, cap)
        a2 = np.where(keep, alpha, a2)
        # Blend into the first pass over a soft seam so the hair area has no edge of its own.
        wz = cv2.GaussianBlur(zone.astype(np.float32), (0, 0), max(2.0, out / 3.0))
        return (a2 * wz + alpha * (1.0 - wz)).astype(np.float32)

    @staticmethod
    def make_trimap(mask: np.ndarray, erode: int, dilate: int, preblur: bool) -> np.ndarray:
        m = mask.astype(np.float32)
        if preblur:
            m = cv2.GaussianBlur(m, (0, 0), 2.0)
        hard = (m > 0.5).astype(np.uint8)
        fg = cv2.erode(hard, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode + 1,) * 2)) if erode > 0 else hard
        maybe = cv2.dilate(hard, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate + 1,) * 2)) if dilate > 0 else hard
        trimap = np.full(hard.shape, 128, np.uint8)
        trimap[fg == 1] = 255
        trimap[maybe == 0] = 0
        return trimap

    def refine(self, img: np.ndarray, mask: np.ndarray, edge: int) -> np.ndarray:
        return self.refine_trimap(img, self.make_trimap(mask, edge, edge, False))

    def refine_trimap(self, img: np.ndarray, trimap: np.ndarray, matte_id=None, net=None) -> np.ndarray:
        """ViTMatte on the uncertain edge band only, in fixed-size tiles.

        Whole-frame ViTMatte needs memory that grows much faster than the frame
        (a 4K frame asked for ~75 GB), which spills into system RAM and freezes the PC.
        """
        model, proc = net if net is not None else self.vitmatte(matte_id)
        alpha = (trimap == 255).astype(np.float32)
        unknown = trimap == 128
        ys, xs = np.nonzero(unknown)
        if len(ys) == 0:
            return alpha
        h, w = trimap.shape
        # Tiles overlap by a quarter and are blended with ramps, so where two tiles solved the edge a
        # little differently there is no seam (a straight line that is not in the picture).
        tile = self.refine_tile
        ov = max(32, tile // 4)
        step = tile - ov
        ramp = ov / 2.0
        acc = np.zeros((h, w), np.float32)
        wsum = np.zeros((h, w), np.float32)

        def starts(lo, hi, size):
            if hi - lo <= tile or size <= tile:
                return [max(0, min(lo - (tile - (hi - lo)) // 2, size - tile))]
            out = list(range(max(0, lo - ov // 2), hi, step))
            return [max(0, min(v, size - tile)) for v in out]

        for ty0 in sorted(set(starts(int(ys.min()), int(ys.max()) + 1, h))):
            for tx0 in sorted(set(starts(int(xs.min()), int(xs.max()) + 1, w))):
                ty1, tx1 = min(h, ty0 + tile), min(w, tx0 + tile)
                if not unknown[ty0:ty1, tx0:tx1].any():
                    continue
                th, tw = ty1 - ty0, tx1 - tx0
                # Mirror the picture to a multiple of 32 (the model's padding would be black).
                ph, pw = (-th) % 32, (-tw) % 32
                ti = cv2.copyMakeBorder(np.ascontiguousarray(img[ty0:ty1, tx0:tx1]), 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
                tt = cv2.copyMakeBorder(np.ascontiguousarray(trimap[ty0:ty1, tx0:tx1]), 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
                inputs = proc(images=Image.fromarray(ti), trimaps=Image.fromarray(tt),
                              return_tensors="pt").to(self.device)
                with torch.inference_mode(), self._autocast():
                    a = model(**inputs).alphas
                a = a[0, 0, :th, :tw].float().cpu().numpy()
                # Weight: rises from a tile's inner sides (never from the picture's border).
                wy = np.ones(th, np.float32)
                wx = np.ones(tw, np.float32)
                d = np.arange(th, dtype=np.float32)
                if ty0 > 0:
                    wy = np.minimum(wy, (d + 1) / ramp)
                if ty1 < h:
                    wy = np.minimum(wy, (th - d) / ramp)
                d = np.arange(tw, dtype=np.float32)
                if tx0 > 0:
                    wx = np.minimum(wx, (d + 1) / ramp)
                if tx1 < w:
                    wx = np.minimum(wx, (tw - d) / ramp)
                wt = np.clip(wy, 1e-3, 1.0)[:, None] * np.clip(wx, 1e-3, 1.0)[None, :]
                acc[ty0:ty1, tx0:tx1] += a * wt
                wsum[ty0:ty1, tx0:tx1] += wt
        solved = unknown & (wsum > 0)
        alpha[solved] = acc[solved] / wsum[solved]
        return np.clip(alpha, 0.0, 1.0)

    # ---------------------------------------------------------------- multi-object scenes
    def _prep(self, img: np.ndarray, p: dict, planes: dict):
        H, W = img.shape[:2]
        work = int(p.get("working_size", 1920))
        s = min(1.0, work / max(H, W))
        sw, sh = max(1, round(W * s)), max(1, round(H * s))
        small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA) if s < 1.0 else img
        small_planes = {k: (cv2.resize(v, (sw, sh), interpolation=cv2.INTER_AREA) if s < 1.0 else v)
                        for k, v in planes.items()}
        return small, small_planes, s

    def _locked(self, is_cancelled, fn, keep=None):
        """Run fn under the model lock. On "out of GPU memory": free what can be rebuilt (other
        tracking sessions, caches), retry once with smaller refiner tiles, and only then give up."""
        with self.lock:
            if is_cancelled():
                raise ConnectionAbortedError("cancelled by host")
            try:
                return fn()
            except torch.cuda.OutOfMemoryError:
                pass
            self._free_gpu(keep)
            log.warning("GPU memory full: freed caches, retrying with %d px refiner tiles", self.REFINE_TILE // 2)
            self.refine_tile = self.REFINE_TILE // 2
            try:
                return fn()
            except torch.cuda.OutOfMemoryError:
                self._free_gpu(None)
                raise MemoryError("GPU memory full. Lower 'Working Size' or 'Trimap Dilate', use fewer "
                                  "objects, or close other GPU-heavy apps.")
            finally:
                self.refine_tile = self.REFINE_TILE

    def _free_gpu(self, keep=None):
        """Drop every tracking session except `keep` and the caches, then return memory to the pool."""
        for k in [k for k in self._tracks if k != keep]:
            self._tracks.pop(k, None)
        for ck in [ck for ck in self._alpha_cache if ck[0] != keep]:
            del self._alpha_cache[ck]
        self._mask_cache.clear()
        gc.collect()
        if str(self.device).startswith("cuda"):
            torch.cuda.empty_cache()

    def process_objects(self, img: np.ndarray, p: dict, planes: dict, is_cancelled=lambda: False):
        """mode "objects": several box/point/text objects (+ optional mask inputs) -> one matte.

        Returns (alpha float32 HxW, trimap uint8 HxW or None, labels uint8 HxW or None, meta).
        """
        small, small_planes, s = self._prep(img, p, planes)
        img_key = hashlib.sha1(small.tobytes()).hexdigest()

        def run():
            masks = self._object_masks(small, p, small_planes, s, img_key, visible_only=True)
            order = {str(ob.get("id", i)): i + 1 for i, ob in enumerate(p.get("objects", []))}
            coarse = np.zeros(small.shape[:2], np.float32)
            label_masks, boxes = [], {}
            for oid, m in masks.items():
                mf = np.asarray(m, np.float32)
                coarse = np.maximum(coarse, mf)
                label_masks.append((min(255, order.get(str(oid), 255)), mf))
                ys, xs = np.nonzero(mf > 0.5)
                boxes[str(oid)] = None if len(ys) == 0 else [round(float(xs.min()) / s, 2), round(float(ys.min()) / s, 2),
                                                             round(float(xs.max() + 1) / s, 2), round(float(ys.max() + 1) / s, 2)]
            alpha, tri, lab = self._finish(img, small, coarse, p, small_planes, s, label_masks)
            return alpha, tri, lab, {"boxes": boxes}
        return self._locked(is_cancelled, run)

    def _cached_mask(self, key: str, fn):
        m = self._mask_cache.get(key)
        if m is None:
            m = fn()
            self._mask_cache[key] = m
            while len(self._mask_cache) > 32:
                self._mask_cache.popitem(last=False)
        else:
            self._mask_cache.move_to_end(key)
        return m

    def _object_masks(self, small, p, planes, s, img_key, visible_only: bool) -> dict:
        """Coarse mask (working size, float 0..1) per object id; "mp" = the Mask Prompt input."""
        detail = int(p.get("detail", 0))
        score_thr = float(p.get("score_threshold", 0.4))
        iou_thr = float(p.get("iou_threshold", 0.0))
        out = {}
        for i, ob in enumerate(p.get("objects", [])):
            if visible_only and not ob.get("visible", True):
                continue
            oid = int(ob.get("id", i))
            t = ob.get("type", "box")
            spec_ob = {k: v for k, v in ob.items() if k != "visible"}
            spec = json.dumps({"o": spec_ob, "d": detail, "st": score_thr, "it": iou_thr, "s": s}, sort_keys=True)
            key = hashlib.sha1((img_key + spec).encode()).hexdigest()
            if t == "text":
                prompt = (ob.get("text") or "").strip()
                if not prompt:
                    continue
                out[oid] = self._cached_mask(key, lambda: self.mask_text(small, prompt, score_thr, int(ob.get("instance", 0))))
            else:
                box = ob.get("box") if t == "box" else None
                box = [c * s for c in box] if box else None
                pts = [(x * s, y * s, int(l)) for x, y, l in ob.get("points", [])]
                if box is None and not any(l == 1 for _, _, l in pts):
                    continue
                out[oid] = self._cached_mask(key, lambda: self.mask_object(small, box, pts, detail, iou_thr))

        # Mask Prompt input: its bounding box (+ one point deep inside) becomes another object.
        mp = planes.get("prompt")
        if mp is not None and (mp > 127).any():
            hard = (mp > 127).astype(np.uint8)
            ys, xs = np.nonzero(hard)
            dist = cv2.distanceTransform(hard, cv2.DIST_L2, 5)
            cy, cx = np.unravel_index(int(np.argmax(dist)), dist.shape)
            box = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
            key = hashlib.sha1((img_key + "mp" + hashlib.sha1(mp.tobytes()).hexdigest()
                                + str((detail, iou_thr))).encode()).hexdigest()
            out["mp"] = self._cached_mask(key, lambda: self.mask_object(small, box, [(float(cx), float(cy), 1)], 0, iou_thr))
        return out

    @staticmethod
    def _snap_to_border(m: np.ndarray) -> np.ndarray:
        """The AI's mask often stops a few pixels short of the picture's border where the object goes
        on out of frame; the refiner then saw an edge there and drew a soft line along the border.
        A mask within 0.6% of the frame size of a border is carried out to it."""
        h, w = m.shape
        k = max(2, int(round(0.006 * max(h, w))))
        if h <= 2 * k + 2 or w <= 2 * k + 2 or not (m > 0.5).any():
            return m
        m = m.copy()
        m[:k] = np.maximum(m[:k], m[k][None, :])
        m[h - k:] = np.maximum(m[h - k:], m[h - k - 1][None, :])
        m[:, :k] = np.maximum(m[:, :k], m[:, k][:, None])
        m[:, w - k:] = np.maximum(m[:, w - k:], m[:, w - k - 1][:, None])
        return m

    @staticmethod
    def _premask(coarse, p, s):
        """Pre Processing of the rough mask (working size): binarize, remove specks, fill holes,
        smooth the outline, shrink / grow. Areas and lengths arrive in source pixels."""
        thr = min(254.5, max(0.5, float(p.get("bin_threshold", 127.5)))) / 255.0
        hard = (coarse > thr).astype(np.uint8)
        if not hard.any():
            return hard.astype(np.float32)
        area = s * s
        spr = float(p.get("remove_sprinkles", 0)) * area
        if spr >= 1:
            n, lab, st, _ = cv2.connectedComponentsWithStats(hard, connectivity=8)
            if n > 2:
                ar = st[:, cv2.CC_STAT_AREA]
                keep = (ar >= spr).astype(np.uint8)
                keep[0] = 0
                keep[1 + int(np.argmax(ar[1:]))] = 1   # never remove the main piece
                hard = keep[lab]
        holes = float(p.get("fill_holes", 0)) * area
        if holes >= 1:
            n, lab, st, _ = cv2.connectedComponentsWithStats((1 - hard).astype(np.uint8), connectivity=4)
            h, w = hard.shape
            x, y, bw, bh, ar = (st[:, i] for i in range(5))
            fill = (ar < holes) & (x > 0) & (y > 0) & (x + bw < w) & (y + bh < h)
            fill[0] = False                              # label 0 = the mask itself
            if fill.any():
                hard = np.maximum(hard, fill.astype(np.uint8)[lab])
        sm = float(p.get("edge_smooth", 0)) * s
        if sm >= 0.5:
            hard = (cv2.GaussianBlur(hard.astype(np.float32), (0, 0), sm) > 0.5).astype(np.uint8)
        grow = float(p.get("mask_grow", p.get("shrink_grow", 0))) * s
        if abs(grow) >= 0.5:
            r = int(round(abs(grow)))
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
            hard = cv2.dilate(hard, k) if grow > 0 else cv2.erode(hard, k)
        return hard.astype(np.float32)

    @staticmethod
    def _guided(guide, src, r, eps):
        """Guided filter (He et al.): the matte follows the edges of `guide` (grey 0..1)."""
        k = (2 * r + 1, 2 * r + 1)

        def mean(x):
            return cv2.boxFilter(x, -1, k, borderType=cv2.BORDER_REFLECT)
        mi, mp = mean(guide), mean(src)
        a = (mean(guide * src) - mi * mp) / (mean(guide * guide) - mi * mi + eps)
        b = mp - a * mi
        return np.clip(mean(a) * guide + mean(b), 0.0, 1.0).astype(np.float32)

    def _finish(self, img, small, coarse, p, planes, s, label_masks=None, ma2=None):
        """Coarse mask (working size) -> pre processing -> trimap -> ViTMatte -> post -> full-size alpha.

        The edge refiner works on the source pixels (up to refine_size on the long side), not on the
        working-size copy, so hair and soft edges of 4K plates keep their detail.
        labels: per pixel, which object the matte belongs to (1 = first object in the request's list,
        255 = a mask input, 0 = none), so the host can colour each object's matte.
        """
        H, W = img.shape[:2]
        sh, sw = small.shape[:2]
        # Refiner Direct input: used as-is as the coarse mask (skips SAM for it).
        md = planes.get("direct")
        if md is not None:
            coarse = np.maximum(coarse, md.astype(np.float32) / 255.0)
        pre = self._snap_to_border(self._premask(coarse, p, s))

        rmax = float(p.get("refine_size", 0) or 0)
        r = max(s, min(1.0, rmax / max(H, W))) if rmax > 0 else s
        if r > s + 1e-6:
            rw, rh = max(1, round(W * r)), max(1, round(H * r))
            rimg = img if (rw, rh) == (W, H) else cv2.resize(img, (rw, rh), interpolation=cv2.INTER_AREA)
            rpre = (cv2.resize(pre, (rw, rh), interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.float32)
        else:
            rimg, rpre, r = small, pre, s
        erode = max(0, int(round(float(p.get("erode", 5)) * r)))
        dilate = max(0, int(round(float(p.get("dilate", 20)) * r)))
        trimap = self.make_trimap(rpre, erode, dilate, bool(p.get("preblur", False)))
        # Detail Mask input (a Roto around an area): only the details inside it are matted and output.
        # Inside it the refiner solves every pixel from the image (the rough AI mask would fill the gaps
        # between hair strands); outside it the normal trimap stays as context and the output is cut to 0.
        dm = planes.get("detail")
        dmr = None
        if dm is not None:
            dmr = dm.astype(np.float32) / 255.0
            if dmr.shape != rpre.shape:
                dmr = cv2.resize(dmr, (rpre.shape[1], rpre.shape[0]), interpolation=cv2.INTER_LINEAR)
            trimap = np.where(dmr > 0.02, 128, trimap).astype(np.uint8)
        has_obj = bool((rpre > 0.5).any())
        if not has_obj and dmr is None:
            alpha = np.zeros(rpre.shape, np.float32)
        elif has_obj and self.use_ma2(p):
            # MatAnyone 2 makes the matte. The object SAM tracks keeps it in place: inside the trimap's
            # white it stays 1, and it fades out 3x Trimap Dilate outside the object (wider than the
            # band: its loose hair reaches further), so it cannot drift onto other people.
            a2 = ma2 if ma2 is not None and ma2.shape == small.shape[:2] else self._ma2_single(small, pre)
            if a2.shape != trimap.shape:
                a2 = cv2.resize(a2, (trimap.shape[1], trimap.shape[0]), interpolation=cv2.INTER_LINEAR)
            reach = max(3 * dilate, int(round(0.02 * max(trimap.shape))))
            hard = (rpre > 0.5).astype(np.uint8)
            near = cv2.dilate(hard, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1,) * 2))
            keep = cv2.GaussianBlur(near.astype(np.float32), (0, 0), max(1.0, reach / 4.0))
            alpha = np.where(trimap == 255, 1.0, a2 * keep).astype(np.float32)
        elif p.get("refine", True):
            alpha = self.refine_trimap(rimg, trimap, self.matte_for(p))
            if dmr is None and has_obj and p.get("hair_pass", True):
                alpha = self._hair_pass(rimg, rpre, trimap, alpha, erode, dilate, r, self.matte_for(p))
        else:
            alpha = rpre.copy()
        if dmr is not None:
            alpha = alpha * dmr     # nothing outside the Detail Mask; its soft edge is kept

        # Post processing at the refine resolution.
        gr = float(p.get("guided_radius", 0)) * r
        if gr >= 0.5 and alpha.any():
            guide = cv2.cvtColor(rimg, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
            alpha = self._guided(guide, alpha, max(1, int(round(gr))), max(1e-6, float(p.get("guided_eps", 0.001))))
        feather = float(p.get("feather", 0)) * r
        if feather > 0.1:
            alpha = cv2.GaussianBlur(alpha, (0, 0), feather)

        if alpha.shape != (H, W):
            alpha = cv2.resize(alpha, (W, H), interpolation=cv2.INTER_LINEAR)
        alpha = np.ascontiguousarray(np.clip(alpha, 0, 1), dtype=np.float32)
        tri = None
        if p.get("want_trimap"):
            tri = trimap if trimap.shape == (H, W) else cv2.resize(trimap, (W, H), interpolation=cv2.INTER_NEAREST)
            tri = np.ascontiguousarray(tri, dtype=np.uint8)
        lab = None
        if p.get("want_labels"):
            lm = list(label_masks or [])
            if md is not None:
                lm.append((255, md.astype(np.float32) / 255.0))
            if lm:
                sig = max(1.5, float(p.get("dilate", 20)) * s / 2.0)
                stack = np.stack([cv2.GaussianBlur(np.asarray(m, np.float32), (0, 0), sig) for _, m in lm])
                idx, best = stack.argmax(0), stack.max(0)
                labs = np.array([l for l, _ in lm], np.uint8)
                lab = np.where(best > 1e-3, labs[idx], 0).astype(np.uint8)
            else:
                lab = np.zeros((sh, sw), np.uint8)
            if lab.shape != (H, W):
                lab = cv2.resize(lab, (W, H), interpolation=cv2.INTER_NEAREST)
            lab = np.ascontiguousarray(lab)
        return alpha, tri, lab

    # ---------------------------------------------------------------- tracking
    MAX_TRACK_SESSIONS = 2      # scenes kept in memory (each: masks of every tracked frame as PNG)
    TRACK_MEMORY_FRAMES = 16    # recent frames of tracker state kept on the GPU
    ALPHA_CACHE = 6             # finished (unstabilized) frames kept for edge stabilization
    FINISH_KEYS = ("erode", "dilate", "preblur", "refine", "shrink_grow", "feather", "working_size",
                   "want_trimap", "want_labels", "bin_threshold", "remove_sprinkles", "fill_holes", "edge_smooth",
                   "mask_grow", "refine_size", "guided_radius", "guided_eps", "refiner")

    def process_track(self, img: np.ndarray, p: dict, planes: dict, is_cancelled=lambda: False):
        """mode "track": masks follow the objects from the init frame, one frame at a time.

        Returns ("need", frame)            -> send that frame first (frames must arrive in order)
                ("stepped", None)          -> step request done (no image returned)
                ("done", (alpha, tri, labels, meta))
        """
        small, small_planes, s = self._prep(img, p, planes)
        h = hashlib.sha1(small.tobytes()).hexdigest()
        p = dict(p)
        with self.lock:
            kind = self.tracker_kind(p)
        p["tracker"] = kind
        if kind != "sam2":
            p["session"] = "%s|%s" % (p.get("session"), kind)
        return self._locked(is_cancelled, lambda: self._track_locked(img, small, small_planes, s, h, p),
                            keep=str(p.get("session")))

    def _track_locked(self, img, small, planes, s, h, p):
        key, f, init = str(p["session"]), int(p["frame"]), int(p["init"])
        sess = self._tracks.get(key)
        if sess is not None and f in sess.frames and sess.frames[f]["hash"] != h:
            log.info("track %s: frame %d changed upstream, starting over", key[:8], f)
            self._drop_track(key)
            sess = None
        corr = self._parse_corrections(p, s, init)
        if sess is not None and f not in sess.frames and f != init:
            d = 1 if f > init else -1
            if (f - init) * d <= (sess.last[d] - init) * d:
                log.info("track %s: frame %d was dropped (Tracked Mask RAM), starting over", key[:8], f)
                self._drop_track(key)
                sess = None
        if sess is None:
            if f != init:
                return "need", init
            sess = self._new_track(key, init, img, small, p, planes, s, h)
            sess.corr = corr
        else:
            self._tracks.move_to_end(key)
            if sess.corr != corr:
                self._apply_corrections(sess, corr)

        if f not in sess.frames:
            d = 1 if f > init else -1
            nxt = sess.last[d] + d
            if f != nxt:
                return "need", nxt
            self._track_step(sess, d, f, img, small, s, h, p)

        visible = {str(ob.get("id", i)) for i, ob in enumerate(p.get("objects", [])) if ob.get("visible", True)}
        visible.add("mp")
        if self.use_ma2(p):
            need = self._ma2_track(sess, f, small, p, visible, s)
            if need is not None:
                return "need", need
        # The mask inputs' pixels are part of the key: an edited Roto must not give a cached frame.
        plane_sums = sorted((k, hashlib.sha1(np.ascontiguousarray(v).tobytes()).hexdigest()) for k, v in planes.items())
        fkey = hashlib.sha1(json.dumps([{k: p.get(k) for k in self.FINISH_KEYS}, sorted(visible),
                                        plane_sums], sort_keys=True).encode()).hexdigest()
        if p.get("step"):
            if p.get("stabilize") and sess.warm == f:   # the previous frame, asked for below
                self._unstabilized(sess, f, img, small, planes, s, p, visible, fkey)
                sess.warm = None
            return "stepped", None

        alpha, tri, lab, gray = self._unstabilized(sess, f, img, small, planes, s, p, visible, fkey)
        alpha = alpha.astype(np.float32)
        if p.get("stabilize") and f != sess.init:
            prev = f - (1 if f > sess.init else -1)
            pe = self._alpha_cache.get((key, prev, fkey))
            if pe is None:
                sess.warm = prev
                return "need", prev
            alpha = self._stabilize(alpha, gray, pe[0], pe[3], p)

        boxes = {oid: None if b is None else [round(c / s, 2) for c in b]
                 for oid, b in sess.frames[f]["boxes"].items()}
        H, W = img.shape[:2]
        crops = [c for c in sess.frames[f].get("crops", {}).values() if c and list(c) != [0, 0, W, H]]
        lo, hi = sess.last[-1], sess.last[1]
        self._enforce_ram(key, f, float(p.get("mask_ram_gb", 0) or 0))
        return "done", (alpha, tri, lab, {"boxes": boxes, "range": [lo, hi], "frame": f, "crops": crops})

    @staticmethod
    def _parse_corrections(p, s, init):
        """Correction keys from the plugin: a box the user set for one object on one tracked frame."""
        out = {}
        for c in p.get("corrections", []) or []:
            try:
                fr, oid, b = int(c["frame"]), str(c["id"]), [float(v) * s for v in c["box"]]
            except (KeyError, TypeError, ValueError):
                continue
            if fr != init and b[2] - b[0] >= 2 and b[3] - b[1] >= 2:
                out.setdefault(fr, {})[oid] = b
        return out

    def _apply_corrections(self, sess, new):
        """Corrections changed: re-track from the first changed frame on each side of the init frame."""
        changed = {fr for fr in set(sess.corr) | set(new) if sess.corr.get(fr) != new.get(fr)}
        for d in (1, -1):
            fs = [fr for fr in changed if (fr - sess.init) * d > 0]
            if not fs:
                continue
            first = min(fs, key=lambda fr: abs(fr - sess.init))
            if (sess.last[d] - first) * d >= 0:
                log.info("track %s: correction at frame %d, re-tracking from there", sess.key[:8], first)
                self._rewind(sess, d, first)
        sess.corr = new

    def _rewind(self, sess, d, first):
        """Forget frames `first` and beyond (direction d), so tracking resumes from first - d."""
        k = abs(first - sess.init)              # tracker frame index of `first`
        for fr in [fr for fr in sess.frames if (fr - first) * d >= 0]:
            del sess.frames[fr]
        for ck in [ck for ck in self._alpha_cache if ck[0] == sess.key and (ck[1] - first) * d >= 0]:
            del self._alpha_cache[ck]
        prev_crops = sess.frames.get(first - d, {}).get("crops", {})
        for gi, g in enumerate(sess.groups):
            if g.streams.get(d) is None:
                continue
            if g.kind == "sam31":
                g.streams[d].forget_from(k)
            for idx in range(k, g.count[d]) if g.kind == "sam2" else ():
                self._forget(g.streams[d], idx)
            g.count[d] = min(g.count[d], k)
            if prev_crops.get(gi):
                g.crop[d] = list(prev_crops[gi])
        sess.last[d] = first - d
        # MatAnyone 2 cannot step back: that side starts again from the init frame.
        if d in sess.ma2:
            del sess.ma2[d]
            for fr in [fr for fr in sess.ma2_alpha if (fr - sess.init) * d > 0]:
                del sess.ma2_alpha[fr]

    @staticmethod
    def _forget(vs, idx):
        """Remove everything a tracker stream holds for frame index `idx`."""
        vs.processed_frames.pop(idx, None)
        for per_obj in vs.output_dict_per_obj.values():
            per_obj["non_cond_frame_outputs"].pop(idx, None)
            per_obj["cond_frame_outputs"].pop(idx, None)
        for per_obj in vs.frames_tracked_per_obj.values():
            per_obj.pop(idx, None)
        for name in ("point_inputs_per_obj", "mask_inputs_per_obj"):
            for per_obj in getattr(vs, name, {}).values():
                per_obj.pop(idx, None)
        # Image features are cached by frame index: the frame comes back with a new crop, so drop them.
        if getattr(vs, "cache", None) is not None:
            vs.cache.clear_all()

    def _enforce_ram(self, key, f, budget_gb):
        """Tracked Mask RAM: keep stored masks under the budget. Older scenes go first, then the
        current scene's frames farthest from `f` (never its init frame or the two ends it tracks from)."""
        if budget_gb <= 0:
            return
        budget = budget_gb * 2**30

        def used():
            n = sum(len(v) for ss in self._tracks.values() for fr in ss.frames.values()
                    for v in fr["masks"].values())
            n += sum(len(v) for ss in self._tracks.values() for v in ss.ma2_alpha.values())
            return n + sum(e[0].nbytes + (e[1].nbytes if e[1] is not None else 0) +
                           (e[2].nbytes if e[2] is not None else 0) for e in self._alpha_cache.values())

        while used() > budget and len(self._tracks) > 1:
            old = next(k for k in self._tracks if k != key)
            log.info("Tracked Mask RAM: dropping scene %s", old[:8])
            self._drop_track(old)
        sess = self._tracks.get(key)
        if sess is None or used() <= budget:
            return
        for ck in [ck for ck in self._alpha_cache if ck[1] != f]:
            del self._alpha_cache[ck]
        keep = {sess.init, sess.last[1], sess.last[-1], f}
        for fr in sorted(sess.frames, key=lambda x: -abs(x - f)):
            if used() <= budget:
                break
            if fr not in keep:
                del sess.frames[fr]
                sess.ma2_alpha.pop(fr, None)

    def _unstabilized(self, sess, f, img, small, planes, s, p, visible, fkey):
        """Finished matte of a tracked frame (cached): (alpha f16, trimap, labels, small RGB thumbnail)."""
        ck = (sess.key, f, fkey)
        hit = self._alpha_cache.get(ck)
        if hit is not None:
            self._alpha_cache.move_to_end(ck)
            return hit
        coarse, label_masks = self._coarse_from_record(sess.frames[f], small.shape[:2], p, visible)
        ma2 = None
        if self.use_ma2(p) and f in sess.ma2_alpha:
            ma2 = cv2.imdecode(np.frombuffer(sess.ma2_alpha[f], np.uint8), cv2.IMREAD_GRAYSCALE)
            ma2 = ma2.astype(np.float32) / 255.0
        alpha, tri, lab = self._finish(img, small, coarse, p, planes, s, label_masks, ma2=ma2)
        g = small  # colour thumbnail: a change of hue at equal brightness is still motion
        k = 1.0  # full working size: fine hair must be visible to the motion estimate
        if k < 1.0:
            g = cv2.resize(g, (max(1, round(g.shape[1] * k)), max(1, round(g.shape[0] * k))),
                           interpolation=cv2.INTER_AREA)
        entry = (alpha.astype(np.float16), tri, lab, g)
        self._alpha_cache[ck] = entry
        while len(self._alpha_cache) > self.ALPHA_CACHE:
            self._alpha_cache.popitem(last=False)
        return entry

    @staticmethod
    def _stabilize(cur, thumb, prev_alpha, prev_thumb, p):
        """Less edge flicker: blend with the previous frame's matte, moved along the picture's motion
        (optical flow). Where the motion cannot be followed (the warped picture does not match), the
        current matte is kept as it is, so nothing smears."""
        prev_alpha = prev_alpha.astype(np.float32)
        if prev_alpha.shape != cur.shape or prev_thumb.shape != thumb.shape:
            return cur
        strength = min(1.0, max(0.0, float(p.get("stab_strength", 60)) / 100.0))
        sens = min(1.0, max(0.0, float(p.get("stab_motion", 40)) / 100.0))
        if strength <= 0:
            return cur
        g1 = cv2.cvtColor(thumb, cv2.COLOR_RGB2GRAY) if thumb.ndim == 3 else thumb
        g0 = cv2.cvtColor(prev_thumb, cv2.COLOR_RGB2GRAY) if prev_thumb.ndim == 3 else prev_thumb
        th, tw = g1.shape
        try:
            flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(g1, g0, None)
        except cv2.error:
            flow = np.zeros((th, tw, 2), np.float32)
        gx, gy = np.meshgrid(np.arange(tw, dtype=np.float32), np.arange(th, dtype=np.float32))
        mx, my = gx + flow[..., 0], gy + flow[..., 1]
        warped = cv2.remap(prev_thumb, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        diff = cv2.absdiff(thumb, warped)
        if diff.ndim == 3:
            diff = diff.max(axis=2)
        diff = cv2.GaussianBlur(diff.astype(np.float32), (0, 0), 1.5)
        conf = 1.0 - np.clip(diff / (40.0 - 37.0 * sens), 0.0, 1.0)
        H, W = cur.shape
        kx, ky = W / tw, H / th
        fx = cv2.resize((mx + 0.5) * kx - 0.5, (W, H), interpolation=cv2.INTER_LINEAR)
        fy = cv2.resize((my + 0.5) * ky - 0.5, (W, H), interpolation=cv2.INTER_LINEAR)
        moved = cv2.remap(prev_alpha, fx, fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        w = (0.85 * strength) * cv2.resize(conf, (W, H), interpolation=cv2.INTER_LINEAR)
        # Where the motion points outside the picture there is no previous matte: keep the current one
        # (blending with black there drew lines along the frame's border).
        inside = (fx >= 0) & (fx <= W - 1) & (fy >= 0) & (fy <= H - 1)
        w = np.where(inside, w, 0.0)
        return np.ascontiguousarray(cur * (1.0 - w) + moved * w, dtype=np.float32)

    def _ma2_track(self, sess, f, small, p, visible, s):
        """Refiner Model = MatAnyone 2 while tracking: its streams start from the init frame's mask and
        follow the frames in order, one stream per direction. Returns a frame that must come first, or
        None when frame f has its MatAnyone 2 matte."""
        sig = json.dumps([sorted(visible), {k: p.get(k) for k in self.MA2_KEYS}], sort_keys=True)
        if sess.ma2_sig != sig:        # other objects shown, or the starting mask changed: start again
            sess.ma2, sess.ma2_init, sess.ma2_alpha, sess.ma2_sig = {}, None, {}, sig
        if f in sess.ma2_alpha:
            return None
        init = sess.init
        if sess.ma2_init is None:
            if f != init:
                return init
            coarse, _ = self._coarse_from_record(sess.frames[init], small.shape[:2], p, visible)
            sess.ma2_init = (small.copy(), self._premask(coarse, p, s))

        def start(d):
            proc = self._ma2_stream()
            a = self._ma2_frame(proc, *sess.ma2_init)
            sess.ma2[d] = {"proc": proc, "last": init}
            for fr in [fr for fr in sess.ma2_alpha if (fr - init) * d > 0]:
                del sess.ma2_alpha[fr]
            return a

        if f == init:
            a = start(1) if 1 not in sess.ma2 else self._ma2_frame(self._ma2_stream(), *sess.ma2_init)
            self._ma2_store(sess, f, a)
            return None
        d = 1 if f > init else -1
        st = sess.ma2.get(d)
        if st is None:
            start(d)
            st = sess.ma2[d]
        nxt = st["last"] + d
        if (f - nxt) * d > 0:          # frames in between first, in order
            return nxt
        if f != nxt:                   # behind the stream (its matte was dropped): restart this side
            log.info("track %s: MatAnyone 2 restarts from the init frame (%s side)", sess.key[:8],
                     "forward" if d > 0 else "backward")
            start(d)
            if f != init + d:
                return init + d
        a = self._ma2_frame(sess.ma2[d]["proc"], small)
        sess.ma2[d]["last"] = f
        self._ma2_store(sess, f, a)
        return None

    @staticmethod
    def _ma2_store(sess, f, a):
        ok, png = cv2.imencode(".png", (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))
        if ok:
            sess.ma2_alpha[f] = png.tobytes()

    @staticmethod
    def _coarse_from_record(fr, shape, p, visible):
        order = {str(ob.get("id", i)): i + 1 for i, ob in enumerate(p.get("objects", []))}
        coarse = np.zeros(shape, np.float32)
        label_masks = []
        for oid, png in fr["masks"].items():
            if oid not in visible:
                continue
            m = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
            if m.shape != shape:
                m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
            mf = m.astype(np.float32) / 255.0
            coarse = np.maximum(coarse, mf)
            label_masks.append((min(255, order.get(oid, 255)), mf))
        return coarse, label_masks

    def _drop_track(self, key):
        self._tracks.pop(key, None)
        for ck in [k for k in self._alpha_cache if k[0] == key]:
            del self._alpha_cache[ck]
        if str(self.device).startswith("cuda"):
            torch.cuda.empty_cache()

    @staticmethod
    def _mask_record(masks: dict, h: str) -> dict:
        rec = {"hash": h, "masks": {}, "boxes": {}}
        for oid, m in masks.items():
            hard = (np.asarray(m) > 0.5).astype(np.uint8)
            rec["masks"][str(oid)] = cv2.imencode(".png", hard * 255)[1].tobytes()
            ys, xs = np.nonzero(hard)
            rec["boxes"][str(oid)] = (None if len(ys) == 0 else
                                      [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)])
        return rec

    @staticmethod
    def _crop(boxes, s, W, H, p, prev):
        """Tracker crop (full-res pixels) around `boxes` (working-size pixels), see Tracking Options."""
        if p.get("crop_mode", "union") == "off" or not boxes:
            return prev or [0, 0, W, H]
        bx0 = min(b[0] for b in boxes) / s
        by0 = min(b[1] for b in boxes) / s
        bx1 = max(b[2] for b in boxes) / s
        by1 = max(b[3] for b in boxes) / s
        pad = max(bx1 - bx0, by1 - by0) * float(p.get("crop_pad", 50)) / 100.0 + float(p.get("edge_pad", 20)) / s
        x0, y0, x1, y1 = bx0 - pad, by0 - pad, bx1 + pad, by1 + pad
        cw, ch = x1 - x0, y1 - y0
        lim = max(1.0, float(p.get("crop_aspect", 1.5)))
        if cw > ch * lim:
            ch = cw / lim
        elif ch > cw * lim:
            cw = ch / lim
        cmin = min(W, H) / 6.0
        cw, ch = max(cw, cmin), max(ch, cmin)
        cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
        k = min(0.95, max(0.0, float(p.get("crop_stab", 0)) / 100.0))
        if prev and k > 0:
            pcx, pcy = (prev[0] + prev[2]) / 2, (prev[1] + prev[3]) / 2
            pw, ph = prev[2] - prev[0], prev[3] - prev[1]
            cx, cy = pcx + (cx - pcx) * (1 - k), pcy + (cy - pcy) * (1 - k)
            cw, ch = pw + (cw - pw) * (1 - k), ph + (ch - ph) * (1 - k)
        x0, y0, x1, y1 = cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2
        # A smoothed crop must still hold the objects.
        x0, y0 = min(x0, bx0 - 2), min(y0, by0 - 2)
        x1, y1 = max(x1, bx1 + 2), max(y1, by1 + 2)
        # Shift inside the picture where possible, then clip.
        if x0 < 0: x1, x0 = x1 - x0, 0
        if y0 < 0: y1, y0 = y1 - y0, 0
        if x1 > W: x0, x1 = x0 - (x1 - W), W
        if y1 > H: y0, y1 = y0 - (y1 - H), H
        x0, y0, x1, y1 = int(max(0, x0)), int(max(0, y0)), int(min(W, round(x1))), int(min(H, round(y1)))
        if x1 - x0 < 16 or y1 - y0 < 16:
            return [0, 0, W, H]
        return [x0, y0, x1, y1]

    @staticmethod
    def _to_crop(mask_small, crop, s):
        """Working-size mask -> mask at the crop's full-res size."""
        sh, sw = mask_small.shape
        x0, y0, x1, y1 = crop
        sx0, sy0 = int(x0 * s), int(y0 * s)
        sx1, sy1 = max(sx0 + 1, min(sw, int(round(x1 * s)))), max(sy0 + 1, min(sh, int(round(y1 * s))))
        part = mask_small[sy0:sy1, sx0:sx1].astype(np.float32)
        return cv2.resize(part, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR) > 0.5

    @staticmethod
    def _from_crop(mask_crop, crop, s, shape):
        """Mask at the crop's full-res size -> working-size mask (zeros outside the crop)."""
        sh, sw = shape
        out = np.zeros((sh, sw), np.float32)
        x0, y0, x1, y1 = crop
        sx0, sy0 = int(x0 * s), int(y0 * s)
        sx1, sy1 = max(sx0 + 1, min(sw, int(round(x1 * s)))), max(sy0 + 1, min(sh, int(round(y1 * s))))
        out[sy0:sy1, sx0:sx1] = cv2.resize(mask_crop.astype(np.float32), (sx1 - sx0, sy1 - sy0),
                                           interpolation=cv2.INTER_LINEAR)
        return out

    def _cluster(self, ids, boxes, s, W, H, p):
        """Union crop: objects share a crop only when their own crops overlap, so far-apart objects each
        get a tight crop instead of one window stretched over the whole frame."""
        ids = [oid for oid in ids if boxes.get(str(oid))]
        crops = {oid: self._crop([boxes[str(oid)]], s, W, H, p, None) for oid in ids}
        parent = {oid: oid for oid in ids}

        def root(a):
            while parent[a] != a:
                a = parent[a]
            return a

        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                ca, cb = crops[a], crops[b]
                if ca[0] < cb[2] and cb[0] < ca[2] and ca[1] < cb[3] and cb[1] < ca[3]:
                    parent[root(a)] = root(b)
        out = {}
        for oid in ids:
            out.setdefault(root(oid), []).append(oid)
        return list(out.values())

    def _new_track(self, key, init, img, small, p, planes, s, h):
        """Seed a forward and a backward tracker per object group with the init-frame masks."""
        while len(self._tracks) >= self.MAX_TRACK_SESSIONS:
            self._drop_track(next(iter(self._tracks)))
        t0 = time.time()
        H, W = img.shape[:2]
        img_key = hashlib.sha1(small.tobytes()).hexdigest()
        masks = self._object_masks(small, p, planes, s, img_key, visible_only=False)
        seeds = {}
        for oid, m in masks.items():
            m = np.asarray(m, np.float32)
            if not (m > 0.5).any():
                continue
            if p.get("enrich", True) and p.get("refine", True):
                # Enrich First Frame: seed with the edge-refined matte, which keeps thin parts.
                tri = self.make_trimap(m, max(0, int(round(float(p.get("erode", 5)) * s))),
                                       max(0, int(round(float(p.get("dilate", 20)) * s))), False)
                a = self.refine_trimap(small, tri)
                if (a > 0.5).sum() > 0.25 * (m > 0.5).sum():
                    m = (a > 0.5).astype(np.float32)
            seeds[oid] = m
        sess = TrackSession(key, init)
        sess.frames[init] = self._mask_record(seeds or masks, h)
        sess.last = {1: init, -1: init}

        mode = p.get("crop_mode", "union")
        if mode == "object":
            groups = [[oid] for oid in seeds]
        elif mode == "union":
            groups = self._cluster(seeds, sess.frames[init]["boxes"], s, W, H, p)
        else:
            groups = [list(seeds)] if seeds else []
        kind = p.get("tracker", "sam2")
        if groups:
            if kind == "sam31":
                import sam31_tracker
                v31 = self.video31()
            else:
                model, proc = self.video()
            boxes = sess.frames[init]["boxes"]
            for ids in groups:
                g = TrackGroup(ids)
                g.kind = kind
                crop = self._crop([boxes[str(i)] for i in ids if boxes.get(str(i))], s, W, H, p, None)
                rgb = np.ascontiguousarray(img[crop[1]:crop[3], crop[0]:crop[2]])
                pil = Image.fromarray(rgb)
                g.tid = {n: oid for n, oid in enumerate(ids)}
                for d in (1, -1) if kind == "sam31" else ():
                    # SAM 3.1 is seeded with each object's box (it tracks from a box better than from a mask).
                    seed_boxes = {}
                    for n, oid in g.tid.items():
                        ys, xs = np.nonzero(self._to_crop(seeds[oid], crop, s))
                        if len(xs):
                            seed_boxes[n] = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
                    with torch.inference_mode(), self._autocast():
                        st = sam31_tracker.Stream(v31)
                        st.seed(rgb, seed_boxes)
                    g.streams[d] = st
                    g.count[d] = 1
                    g.crop[d] = crop
                for d in (1, -1) if kind == "sam2" else ():
                    vs = proc.init_video_session(inference_device=self.device, dtype=torch.float32)
                    inputs = proc(images=pil, device=self.device, return_tensors="pt")
                    # One call for all objects: each call replaces the session's "objects with new input" list.
                    proc.add_inputs_to_inference_session(
                        vs, frame_idx=0, obj_ids=list(g.tid),
                        input_masks=[self._to_crop(seeds[oid], crop, s).astype(np.float32) for oid in ids])
                    # Explicit frame indices: old frames are pruned, so the session's own count would repeat.
                    with torch.inference_mode(), self._autocast():
                        model(inference_session=vs, frame=inputs.pixel_values[0], frame_idx=0)
                    g.streams[d] = vs
                    g.count[d] = 1
                    g.crop[d] = crop
                sess.frames[init].setdefault("crops", {})[len(sess.groups)] = list(crop)
                sess.groups.append(g)
        self._tracks[key] = sess
        log.info("track %s: started at frame %d with %d object(s), %d group(s), crop %s, %s in %.2fs",
                 key[:8], init, len(seeds), len(sess.groups), mode,
                 "SAM 3.1" if kind == "sam31" else "SAM 2.1", time.time() - t0)
        return sess

    def _track_step(self, sess, d, f, img, small, s, h, p):
        H, W = img.shape[:2]
        res = {}
        prev_boxes = sess.frames[f - d]["boxes"]
        model = proc = None
        if any(g.kind == "sam2" for g in sess.groups):
            model, proc = self.video()
        stepped = []   # (group, frame index, previous crop): undone if the GPU runs out mid-step
        crops = {}
        try:
            self._track_groups(sess, d, img, small, s, p, prev_boxes, model, proc, res, stepped,
                               sess.corr.get(f, {}), crops)
        except torch.cuda.OutOfMemoryError:
            for g, idx, crop in stepped:
                self._unstep(g, d, idx, crop)
            raise
        sess.frames[f] = self._mask_record(res, h)
        sess.frames[f]["crops"] = crops
        sess.last[d] = f

    def _unstep(self, g, d, idx, crop):
        """Forget frame `idx` of one tracker stream so the same step can run again."""
        if g.kind == "sam31":
            g.streams[d].forget_from(idx)
        else:
            self._forget(g.streams[d], idx)
        g.count[d] = idx
        if crop is None:
            g.crop.pop(d, None)
        else:
            g.crop[d] = crop

    def _track_groups(self, sess, d, img, small, s, p, prev_boxes, model, proc, res, stepped, corr, crops):
        H, W = img.shape[:2]
        for gi, g in enumerate(sess.groups):
            vs = g.streams.get(d)
            if vs is None:
                continue
            # A correction key replaces where the object was on the previous frame.
            boxes = [corr.get(str(i)) or prev_boxes.get(str(i)) for i in g.ids]
            lost = any(not b for b in boxes)
            boxes = [b for b in boxes if b]
            old_crop = g.crop.get(d)
            if lost:
                # An object of this group was not found on the previous frame (fully hidden, or left the
                # frame): look at the whole frame, so the tracker can find it again wherever it comes back.
                crop = [0, 0, W, H]
            else:
                crop = self._crop(boxes, s, W, H, p, old_crop)
            if corr and p.get("crop_mode", "union") != "off":
                # The crop must hold every corrected box completely.
                for i in g.ids:
                    b = corr.get(str(i))
                    if b:
                        crop = [max(0, min(crop[0], int(b[0] / s) - 8)), max(0, min(crop[1], int(b[1] / s) - 8)),
                                min(W, max(crop[2], int(np.ceil(b[2] / s)) + 8)),
                                min(H, max(crop[3], int(np.ceil(b[3] / s)) + 8))]
            rgb = np.ascontiguousarray(img[crop[1]:crop[3], crop[0]:crop[2]])
            idx = g.count[d]
            if g.kind == "sam31":
                stepped.append((g, idx, old_crop))
                g.crop[d] = crop
                g.count[d] += 1
                crops[gi] = list(crop)
                fix = {n: [b[0] / s - crop[0], b[1] / s - crop[1], b[2] / s - crop[0], b[3] / s - crop[1]]
                       for n, oid in g.tid.items() for b in [corr.get(str(oid))] if b}
                with torch.inference_mode(), self._autocast():
                    out = vs.step(idx, rgb, fix)
                for n, m in out.items():
                    if n in g.tid:
                        res[g.tid[n]] = self._from_crop(m, crop, s, small.shape[:2])
                continue
            pil = Image.fromarray(rgb)
            inputs = proc(images=pil, device=self.device, return_tensors="pt")
            stepped.append((g, idx, old_crop))
            g.crop[d] = crop
            g.count[d] += 1
            crops[gi] = list(crop)
            fix = [(n, corr[str(oid)]) for n, oid in g.tid.items() if str(oid) in corr]
            if fix:
                proc.add_inputs_to_inference_session(
                    vs, frame_idx=idx, obj_ids=[n for n, _ in fix],
                    input_boxes=[[[b[0] / s - crop[0], b[1] / s - crop[1], b[2] / s - crop[0], b[3] / s - crop[1]]
                                  for _, b in fix]],
                    original_size=(crop[3] - crop[1], crop[2] - crop[0]))
            with torch.inference_mode(), self._autocast():
                out = model(inference_session=vs, frame=inputs.pixel_values[0], frame_idx=idx)
            masks = proc.post_process_masks([out.pred_masks.float()], original_sizes=inputs.original_sizes,
                                            binarize=True)[0]
            for n, oid_n in enumerate(out.object_ids):
                res[g.tid[int(oid_n)]] = self._from_crop(masks[n, 0].cpu().numpy(), crop, s, small.shape[:2])
            self._prune(vs)

    def _prune(self, vs):
        """Keep the tracker's GPU state bounded: only recent frames (+ the init frame) are needed."""
        if not vs.processed_frames:
            return
        newest = max(vs.processed_frames)
        for idx in [i for i in vs.processed_frames if i != newest]:
            del vs.processed_frames[idx]
        keep_from = newest - self.TRACK_MEMORY_FRAMES
        for per_obj in vs.output_dict_per_obj.values():
            nc = per_obj["non_cond_frame_outputs"]
            for idx in [i for i in nc if i < keep_from]:
                del nc[idx]
        for per_obj in vs.frames_tracked_per_obj.values():
            for idx in [i for i in per_obj if i < keep_from]:
                del per_obj[idx]

    def status_text(self) -> str:
        dev = self.device
        if str(dev).startswith("cuda"):
            used = torch.cuda.memory_allocated() / 2**30
            return (f"OK. Backend: {'SAM 3' if self._sam3_ok else 'Grounding DINO + SAM 2.1 (backup)'}; "
                    f"GPU {torch.cuda.get_device_name(0)}, {used:.1f} GB in use, "
                    f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
        return f"OK. Device {dev}"

    def process(self, img: np.ndarray, p: dict, is_cancelled=lambda: False) -> np.ndarray:
        H, W = img.shape[:2]
        work = int(p.get("working_size", 1920))
        s = min(1.0, work / max(H, W))
        small = cv2.resize(img, (max(1, round(W * s)), max(1, round(H * s))),
                           interpolation=cv2.INTER_AREA) if s < 1.0 else img
        mode = p.get("mode", "text")

        # The mask depends only on image + prompt: cache it so tweaking edge settings is fast.
        key_src = {k: p.get(k) for k in ("mode", "prompt", "threshold", "instance")}
        if mode == "point":
            key_src.update(point=p.get("point"), exclude=p.get("exclude") if p.get("use_exclude") else None)
        elif mode == "box":
            key_src.update(box=p.get("box"))
        key = hashlib.sha1(small.tobytes() + json.dumps(key_src, sort_keys=True).encode()).hexdigest()

        # The host may have cancelled this frame (scrubbing) while it waited in the queue: _locked checks.
        return self._locked(is_cancelled, lambda: self._process_locked(img, p, small, s, key, mode))

    def _process_locked(self, img, p, small, s, key, mode) -> np.ndarray:
        H, W = img.shape[:2]
        mask = self._mask_cache.get(key)
        if mask is None:
            if mode == "box":
                mask = self.mask_box(small, [c * s for c in p.get("box", [0, 0, 0, 0])])
            elif mode == "point":
                pos = [c * s for c in p.get("point", [0, 0])]
                neg = [c * s for c in p["exclude"]] if p.get("use_exclude") else None
                mask = self.mask_point(small, pos, neg)
            else:
                prompt = (p.get("prompt") or "").strip()
                if not prompt:
                    raise ValueError("Text prompt is empty.")
                mask = self.mask_text(small, prompt, float(p.get("threshold", 0.4)),
                                      int(p.get("instance", 0)))
            self._mask_cache[key] = mask
            while len(self._mask_cache) > 16:
                self._mask_cache.popitem(last=False)
        else:
            self._mask_cache.move_to_end(key)

        if p.get("refine", True):
            alpha = self.refine(small, mask, max(1, int(p.get("edge", 12))))
        else:
            alpha = mask.astype(np.float32)

        if alpha.shape != (H, W):
            alpha = cv2.resize(alpha, (W, H), interpolation=cv2.INTER_LINEAR)
        return np.ascontiguousarray(np.clip(alpha, 0, 1), dtype=np.float32)


def recv_exact(sock, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        r = sock.recv_into(view[got:], min(n - got, 1 << 20))
        if r == 0:
            raise ConnectionError("client closed connection")
        got += r
    return bytes(buf)


class Handler(socketserver.BaseRequestHandler):
    models: Models = None  # set in main()

    def reply(self, status: int, msg: str, payload: bytes = b""):
        m = msg.encode("utf-8")
        self.request.sendall(MAGIC + struct.pack("<iI", status, len(m)) + m)
        if payload:
            self.request.sendall(payload)

    def client_gone(self) -> bool:
        """True if the plugin closed the connection (the host cancelled the frame)."""
        import select
        try:
            readable, _, _ = select.select([self.request], [], [], 0)
            if not readable:
                return False
            return self.request.recv(1, socket.MSG_PEEK) == b""
        except OSError:
            return True

    def handle(self):
        t0 = time.time()
        try:
            if recv_exact(self.request, 4) != MAGIC:
                return
            (jlen,) = struct.unpack("<I", recv_exact(self.request, 4))
            params = json.loads(recv_exact(self.request, jlen).decode("utf-8"))
            w, h = struct.unpack("<II", recv_exact(self.request, 8))
            if w <= 0 or h <= 0 or w * h > MAX_PIXELS:
                self.reply(1, f"bad image size {w}x{h}")
                return
            img = np.frombuffer(recv_exact(self.request, w * h * 3), np.uint8).reshape(h, w, 3)
            # Optional single-channel mask inputs follow the RGB, in the order listed.
            planes = {}
            for name in params.get("planes", []):
                planes[str(name)] = np.frombuffer(recv_exact(self.request, w * h), np.uint8).reshape(h, w)
        except Exception as e:  # malformed request
            log.warning("bad request: %s", e)
            return
        mode = params.get("mode")
        if params.get("debug"):
            log.info("request %s", json.dumps({k: v for k, v in params.items()
                                               if k not in ("objects", "corrections")})[:800])
        if mode == "ping":
            if params.get("reset_peak") and torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            try:
                self.reply(0, self.models.status_text(), np.zeros(w * h, np.float32).tobytes())
            except OSError:
                pass
            return
        try:
            if mode == "track":
                kind, val = self.models.process_track(img, params, planes, is_cancelled=self.client_gone)
                if kind == "need":
                    self.reply(STATUS_NEED, json.dumps({"need": val}))
                elif kind == "stepped":
                    self.reply(STATUS_STEPPED, "")
                    log.info("%dx%d track step frame %s -> %.2fs", w, h, params.get("frame"), time.time() - t0)
                else:
                    alpha, tri, lab, meta = val
                    self.reply(0, json.dumps(meta), alpha.tobytes() + (tri.tobytes() if tri is not None else b"")
                               + (lab.tobytes() if lab is not None else b""))
                    log.info("%dx%d track frame %s -> %.2fs", w, h, params.get("frame"), time.time() - t0)
                return
            if mode == "objects":
                alpha, tri, lab, meta = self.models.process_objects(img, params, planes, is_cancelled=self.client_gone)
                self.reply(0, json.dumps(meta), alpha.tobytes() + (tri.tobytes() if tri is not None else b"")
                           + (lab.tobytes() if lab is not None else b""))
                log.info("%dx%d objects x%d -> %.2fs", w, h, len(params.get("objects", [])), time.time() - t0)
                return
            alpha = self.models.process(img, params, is_cancelled=self.client_gone)
        except ConnectionAbortedError:
            log.info("skipped a frame the host had already cancelled")
            return
        except Exception as e:
            log.exception("processing failed")
            try:
                self.reply(2, f"{type(e).__name__}: {e}")
            except OSError:
                pass
            return
        self.reply(0, "", alpha.tobytes())
        log.info("%dx%d %s '%s' -> %.2fs", w, h, params.get("mode"), params.get("prompt", ""),
                 time.time() - t0)


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = False
    daemon_threads = True


def main():
    ap = argparse.ArgumentParser(description="FreeAiMatte local AI server")
    ap.add_argument("--port", type=int, default=50551)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--sam", default="facebook/sam3")
    ap.add_argument("--matte", default="hustvl/vitmatte-base-distinctions-646")
    ap.add_argument("--backend", choices=["auto", "sam3", "backup"], default="auto",
                    help="auto: SAM 3 if accessible, else Grounding DINO + SAM 2.1")
    ap.add_argument("--dino", default="IDEA-Research/grounding-dino-base")
    ap.add_argument("--sam2", default="facebook/sam2.1-hiera-large")
    ap.add_argument("--max-vram-gb", type=float, default=-1.0,
                    help="Max GPU memory (GB) this server may use; the rest stays free for Resolve/Nuke. "
                         "Above it the server reports 'GPU memory full' instead of spilling into system RAM "
                         "(which freezes the PC). -1 (default) = automatic: 6 GB, or the card's memory minus "
                         "2 GB on cards under 8 GB (never below 4 GB). 0 = no limit.")
    ap.add_argument("--no-preload", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        log_dir = Path(__file__).resolve().parent.parent / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(log_dir / "server.log", maxBytes=5_000_000, backupCount=3,
                                                  encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logging.getLogger().addHandler(fh)
    except OSError:
        pass
    for noisy in ("httpx", "httpx2", "httpcore", "httpcore2", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if args.device.startswith("cuda") and args.max_vram_gb != 0:
        props = torch.cuda.get_device_properties(0)
        total = props.total_memory / 2**30
        cap = args.max_vram_gb if args.max_vram_gb > 0 else max(4.0, min(6.0, total - 2.0))
        log.info("GPU: %s, %.1f GB", props.name, total)
        if total < 5.5:
            log.warning("This GPU has %.1f GB. AI MATTE needs a 6 GB card or larger; expect 'GPU memory full'.",
                        total)
        frac = min(1.0, cap / total)
        torch.cuda.set_per_process_memory_fraction(frac)
        global GPU_LIMIT_GB
        GPU_LIMIT_GB = frac * total
        log.info("GPU memory cap: %.1f GB of %.1f GB", frac * total, total)
    Handler.models = Models(args.device, args.sam, args.matte, args.backend, args.dino, args.sam2)

    try:
        srv = Server(("127.0.0.1", args.port), Handler)
    except OSError as e:
        log.error("Port %d is busy (server already running?): %s", args.port, e)
        return
    log.info("FreeAiMatte server on 127.0.0.1:%d, device=%s", args.port, args.device)

    if not args.no_preload:
        def preload():
            with Handler.models.lock:
                try:
                    m = Handler.models
                    if not m.use_sam3():
                        m.dino()
                        m.sam2()
                    m.vitmatte()
                    # The default tracker is SAM 3.1; SAM 2.1 video loads only when a node asks for it
                    # (or SAM 3.1 cannot run here), so one tracker sits in GPU memory, not two.
                    if m.video31() is None:
                        m.video()
                    log.info("Ready. Text/point backend: %s",
                             "SAM 3" if m.use_sam3() else "Grounding DINO + SAM 2.1 (backup)")
                except Exception:
                    log.exception("Model preload failed (requests will retry)")
        threading.Thread(target=preload, daemon=True).start()

    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
