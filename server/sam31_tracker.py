"""SAM 3.1 video tracker for the AI MATTE server (Tracker Model = SAM 3.1).

Uses Meta's `sam3` package (tracker only, no text detector) with the SAM 3.1 multiplex weights from
the Hugging Face mirror AEmotionStudio/sam3.1. Frames are given one at a time, like the SAM 2.1
streaming tracker, so the plugin can keep sending frames in order.

Meta's code targets Linux; `_windows_fixes()` makes it run on Windows:
  - no triton: distance transform, connected components and mask NMS use OpenCV / CPU code
  - Windows builds of PyTorch have no FlashAttention: allow the other attention kernels
"""
from __future__ import annotations

import logging
import os
import sys
import types

import cv2
import numpy as np
import torch

log = logging.getLogger("freeaimatte")

REPO = "AEmotionStudio/sam3.1"
WEIGHTS = "sam3.1_multiplex.safetensors"
KEEP_FRAMES = 16          # recent frames the tracker keeps (memory frames + object pointers)
_fixed = False


def _windows_fixes():
    global _fixed
    if _fixed:
        return

    def edt_triton(data: torch.Tensor):
        out = torch.empty(data.shape, dtype=torch.float32)
        d = data.detach().to("cpu", torch.uint8).numpy()
        for b in range(d.shape[0]):
            out[b] = torch.from_numpy(cv2.distanceTransform(d[b], cv2.DIST_L2, 0))
        return out.to(data.device)

    edt = types.ModuleType("sam3.model.edt")
    edt.edt_triton = edt_triton
    sys.modules["sam3.model.edt"] = edt

    def connected_components(x: torch.Tensor):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        shape = x.shape
        a = x.detach().reshape(-1, shape[-2], shape[-1]).to("cpu", torch.uint8).numpy()
        labs, cnts = [], []
        for m in a:
            _, lab, st, _ = cv2.connectedComponentsWithStats((m > 0).astype(np.uint8), connectivity=8)
            area = st[:, cv2.CC_STAT_AREA].astype(np.int64)
            area[0] = 0
            labs.append(lab.astype(np.int64))
            cnts.append(area[lab])
        return (torch.from_numpy(np.stack(labs)).reshape(shape).to(x.device),
                torch.from_numpy(np.stack(cnts)).reshape(shape).to(x.device))

    import sam3.perflib.connected_components as cc
    cc.connected_components = connected_components

    import sam3.perflib.nms as nms
    cpu_nms = nms.generic_nms_cpu
    nms.generic_nms = lambda ious, scores, thr=0.5: cpu_nms(ious.cpu(), scores.cpu(), thr).to(ious.device)

    from torch.nn.attention import SDPBackend, sdpa_kernel
    import sam3.model.decoder as dec
    dec.sdpa_kernel = lambda *a, **k: sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION,
                                                   SDPBackend.MATH])
    _fixed = True


def available() -> bool:
    try:
        _windows_fixes()   # imports sam3 (needs the fixes first: no triton on Windows)
        return True
    except Exception:
        return False


def load(device: str):
    """The SAM 3.1 tracker with its own image encoder (about 490 M parameters)."""
    _windows_fixes()
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from sam3.model_builder import build_sam3_multiplex_video_model

    path = hf_hub_download(REPO, WEIGHTS)
    model = build_sam3_multiplex_video_model(checkpoint_path=None, load_from_HF=False, use_fa3=False,
                                             use_rope_real=False, device="cpu")
    sd = {}
    with safe_open(path, "pt") as f:
        for k in f.keys():
            if k.startswith("tracker.model."):
                sd[k[len("tracker.model."):]] = f.get_tensor(k)
            elif k.startswith("detector.backbone.vision_backbone."):
                sd["backbone.vision_backbone." + k[len("detector.backbone.vision_backbone."):]] = f.get_tensor(k)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        log.warning("SAM 3.1: %d missing / %d unexpected weights", len(missing), len(unexpected))
    del sd
    # Weights in bfloat16 (it runs under bfloat16 autocast anyway): half the GPU memory.
    # Only the weights: the rotary position tables are complex numbers and must stay as they are.
    # Converted on the CPU first, so loading never needs the full-precision size (2 GB) on the GPU.
    for prm in model.parameters():
        if prm.is_floating_point():
            prm.data = prm.data.to(torch.bfloat16)
    model = model.to(device).eval()
    # The tracker needs only the interactive + propagation features; asking for the detector
    # features as well breaks Meta's forward_image.
    fi = model.forward_image
    model.forward_image = lambda x, need_sam3_out=True, **k: fi(x, need_sam3_out=False, **k)
    return model


class Stream:
    """One direction of one object group: frames 0, 1, 2 ... (0 = the init frame)."""

    def __init__(self, model):
        self.model = model
        self.size = model.image_size
        self.st = model.init_state(video_height=self.size, video_width=self.size, num_frames=1 << 30)
        self.st["images"] = {}
        self.objs: list[int] = []

    def _frame(self, idx, rgb: np.ndarray):
        a = cv2.resize(rgb, (self.size, self.size), interpolation=cv2.INTER_AREA if
                       min(rgb.shape[:2]) > self.size else cv2.INTER_CUBIC).astype(np.float32) / 255.0
        self.st["images"][idx] = torch.from_numpy((a - 0.5) / 0.5).permute(2, 0, 1).half()

    def _box_prompt(self, idx, n, box, w, h):
        x0, y0, x1, y1 = box
        pts = torch.tensor([[x0 / w, y0 / h], [x1 / w, y1 / h]], dtype=torch.float32).clamp(0, 1)
        self.model.add_new_points(self.st, idx, n, pts, torch.tensor([2, 3], dtype=torch.int32), True)

    def seed(self, rgb: np.ndarray, boxes: dict):
        """Frame 0 with one box (crop pixels) per tracker object index."""
        h, w = rgb.shape[:2]
        self._frame(0, rgb)
        for n, b in boxes.items():
            self._box_prompt(0, n, b, w, h)
            self.objs.append(n)
        self.model.propagate_in_video_preflight(self.st)
        return self._out(0, w, h)

    def step(self, idx: int, rgb: np.ndarray, fix: dict | None = None) -> dict:
        """Track frame `idx`; `fix` = {object index: box} correction keys on this frame."""
        h, w = rgb.shape[:2]
        self._frame(idx, rgb)
        if fix:
            for n, b in fix.items():
                self._box_prompt(idx, n, b, w, h)
            self.model.propagate_in_video_preflight(self.st)
        return self._out(idx, w, h)

    def _out(self, idx, w, h):
        res = next(iter(self.model.propagate_in_video(self.st, start_frame_idx=idx, max_frame_num_to_track=0,
                                                      reverse=False, tqdm_disable=True)))
        _, ids, _, video_res, _ = res
        out = {}
        for i, n in enumerate(ids):
            m = video_res[i, 0].float()
            out[int(n)] = cv2.resize(m.cpu().numpy(), (w, h), interpolation=cv2.INTER_LINEAR) > 0
        self.prune(idx)
        return out

    def forget_from(self, idx: int):
        """Drop frame `idx` and later, so tracking can run them again (rewind / out of memory)."""
        self._drop(lambda f: f >= idx)

    def prune(self, newest: int):
        keep_from = newest - KEEP_FRAMES
        inputs = set()
        for d in list(self.st["point_inputs_per_obj"].values()) + list(self.st["mask_inputs_per_obj"].values()):
            inputs.update(d)
        self._drop(lambda f: f < keep_from and f != 0 and f not in inputs, images_too=True)
        for f in [f for f in self.st["images"] if f < newest]:
            del self.st["images"][f]

    def _drop(self, gone, images_too=True):
        st = self.st
        for d in (st["output_dict"], *st["output_dict_per_obj"].values()):
            for key in ("cond_frame_outputs", "non_cond_frame_outputs"):
                for f in [f for f in d[key] if gone(f)]:
                    del d[key][f]
        for key in ("cond_frame_outputs", "non_cond_frame_outputs"):
            st["consolidated_frame_inds"][key] = {f for f in st["consolidated_frame_inds"][key] if not gone(f)}
        for f in [f for f in st["frames_already_tracked"] if gone(f)]:
            del st["frames_already_tracked"][f]
        for per in (*st["point_inputs_per_obj"].values(), *st["mask_inputs_per_obj"].values()):
            for f in [f for f in per if gone(f)]:
                del per[f]
        if images_too:
            for f in [f for f in st["images"] if gone(f)]:
                del st["images"][f]
        st["cached_features"] = {}


def weights_present() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
        p = try_to_load_from_cache(REPO, WEIGHTS)
        return isinstance(p, str) and os.path.exists(p)
    except Exception:
        return False
