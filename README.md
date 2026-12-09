# AI MATTE

**A free AI matte / rotoscoping plugin for Nuke and DaVinci Resolve (OFX, Windows).**
Draw a box around a person or object and AI MATTE makes a soft-edged matte with hair
detail, tracked through the whole shot. Everything runs locally on your NVIDIA GPU.

Created by **PRUDHVI** · Version **2.3.0** · [Changelog](CHANGELOG.md)

---

## Features

- **Box, point and text selection** - drag a box, click a point, or type "person".
  Several objects at once, each with its own colour (red, blue, green, ...).
- **Tracking** - objects follow their subject forwards and backwards from the Init Frame,
  with correction keys when the AI drifts.
- **Hair and soft edges** - ViTMatte edge refiner at full resolution (up to 4096 px),
  trained on hair-rich images, or the optional **MatAnyone 2** video matting for people.
- **Detail Mask** - connect a Roto: only the details inside it are matted and output.
- **CorridorKey tab** - the CorridorKey 2.0 green / blue screen keyer in the same node, with
  its own controls; Use AI MATTE / Use CorridorKey pick which one the node outputs (needs your own
  CorridorKey 2.0 install).
- **No edge flicker** - motion-following edge stabilization, on by default.
- **Pre and Post Processing** - levels, binarize, remove sprinkles, fill holes, edge smooth,
  shrink/grow, guided filter, feather, offset, composite with the source alpha.
- **Bake to disk** - write mattes as PNG or EXR and reuse them without the AI.
- **Undo / Redo**, Colour Matte (RGB) output, Premultiplied output, User Guide tab.
- **Safe on your PC** - the AI runs in its own process with a GPU memory limit, so a
  full card shows a message instead of freezing Nuke or Resolve. No footage is uploaded.

## System requirements

| | Minimum | Recommended |
|---|---|---|
| **Graphics card** | NVIDIA, **6 GB VRAM**, RTX 20 / GTX 16 series or newer | NVIDIA RTX, **8 GB VRAM or more** |
| NVIDIA driver | 570 or newer | latest |
| Windows | 10 64-bit | 10 / 11 64-bit |
| RAM | 16 GB | 32 GB |
| Disk | 10 GB free | 20 GB on SSD |
| Python | installed by SETUP.bat | |
| Hosts | Nuke 15.2 and 17.1 (tested) | DaVinci Resolve (not tested yet) |

**About VRAM:** the AI itself needs about **4 GB** of graphics memory (measured on a 4K
plate). It limits itself to **6 GB** (or card memory minus 2 GB on smaller cards), so the
rest stays free for Nuke or Resolve. Tracking uses **SAM 3.1** on RTX 30 series or newer
cards with 8 GB or more (about 4.6 GB in use), and **SAM 2.1** on 6 GB cards and RTX 20 /
GTX 16 (about 3.7 GB); the server picks by itself. Cards with 4 GB or less are not supported; GTX 10
series and older, AMD, Intel and Mac are not supported. Developed and tested on an
**RTX 4090 (24 GB)**. Full details: [docs/INSTALL.md, section 2](docs/INSTALL.md#2-system-requirements).

## Install - one click

1. Make sure the **NVIDIA driver** is version 570 or newer (type `nvidia-smi` in a Command Prompt).
2. Click the green **Code** button > **Download ZIP** (or get the zip from
   [Releases](https://github.com/prudhvi7780/AIMATTE/releases)) and extract it, for example to `C:\AIMATTE`.
3. Double-click **`SETUP.bat`**. It does everything by itself: installs Python if it is
   missing, the AI libraries and models (about 11 GB, 15-40 minutes the first time) and the
   plugin. Click **Yes** when Windows asks for permission.
4. Open Nuke (Tab > **AI MATTE**) or Resolve (Effects > OpenFX > **AI** > **AI MATTE**).

To remove it, double-click **`UNINSTALL.bat`**.

**Full step-by-step guide (what each step does, SAM 3, settings, building from source and
fixes): [docs/INSTALL.md](docs/INSTALL.md).**

## Quick start

1. Connect your clip to the **Source** input of AI MATTE.
2. Open **Object Tools**, tick **Add Bbox Object**, and drag a box around the subject in
   the viewer. The matte appears after a moment (the first time, the AI server needs
   1-2 minutes to start).
3. Play the shot: the object is tracked. Use **Display Mode** to see the Alpha, the
   Premultiplied result or Colour Mattes.
4. Edges: **Refiners** (Trimap Dilate for more hair). Flicker: **Edge Stabilization**.

Every control is explained in the **[User Guide](docs/USER_GUIDE.md)** and in the node's
*User Guide* tab.

## How it works

```
 Nuke / Resolve                           AI server (Python, on your GPU)
 ┌───────────────────────┐   127.0.0.1    ┌──────────────────────────────────────┐
 │ AI MATTE node         │ ── frame ────▶ │ Grounding DINO + SAM 2.1 (or SAM 3)  │
 │ (FreeAiMatte.ofx)     │ ◀── matte ──── │   → rough mask, tracking             │
 └───────────────────────┘   port 50551   │ ViTMatte → soft edges, hair          │
                                          └──────────────────────────────────────┘
```

The plugin is a small C++ OFX plugin. The AI models run in a separate Python process
that the plugin starts by itself, so Nuke and Resolve never load PyTorch and a problem
in the AI cannot crash them.

| AI model | Job | License |
|---|---|---|
| [Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-base) | Finds objects from text | Apache 2.0 |
| [SAM 3.1](https://github.com/facebookresearch/sam3) ([weights](https://huggingface.co/AEmotionStudio/sam3.1)) | Tracking (default); finds objects again after they were hidden | Meta SAM License |
| [SAM 2.1](https://huggingface.co/facebook/sam2.1-hiera-large) | Masks from boxes/points; tracking on older or 6 GB GPUs | Apache 2.0 |
| [ViTMatte](https://github.com/hustvl/ViTMatte) (Hair / Classic) | Soft edges and hair | MIT code; weights trained on non-commercial datasets |
| [MatAnyone 2](https://github.com/pq-yang/MatAnyone2) (optional) | Video matting of people (Refiner Model = MatAnyone 2) | S-Lab License 1.0: non-commercial use only |
| [SAM 3](https://huggingface.co/facebook/sam3) (optional) | Newer masks and tracking, used if you have access | Meta SAM License (gated) |

## License

- The AI MATTE source code is under the **[MIT License](LICENSE)** - free to use, change
  and share.
- The AI models are **not included**; they are downloaded from their publishers and keep
  their own licenses ([licenses/THIRD_PARTY_NOTICES.txt](licenses/THIRD_PARTY_NOTICES.txt)).
- **Important for commercial work:** the ViTMatte weights were trained on the
  Distinctions-646 and Composition-1k datasets, which are licensed for non-commercial
  research. Check those terms before using mattes from the edge refiner in paid projects.
  The optional MatAnyone 2 refiner is under the S-Lab License 1.0: non-commercial use only.

## Status

Version 2.3.0 (SAM 3.1 tracking) is tested in **Nuke 15.2** and **Nuke 17.1** on
Windows 10 with an **RTX 4090**. Not tested yet: DaVinci Resolve, other GPUs, SAM 3. Reports are welcome:
open an issue with your GPU, host version and the log files from
`%USERPROFILE%\FreeAiMatte\logs` (never attach client footage, passwords or tokens).

## Credits

AI MATTE was created by **PRUDHVI**.
Built with OpenFX, PyTorch, Hugging Face transformers and OpenCV, and the AI models listed above.
