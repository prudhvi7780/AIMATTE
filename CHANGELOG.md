# Changelog

## 2.3.0 - Detail Mask input

- **AI ALPHA GEN** (new, separate node, Nodes > CorridorKey): a whole-shot alpha from the
  LTX-2.5 Alpha-Gen IC-LoRA. No prompt and no mask: it finds the foreground itself. Generate
  Alpha renders the plate to a cache folder, then one background process uses your ComfyUI
  install's code and models as a library (no ComfyUI server, window or port), works in
  overlapping windows that are blended (no jump at the joins), writes a 16-bit matte and
  exits. Nothing keeps running or stays on the GPU. Made for 6-8 GB GPUs: a "GPU memory"
  knob (8 GB by default), the transformer in fp8, and the empty prompt encoded once and
  saved, so the 25 GB text encoder is not loaded again. Needs about 48 GB of free system
  RAM. Output: plate + alpha, premultiplied or matte only. See alphagen/README.md.
- **Detail Mask input** (new): connect a Roto around an area (hair, a hand...) and only the
  details inside it are matted and output, black outside. Inside it the edge refiner solves
  every pixel from the picture, so hair strands come out instead of the rough AI mask. Works
  with ViTMatte and MatAnyone 2, with or without tracking; with no object picked it mattes
  that area on its own. An edited Roto is never served from the tracking cache.
- The Controls tab is now named **AI MATTE** (same controls).
- **Hair detail**: a second edge pass where the first one finds hair. The AI mask runs round
  the outside of loose hair and often takes in background seen through it (a fence post behind
  the hair), so the hair mass came out solid white. There, everything but a deep core of the
  object is now solved again from the picture, by the ViTMatte model that keeps background out
  best, at full size (sharp strands) and at half size (more of the picture around each strand,
  so background is told from hair); a strand is kept only where both see hair. The gaps between
  curls open up, background between strands drops out, and loose strands past the mask stay.
  Faces are found and stay solid (skin is never made see-through). About 2.4 s per 2K frame.
- **No more lines that are not in the picture**:
  - the edge refiner's tiles now overlap and blend (no straight seams between tiles), and the
    picture's edges are mirrored, not padded with black;
  - Edge Stabilize no longer blends in black where the motion comes from outside the frame
    (grey lines along the frame's border);
  - a mask that stops a few pixels short of the frame's border is carried out to it;
  - a box drawn tighter than the object no longer cuts the mask off in a straight line: the
    cut side is moved out and the object found again.

## 2.2.0 - MatAnyone 2 refiner (optional)

- **Refiner Model = MatAnyone 2** (new, optional): video matting made for people
  (MatAnyone 2, CVPR 2026). While tracking it starts from the objects' mask on the Init
  Frame and follows the shot frame by frame in both directions, so hair strands and motion
  blur stay steady. Inside the trimap's white the matte stays solid, and it fades out at
  3x Trimap Dilate around the tracked object, so it cannot spread onto other people.
  Jumping ahead in the timeline first works through the frames in between (as tracking does);
  after a correction key it starts again from the Init Frame. On a single frame (no tracking)
  it works on that frame alone. Post Processing and Edge Stabilization work as before.
- GPU memory: about 1 GB more. Within the default 6 GB it works at up to 720 px on the
  short side (1080 px with `--max-vram-gb 10` or more in start_server.bat).
- SETUP installs it (0.15 GB); `SETUP.bat -NoMatAnyone2` skips it. Without it the node
  uses ViTMatte Hair.
- License: MatAnyone 2 is under the S-Lab License 1.0, **non-commercial use only**
  (see licenses\MatAnyone2_LICENSE.txt). The ViTMatte refiners are unchanged.
- Update from 2.1.x: extract the new zip and double-click SETUP.bat, then restart Nuke.

Tested: tracking 30 frames at 1280x720 (0.8 s per frame with SAM 3.1) and 1920x1080
(2.2 s per frame, peak 4.8 GB of GPU memory) on an RTX 4090; the matte matches MatAnyone 2
run on its own within 0.1 %; jumping to the last frame gives the same mattes as playing.

## 2.1.2 - SETUP works on a fresh computer, panel groups open

- Fixed: on a computer without an earlier AI MATTE install, SETUP.bat stopped at
  "SAM 3.1 tracker code" with a red "pip's dependency resolver" error. pip only prints a
  note there (Meta's sam3 package asks for numpy<2, which the tracker does not need), but
  Windows PowerShell treated the note as an error. SETUP now ignores the note and checks
  pip's result instead.
- The main panel groups open by themselves when you add the node or open a script:
  Input Color, Display Mode, Tracking Mode, Bake Tracking Cache, Object Tools and Refiners.
  Nuke does not save which groups you opened, so before they were always closed again.
- Update from 2.1.1: extract the new zip and double-click SETUP.bat (quick: everything
  else is already installed), then restart Nuke.

Tested: SETUP.bat on a clean %USERPROFILE%\FreeAiMatte with an RTX 4090 (SAM 3.1 tracker
loads), and the panel in Nuke.

## 2.1.1 - AI server starts from Nuke again

- Fixed: when Nuke started the AI server by itself, the server could not load PyTorch
  (Windows error 1114 in c10.dll), so the node kept showing "AI server is starting".
  Programs started by Nuke inherit Nuke's DLL folder, which holds Nuke's own older
  PyTorch files; the server now resets it before loading anything.
  Tested: the plugin starts the server and renders in Nuke 15.2 and Nuke 17.1.
- Update from 2.1.0: run SETUP.bat from the new zip (or copy `server\server.py` to
  `%USERPROFILE%\FreeAiMatte\server`), then restart Nuke.

## 2.1.0 - SAM 3.1 tracking

- **SAM 3.1** is the tracker for every node (SAM 2.1 is no longer a choice). It finds an
  object again after it was fully hidden (behind a person, a wall, out of frame); on the
  whole frame (Crop Mode Off) SAM 2.1 does not. On hair edges and flicker it measured
  slightly better.
  It needs an RTX 30 series or newer GPU with 8 GB or more (about 4.6 GB in use); on
  older or 6 GB cards, or without the SAM 3.1 download, the node tracks with **SAM 2.1**
  by itself as a backup (about 3.7 GB).
- SETUP installs Meta's SAM 3.1 tracker code and downloads its weights (about 3.5 GB more).
  `SETUP.bat -NoSam31` skips it.
- The tracker crop now opens to the whole frame while an object is lost, so a hidden
  object can be found again where it comes back (with either tracker).
- **Crop Padding** default 20% -> **50%**: with 20-40% the tracker could take two
  look-alike objects as one after they crossed; 50% keeps them apart. Tested on synthetic
  shots with known mattes (occlusion 0.48 -> 0.96, crossing 0.70 -> 0.96 for SAM 3.1;
  hair edges still better than 2.0).

Tested: Nuke 15.2 and Nuke 17.1 on Windows 10 with an RTX 4090, with the AI limited to 6 GB (SAM 3.1)
and 4 GB (falls back to SAM 2.1). Not yet tested: DaVinci Resolve, other GPUs.

## 2.0.0 - first public release

- Node name **AI MATTE**. Panel groups, top to bottom: Input Color, Display Mode, Tracking
  Mode, Bake Tracking Cache, Object Tools, Tracking Options, Refiners, Scene Cleanup,
  UI Appearance, Pre Processing, Post Processing, Edge Stabilization, Memory and Undo,
  Help and Diagnostics, License.
- **Pre Processing**: input levels, binarize threshold, remove sprinkles, fill holes,
  binary edge smooth, mask shrink/grow.
- **Post Processing**: mask composite mode, output levels, guided filter, feather, mask offset.
- **UI Appearance**: pin the object list on screen, show/hide the overlay, overlay colours
  and scale.
- **Help and Diagnostics**: version, open documentation, open logs folder, detailed logging.
- **Edges**: the edge refiner works at full resolution (up to 4096 px), uses the
  ViTMatte Hair weights by default, and a wider edge band (erode 15 / dilate 40).
- **Flicker**: Stabilize Edges Over Time is on by default and follows the picture's
  motion (optical flow), so edges stay steady without smearing.
- **GPU memory**: the server picks its memory limit by itself (6 GB, or less on
  smaller cards); GPUs without bfloat16 (RTX 20 / GTX 16) run in full precision.
- Old scripts made with earlier versions open without "missing knob" warnings.

Tested: Nuke 15.2 (GUI) and Nuke 17.1 (command line) on Windows 10 with an RTX 4090.
Offset, output levels, invert and all four composite modes match expected pixels exactly;
tracking IoU 0.990-0.993 on a 40-frame test clip. A 4K hair test also ran with the AI limited to 4 GB of GPU memory.
Not yet tested: DaVinci Resolve, GPUs other than the RTX 4090, SAM 3 (gated model).

## 0.7

- Union crop mode gives each object its own tight crop unless objects are close together.

## 0.6

- Transform handles on every box; correction keys on tracked frames (the AI re-tracks from
  the key). Dashed AI CROP outlines. Memory and Undo group with Ctrl+Z / Ctrl+Y.
  User Guide tab. The edge refiner works in tiles and retries when GPU memory is full.

## 0.5

- Bake Tracking Cache, Tracking Options (crop modes), Edge Stabilization, four tracking
  modes, per-object colours (red, blue, green, ...).

## 0.4

- Tracking from the Init Frame, forwards and backwards (SAM 2.1 video tracker).

## 0.3

- Multi-object scenes drawn in the viewer, grouped panel, mask inputs, trimap controls.

## Planned

1. Tune the edge defaults on more real 4K hair footage; test in DaVinci Resolve.
2. Optional LTX alpha refiner through a local ComfyUI.
3. Longer tracker memory for objects hidden behind others.
4. MEMatte as an alternative refiner.
5. Optional ONNX/TensorRT export for a single-exe server.
