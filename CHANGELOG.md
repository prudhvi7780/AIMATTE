# Changelog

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
