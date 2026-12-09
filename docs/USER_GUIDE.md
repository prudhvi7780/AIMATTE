# AI MATTE - User Guide

How to use every part of the AI MATTE node. For installing, see [INSTALL.md](INSTALL.md).

## Getting started

1. Add **AI MATTE** to a clip: in Nuke press Tab and type *AI MATTE*; in Resolve open the
   Effects library > OpenFX > *AI* and drag AI MATTE onto a clip or a Fusion/Color node.
2. In **Object Tools**, tick a tool, then work in the viewer:
   - **Add Bbox Object** – drag a box around an object (`BOX A`, `BOX B`, ...).
   - **Add Point Object** – click on an object (`POINT C`).
   - **Add FG/BG Refine Point** – click to add a foreground point to the selected
     object, Shift+click for a background point; click a refine point to flip it.
   - **Select / Edit** – click to select, drag to move, drag a corner to resize,
     drag a point to move it; Delete/Backspace removes the selected object.
   - **Transform handles** – every box has corner circles and a centre cross, with any
     tool. On a tracked frame (away from the Init Frame) dragging the box adds a
     correction **KEY** (`BOX A KEY`): the AI re-tracks from that frame on and frames
     before it stay as they were. Delete on a tracked frame removes the key.
   - **Undo / Redo** – Ctrl+Z, Ctrl+Shift+Z or Ctrl+Y in the viewer, or the buttons in
     **Memory and Undo**.
   - **Add Object by Text** + **Submit Prompt** – adds a text object (`TEXT D`).
3. The object list beside the image shows every object: the eye hides/shows it,
   the X deletes it, clicking the name selects it.

### Object colours

Each object has its own colour, used for its box, its swatch in the object list and
its matte: object 1 **red**, object 2 **blue**, object 3 **green** (pure RGB), then
yellow, magenta, cyan, orange and purple. The colour of the box being drawn shows
which colour the new object will get.

- **Display Mode = Matte Overlay** tints the picture with each object's colour, solid,
  no stripes. Overlay Opacity sets how strong the tint is.
- **Display Mode = Colour Mattes (RGB)** outputs each object's matte in its colour on
  black, with the combined alpha in A. With up to three objects every object sits in
  its own channel (1 = R, 2 = B, 3 = G), so a Shuffle pulls out one object's matte.
- A matte from the **Refiner Direct** input uses **Mask Input Color** (UI Appearance).

Nuke keeps viewer frames in its cache. After updating the plugin, use
**Cache > Clear All** if old colours still show on frames you already viewed.

Nothing is sent to the AI until there is at least one object, so adding the node
never loads the GPU by itself.

### Tracking

Objects are drawn on one frame, the **Init Frame**, which is set when you add the first
object. The objects then follow their subject through the shot, forwards and
backwards from that frame.

- Render or scrub to any frame. The AI tracks every frame between the Init Frame
  and that frame in order (about 0.25 s per frame at 720p). Tracked frames are kept,
  so going back to one of them is fast. Cancelling a render keeps what is done.
- Away from the Init Frame the viewer shows where each object was tracked to, and
  the object list shows `TRACKED lo-hi` and `LOST` for objects that left the shot.
- Hiding an object (eye) does not re-track. Changing an object, a threshold, a
  Tracking Option or the Init Frame starts tracking again. **Reset Track** forces a
  fresh start.

**Tracking Mode > Mode** has four choices. The first line of the object list shows
the current one.

| Mode | What it does |
|---|---|
| **Locked Init Frame** (default) | Objects can only be edited at the Init Frame (**Go to Init Frame** jumps there). Elsewhere the list shows `EDIT AT INIT FRAME`. |
| **Dynamic Init Frame** | Editing on another frame makes that frame the new Init Frame. Every object restarts from the box it was tracked to there. |
| **No Init Frame** | No tracking: each frame is matted on its own, with the objects fixed where they were drawn (`PER FRAME`). |
| **Manual** | Tracks only one frame at a time. Step with the next/previous frame keys from a tracked frame and each step is tracked. A jump further away is not tracked: that frame shows an empty matte and a warning, so the AI never starts a long run by itself. |

### Tracking Options

Tracking always uses **SAM 3.1**, Meta's newest tracker: it finds an object again after it was fully hidden (behind someone, out of frame). It needs an RTX 30 series or newer GPU with 8 GB or more; on RTX 20 / GTX 16 and 6 GB cards the server uses SAM 2.1 by itself (`server.log` says which one tracked).

| Control | Default | Meaning |
|---|---|---|
| Crop Mode | Union (Recommended) | The tracker works on a crop around the objects, not the whole frame: sharper on small objects, less GPU memory. **Union**: a tight crop around each selected object; objects close together share one crop, so the AI never reads the rest of the frame. The viewer shows each crop as a dashed **AI CROP** outline. **Per Object**: one crop and tracker per object, best when objects are far apart. **Off (Full Frame)**: no crop. While an object is lost (hidden), the crop opens to the whole frame so the tracker can find it again. |
| Crop Padding (%) | 50 | Extra room around the objects, as a share of their longer side. 50 keeps look-alike objects apart when they cross; lower it only for very small objects on a busy background. |
| Crop Stabilize % | 0 | Smooths the crop's movement from frame to frame. The crop always still holds the objects. |
| Crop Aspect Limit | 1.5 | Widest width:height (or height:width) the crop may have. |
| Edge Padding | 20 | Extra pixels (at Working Size) added on every side of the crop. |
| Enrich First Frame | On | Starts the tracker from the refined (soft-edge) matte at the Init Frame instead of the rough mask. |
| Auto Fit BBox to Mask | On | At the Init Frame each box snaps to the edges of its matte. |
| Re-assign Object on Drag | Off | When on, moving a box clears that object's refine points, so the object is found again from the box alone. |

### Edge Stabilization

**Stabilize Edges Over Time** (on by default) reduces edge flicker. The previous
frame's matte is moved along with the picture (optical flow) and blended with the
current one. Where the motion cannot be followed, the current matte is kept as it is,
so nothing smears.

- **Stabilization Strength** (60): how much of the previous frame is blended in.
- **Motion Sensitivity** (40): raise it if moving edges smear or lag; lower it if
  edges still flicker.

Both can be animated.

### Edges and hair (Refiners)

- **Refine At = Full Resolution** (default): the edge refiner reads the source pixels
  (up to 4096 px), even when the AI finds and tracks objects at Working Size. On 4K
  plates this gives smooth edges instead of a hard, stepped edge.
- **Refiner Model = ViTMatte Hair** (default): finds hair strands that the Classic
  model turns into a plain edge.
- **Refiner Model = MatAnyone 2** (optional, made for people): video matting. While
  tracking it starts from the objects' mask on the Init Frame and follows the shot frame
  by frame, so hair and motion blur stay steady from frame to frame. Inside the trimap's
  white the matte stays solid; it fades out at 3x Trimap Dilate around the object, so it
  cannot spread onto other people. Jumping ahead in the timeline makes it work through
  the frames in between first (like tracking). Within the default 6 GB of GPU memory it
  works at up to 720 px on the short side (1080 px with `--max-vram-gb 10` or more).
  License: S-Lab License 1.0, non-commercial use only.
- **Trimap Erode 15 / Dilate 40** (defaults, source pixels): the refiner only works
  inside this band. The rough mask often already covers the inner hair, so the band
  reaches in as well as out. Raise Dilate for big or curly hair and motion blur.

### Detail Mask

Connect a Roto (alpha) to the **Detail Mask** input: only the area inside it is matted and
output, black outside. Inside the Roto the edge refiner solves every pixel from the picture,
so hair strands come out instead of the rough AI mask. Works with every Refiner Model, with
or without tracking; with no object picked it mattes that area on its own. A soft Roto edge
stays soft in the output.

### CorridorKey tab

The second tab runs **CorridorKey 2.0** (Corridor Digital's green / blue screen keyer) from
its own install, with the same controls and layout as the CorridorKey node for Nuke.
**Use AI MATTE** (top of the AI MATTE tab) and **Use CorridorKey** (top of the CorridorKey
tab) pick what the node outputs: ticking one unticks the other. Each tab keeps its own
controls. The How to use tab explains the CorridorKey tab.

1. Plate into the Source input; set a **Cache Folder** (one per node).
2. **frame range** first / last (set from the plate when it is connected; from input sets it again).
3. **Run CorridorKey** with the Viewer on this node: the plate is cached first (Status counts
   the frames), then the whole range is keyed in the background; the key shows by itself
   when it is done. **Reload Result** reads the Cache Folder again.
4. **Hint** (optional): a rough Roto in the **CK Hint** input, first frame only or every
   frame; Hint Quality 0.95 clean roto, 0.75 rough, 0.5 loose garbage matte.
5. **Output**: premultiplied FG, straight FG, matte only, plate + alpha; Clip Black / White;
   Key Starts At. Despill is baked in (run again after changing it).
6. **advanced**: GPU memory (low VRAM), window. The CorridorKey install is found by itself:
   CORRIDORKEY_BACKEND, the CorridorKey Nuke plugin's settings, or `%USERPROFILE%\CorridorKey2.0`.

CorridorKey is not part of AI MATTE: install it separately; it is under its own license.

### Bake Tracking Cache

Writes the finished matte of each frame to disk and then reuses it. A baked frame
is read from its file without the AI, so it survives a server or host restart and
no longer changes.

1. Tick **Freeze and Bake Masks to Disk (Press Play to Write)**, then play or render
   the shot. Every frame rendered at full resolution is written once. Frames shown at
   a lower viewer resolution (proxy, downscale) are not written.
2. **Limit Bake to Frame Range** with **Bake From / Bake To** bakes only part of the shot.
   Frames outside the range are computed live as usual.
3. **Cache Format**:
   - **PNG – Mask (8-bit, Luma + Alpha)**
   - **PNG – Mask (16-bit, Luma)**
   - **EXR – Mask (Luma + Alpha)**: 16-bit half, or 32-bit float with **32-bit Float EXR**.
     The EXR channels are `Y` and `A`; Nuke and Resolve read them directly.
4. **Name Prefix** (default `freeaimatte.####`): `####` becomes the frame number.
   **Cache Folder** (empty = `%USERPROFILE%\FreeAiMatte\cache`). **Open Cache Folder**
   shows it in Explorer.

To re-bake after changing objects or settings, untick Freeze, or delete the files
(or pick a new prefix or folder). Existing files are never overwritten.

### Memory and Undo

- **Tracked Mask RAM (GB)** – how much RAM tracked mattes may use (default 20% of
  the machine's RAM). When full, frames farthest from the current one are dropped.
- **Undo Steps** – how many edits Ctrl+Z can undo (default 40).

### User Guide tab

The node has four tabs: **AI MATTE** (its controls), **CorridorKey**, **How to use** (for the CorridorKey tab) and **User Guide**. The User Guide tab explains
every part of the interface and ends with the credits: *AI MATTE, created by
PRUDHVI*.

## Plugin controls

Groups in the panel, top to bottom (all closed except Input Color):

| Group | Control | Meaning |
|---|---|---|
| Inputs | Source / Mask Prompt / Refiner Direct / Detail Mask / CK Hint | Mask Prompt: a rough mask whose shape picks the object. Refiner Direct: a mask sent straight to the edge refiner. Detail Mask: only the details inside it are output. CK Hint: CorridorKey tab hint |
| Use AI MATTE | On / off | On: the node outputs AI MATTE. Off: it outputs CorridorKey (Use CorridorKey on the CorridorKey tab) |
| Input Color | Apply sRGB LUT | Auto (linear in Nuke/Fusion/Natron, display in Resolve), On, Off |
| Display Mode | Display Mode | Matte Overlay (solid object colours over the picture), Alpha, Premultiplied RGBA, RGB + Alpha, Colour Mattes (RGB) |
| Tracking Mode | Mode, Init Frame, Go to Init Frame | Locked / Dynamic / No Init Frame / Manual (see Tracking) |
| Bake Tracking Cache | Freeze and Bake, range, format, prefix, folder | Write mattes to disk and reuse them (see Bake Tracking Cache) |
| Object Tools | Tools, Point Detail Level, text prompt, thresholds | Add and edit objects |
| Tracking Options | Crop Mode, padding, stabilize, aspect, Enrich, Auto Fit, Re-assign | See Tracking Options |
| Refiners | Mask Output, Refiner Model, Refine At, Show Trimap, Pre-Blur, Erode, Dilate, Opacity | See Edges and hair |
| Scene Cleanup | Reset Scene, Reset Track | Delete all objects; start tracking over |
| UI Appearance | Pin Object Panel On Screen | Object list stays in the viewer's top-left corner (stays visible when zoomed in) |
| | Show Canvas Overlay | Off: no boxes, outlines or list; viewer clicks go to the host |
| | Show Labels, Show Object List | Object names; the list |
| | Mask Overlay Color (RGBA) | Tint of mask-input mattes; the 4th value is the Matte Overlay strength |
| | Overlay UI Color (RGBA) | Colour of the AI crop outlines and of the list's frame and title |
| | Canvas Overlay Scale | Size of handles, labels and the list |
| Pre Processing | Input Levels Black / White / Gamma | Levels of the picture the AI sees (output picture unchanged) |
| | Binarize Threshold (0-255) | How sure the rough mask must be before refining |
| | Remove Sprinkles (px), Fill Holes (px) | Remove specks / fill holes smaller than this area |
| | Binary Edge Smooth, Mask Shrink/Grow | Smooth the rough outline; pull it in or out |
| | Working Size | Longest side the AI finds and tracks at |
| Post Processing | Mask Composite Mode | Add / Subtract / Intersect with the Source's own alpha, or Replace (no alpha in the Source: the AI matte) |
| | Output Levels Black / White / Gamma | Harden or soften the matte |
| | Guided Filter Radius / Eps | Snap the matte edge to the picture's edges |
| | Feather, Mask Offset X / Y, Invert | Blur, move or flip the matte |
| Edge Stabilization | Stabilize Edges Over Time, Strength, Motion Sensitivity | Less edge flicker (see Edge Stabilization) |
| Memory and Undo | Tracked Mask RAM, Undo Steps, Undo, Redo | RAM for tracked mattes; undo history |
| Help and Diagnostics | Version, Open Documentation, Open Logs Folder, Detailed Logging, Server Port, Test Connection | Version 2.3.0; this manual; `%USERPROFILE%\FreeAiMatte\logs` (plugin.log, server.log) |
| License | License text, Open License Folder | Models used and their licenses |

## Where files are

| What | Where |
|---|---|
| Installed plugin | `C:\Program Files\Common Files\OFX\Plugins\FreeAiMatte.ofx.bundle` (Resolve and Nuke both read it) |
| AI server + Python env | `%USERPROFILE%\FreeAiMatte\server` |
| Downloaded models | `%USERPROFILE%\.cache\huggingface\hub` |

Server settings (GPU memory limit, SAM 3 or backup, port) are at the top of
`%USERPROFILE%\FreeAiMatte\server\start_server.bat`; see docs/INSTALL.md.

| Logs | `%USERPROFILE%\FreeAiMatte\logs` (plugin.log, server.log) |
| Baked mattes (default) | `%USERPROFILE%\FreeAiMatte\cache` |
