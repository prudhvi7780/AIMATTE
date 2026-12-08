# Installing AI MATTE

This guide takes you from a fresh Windows PC to a working **AI MATTE** node in Nuke or
DaVinci Resolve, step by step.

- [1. What gets installed](#1-what-gets-installed)
- [2. System requirements (graphics card / VRAM)](#2-system-requirements)
- [3. Install (one click)](#3-install-one-click)
- [4. First use and checking that it works](#4-first-use-and-checking-that-it-works)
- [5. Optional: SAM 3](#5-optional-sam-3)
- [6. Build from source (developers)](#6-build-from-source-developers)
- [7. Server settings (GPU memory, port)](#7-server-settings)
- [8. Updating](#8-updating)
- [9. Uninstalling](#9-uninstalling)
- [10. Problems and fixes](#10-problems-and-fixes)

---

## 1. What gets installed

AI MATTE has two parts that work together:

| Part | What it is | Where it goes |
|---|---|---|
| **The plugin** | `FreeAiMatte.ofx.bundle`, a small OFX plugin (C++) that adds the AI MATTE node | `C:\Program Files\Common Files\OFX\Plugins\` (Nuke and Resolve both read this folder) |
| **The AI server** | A Python program that runs the AI models on your graphics card | `%USERPROFILE%\FreeAiMatte\server\` (for example `C:\Users\YourName\FreeAiMatte\server`) |
| **The AI models** | Downloaded once from Hugging Face (about 6.5 GB; 3.0 GB without SAM 3.1) | `%USERPROFILE%\.cache\huggingface\hub\` |

```
 Nuke / Resolve                           AI server (Python, on your GPU)
 ┌───────────────────────┐   127.0.0.1    ┌──────────────────────────────────────┐
 │ AI MATTE node         │ ── frame ────▶ │ Grounding DINO + SAM 2.1 (or SAM 3)  │
 │ (FreeAiMatte.ofx)     │ ◀── matte ──── │   → rough mask, tracking             │
 └───────────────────────┘   port 50551   │ ViTMatte → soft edges, hair          │
                                          └──────────────────────────────────────┘
```

The plugin starts the server by itself the first time a frame is rendered. Everything
runs on your own computer: **no footage is uploaded anywhere**. The internet is only
used to download the software and the AI models.

The AI models used:

| Model | Job | License |
|---|---|---|
| Grounding DINO (base) | Finds objects from a text prompt | Apache 2.0 |
| SAM 3.1 (tracker) | Tracks the objects through the shot (default tracker); finds them again after they were fully hidden | Meta SAM License |
| SAM 2.1 (hiera-large) | Makes the mask from a box or points; tracks on GPUs where SAM 3.1 cannot run | Apache 2.0 |
| ViTMatte Hair (Distinctions-646) | Soft edges and hair strands (default refiner) | MIT code, weights for non-commercial research |
| ViTMatte Classic (Composition-1k) | Alternative edge refiner | MIT code, weights for non-commercial research |
| MatAnyone 2 (optional, 0.15 GB) | Video matting of people (Refiner Model = MatAnyone 2); `SETUP.bat -NoMatAnyone2` skips it | S-Lab License 1.0: non-commercial use only |
| SAM 3 (optional) | Newer mask and tracking model; used automatically if you have access | Meta SAM License (gated) |

---

## 2. System requirements

### Graphics card (GPU) and VRAM

AI MATTE needs an **NVIDIA graphics card**. The amount of graphics memory (VRAM)
decides whether it runs:

| Graphics card memory (VRAM) | Result | Example cards |
|---|---|---|
| 4 GB or less | **Not supported** (runs out of memory) | GTX 1650, RTX 3050 4 GB Laptop |
| **6 GB** | **Minimum.** Works with the default settings, including 4K plates; tracks with SAM 2.1 (SAM 3.1 needs 8 GB). Close other GPU-heavy apps; keep *Working Size* at 1920 or lower | RTX 2060, RTX 3060 Laptop, RTX 4050 Laptop |
| **8 GB** | **Recommended minimum.** Room for Nuke/Resolve and the AI together; tracks with SAM 3.1 (RTX 30 series or newer) | RTX 3060 Ti, RTX 3070, RTX 4060, RTX 2080 |
| 12 - 16 GB | Comfortable; also for SAM 3 | RTX 3060 12 GB, RTX 4070, RTX 3080, RTX 4080 |
| 24 GB or more | What AI MATTE was developed and tested on | RTX 3090, **RTX 4090**, RTX 5090 |

**How much VRAM AI MATTE uses.** The AI server limits itself so that the rest of the
card stays free for Nuke or Resolve:

- On cards with **8 GB or more**, the AI uses **at most 6 GB**.
- On smaller cards it uses the card's memory **minus 2 GB** (for example 4 GB on a 6 GB card).
- Windows also uses about 0.5 GB for the AI program itself.
- If the limit is reached, the node shows *"GPU memory full"* instead of freezing the
  computer. You can change the limit (see [section 7](#7-server-settings)).

**What was measured** (on an RTX 4090, 24 GB, Windows 10):

| AI memory limit | 4K (4096 x 3112) hair plate, default settings |
|---|---|
| 6 GB (default) | Works |
| 4 GB | Works, no memory errors, about 2.5 s per frame |
| 3 GB | Fails: "GPU memory full" |

**Tracker and VRAM** (RTX 4090, test shots at the default Working Size 1920, highest
memory use while tracking with the hair edge refiner):

| Tracker | AI memory used | Used when |
|---|---|---|
| SAM 3.1 (default) | about **4.6 GB** | RTX 30 series or newer **and** an AI memory limit of 5 GB or more (cards with 8 GB or more) |
| SAM 2.1 | about **3.7 GB** | RTX 20 / GTX 16, 6 GB cards (limit 4 GB), or SETUP run with `-NoSam31` |

Every node tracks with SAM 3.1; there is nothing to choose. The server switches to SAM 2.1
by itself only on a card where SAM 3.1 cannot run, and `server.log` says why. With a 4 GB limit, SAM 3.1 plus the edge
refiner ran out of memory in testing, which is why 6 GB cards use SAM 2.1.

From the 4K measurements, the AI needs about **4 GB** of graphics memory. With Windows and Nuke/Resolve also
using the card, the smallest card that works is **6 GB**. Only the RTX 4090 has been
tested; other cards are expected to work by these numbers, and reports are welcome.

**Speed** (RTX 4090): about 0.25 s per frame when tracking at 720p; about 2.5 s per
frame on a 4K plate with full-resolution edges and edge stabilization. Slower cards
take longer.

**GPU generation.** PyTorch (CUDA 12.8) supports **RTX 20 series / GTX 16 series and
newer** (Turing, Ampere, Ada, Blackwell). GTX 10 series (Pascal) and older are **not
supported**. RTX 20 and GTX 16 cards have no bfloat16 support, so AI MATTE runs there in
full precision: it works but is slower and uses more memory (8 GB recommended).

**AMD / Intel graphics and Mac** are not supported. Without an NVIDIA card the server
falls back to the CPU, which works but takes minutes per frame.

**NVIDIA driver:** version **570 or newer** (needed by CUDA 12.8). Check it with
`nvidia-smi` in a Command Prompt.

### Everything else

| Item | Minimum | Recommended |
|---|---|---|
| Windows | Windows 10 64-bit | Windows 10 / 11 64-bit |
| System RAM | 16 GB | 32 GB or more (tracked mattes are kept in RAM: 20% of RAM by default) |
| Free disk space | 15 GB (Python environment about 4.8 GB + models about 6.5 GB + downloads) | 25 GB on an SSD |
| Python | Installed automatically by SETUP.bat (3.12) | |
| Internet | Needed during install (about 11 GB of downloads) | |
| Nuke | Tested: **Nuke 15.2** and **Nuke 17.1** | |
| DaVinci Resolve | Not tested yet (OFX plugins work in Resolve and Resolve Studio; please report results) | |

---

## 3. Install (one click)

You only need an NVIDIA driver. **SETUP.bat** does everything else by itself, including
Python.

### Step 1 - Check the NVIDIA driver

Press **Win + R**, type `cmd`, press Enter, type `nvidia-smi` and press Enter. The top line
shows *Driver Version*: it must be **570 or newer**. If it is older (or the command is not
found), update the driver in the **NVIDIA App** > *Drivers*, or from
<https://www.nvidia.com/Download/index.aspx>. Most Nuke and Resolve PCs already have a
new enough driver.

### Step 2 - Download AI MATTE

On the GitHub page click the green **Code** button > **Download ZIP** (or download
`AIMATTE-2.2.0-win64.zip` from **Releases** on the right; both contain the same files).
Right-click the zip > **Extract All...** and extract it, for example to `C:\AIMATTE`.

```
C:\AIMATTE\
  SETUP.bat                 <- double-click this
  UNINSTALL.bat
  FreeAiMatte.ofx.bundle\   the plugin (already built)
  server\                   the AI server program
  scripts\                  what SETUP.bat runs
  docs\, licenses\, README.md, CHANGELOG.md, LICENSE
  plugin\, third_party\     source code (only for developers)
```

### Step 3 - Double-click SETUP.bat

1. Double-click **`SETUP.bat`**. If Windows shows *"Windows protected your PC"*, click
   **More info > Run anyway** (the scripts are plain text files; open them in Notepad to
   see what they do).
2. Keep the window open. It works through these steps by itself:

| Step | What happens | Time (first run) |
|---|---|---|
| 1/6 | Checks your graphics card, its VRAM and the driver (warns if too small or too old) | seconds |
| 2/6 | Finds Python 3.10 - 3.13. **If there is none, downloads the official Python 3.12 from python.org, checks its digital signature and installs it for your user only** (no admin, does not change other Python installs) | 0 - 2 min |
| 3/6 | Copies the AI server to `%USERPROFILE%\FreeAiMatte\server` | seconds |
| 4/6 | Makes a private Python environment and installs PyTorch (CUDA 12.8), transformers and OpenCV (about 5 GB) | 5 - 20 min |
| 5/6 | Checks that PyTorch sees your GPU: prints `CUDA GPU: <your card>` | seconds |
| 6/6 | Downloads the AI models (about 6.5 GB, including the SAM 3.1 tracker and MatAnyone 2) | 5 - 20 min |
| Plugin | Copies the plugin into `C:\Program Files\Common Files\OFX\Plugins`. Windows asks **"Do you want to allow this app to make changes?"**: click **Yes** | seconds |

3. When you see **DONE**, press a key to close the window. Restart Nuke or Resolve if they
   were open.

That's all. Running SETUP.bat again later is safe: it skips what is already there, so
it also works as a **repair** (and to continue after a lost internet connection).

If something goes wrong the window shows the error in red; see
[Problems and fixes](#10-problems-and-fixes).

Options for experts (run from PowerShell in the AI MATTE folder):
`powershell -ExecutionPolicy Bypass -File scripts\setup_server.ps1 -SkipModels`
(models download on the first render instead), `-Sam3` (also SAM 3, see
[section 5](#5-optional-sam-3)) or `-NoSam31` (no SAM 3.1 tracker: 3.5 GB less, tracking
uses SAM 2.1). `SETUP.bat -NoSam31` from a Command Prompt does the same.

---

## 4. First use and checking that it works

### In Nuke

1. Start Nuke. Load a clip with a **Read** node.
2. Click in the Node Graph, press **Tab**, type **AI MATTE**, press Enter.
   The node appears as **AI MATTE1** (category *AI*). Connect your clip to its **Source** input.
3. Open the node's properties. Open **Help and Diagnostics** and click **Test Connection**.
   - The first time, the AI server starts: a minimized window called **AI MATTE server**
     appears in the taskbar, and the message says *"AI server is starting ... about 1-2
     minutes"*. Wait a minute and click **Test Connection** again.
   - When it is ready the message starts with **"AI server on port 50551:"** and names the
     models in use.
   - **Version** shows `2.2.0`.
4. Open **Object Tools**, tick **Add Bbox Object**, and drag a box around a person in the
   Viewer. After a moment the matte appears (red tint = object 1).
5. Play or scrub: the object is tracked through the shot.

### In DaVinci Resolve

1. Start Resolve (restart it if it was open during the install).
2. **Color page**: open **Effects** (top right) > **OpenFX** > **AI** > **AI MATTE** and drag
   it onto a node. **Edit page**: Effects Library > **OpenFX** > **AI MATTE**, drag onto a clip.
   **Fusion page**: Effects Library > OpenFX > AI > AI MATTE.
3. In the Inspector, use the same controls as in Nuke (Object Tools > Add Bbox Object,
   then drag a box in the viewer).

Resolve has not been tested yet. If something does not work there, please open an
issue with your Resolve version and the log files (see below).

### The log files

Help and Diagnostics > **Open Logs Folder** opens `%USERPROFILE%\FreeAiMatte\logs`:

- `server.log` - what the AI server did, including your GPU, the memory limit and errors.
- `plugin.log` - errors from the node. Tick **Detailed Logging** to log every frame.

The first lines of `server.log` show what the server found, for example:

```
GPU: NVIDIA GeForce RTX 4090, 24.0 GB
GPU memory cap: 6.0 GB of 24.0 GB
Ready. Text/point backend: Grounding DINO + SAM 2.1 (backup)
```

For how to use every control, see the **[User Guide](USER_GUIDE.md)** (also in the
node's *User Guide* tab and under Help and Diagnostics > **Open Documentation**).

---

## 5. Optional: SAM 3

AI MATTE works fully without SAM 3, using Grounding DINO + SAM 2.1. SAM 3 is Meta's newer
model. It is free but **gated**: you have to ask for access with your own Hugging Face
account. Once you have it, the server uses SAM 3 automatically (it checks every 30
minutes).

1. Make a free account at <https://huggingface.co/join> and log in.
2. Open <https://huggingface.co/facebook/sam3>, read the license and click
   **Agree and access repository**. Wait until the page says you have access (this can
   take from minutes to a few days).
3. Create a token: <https://huggingface.co/settings/tokens> > **Create new token** >
   type **Read** > Create. Copy it.
4. Log in on this PC (paste the token when asked; it is saved only on this PC):

   ```powershell
   & "$env:USERPROFILE\FreeAiMatte\server\.venv\Scripts\hf.exe" auth login
   ```

   **Never share your token or your Hugging Face password with anyone**, and never put
   it in a script, a screenshot or a GitHub issue.

5. Download SAM 3:

   ```powershell
   & "$env:USERPROFILE\FreeAiMatte\server\.venv\Scripts\python.exe" "$env:USERPROFILE\FreeAiMatte\server\download_models.py" --sam3
   ```

6. Restart the AI server (close the *AI MATTE server* window; the plugin starts it again).
   `server.log` then says `Text/point backend: SAM 3`.

SAM 3 is a bigger model; 8 GB of VRAM or more is recommended for it. It has not been
tested with AI MATTE yet.

---

## 6. Build from source (developers)

Only needed if you want to change the plugin. The release zip already contains the
built plugin.

### Tools

1. **Git**: <https://git-scm.com/download/win>
2. **Visual Studio 2022 Build Tools** (free): <https://visualstudio.microsoft.com/downloads/>
   > *Tools for Visual Studio* > **Build Tools for Visual Studio 2022**. In the installer
   tick **Desktop development with C++** (this includes MSVC, the Windows SDK and CMake).
   Visual Studio 2022 Community with the same workload works too.
3. The **NVIDIA driver**, as in [section 3](#3-install-one-click). Python is installed by SETUP.bat.

### Steps

```powershell
git clone https://github.com/prudhvi7780/AIMATTE.git C:\AIMATTE-src
```

```powershell
cd C:\AIMATTE-src
```

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\build.ps1
```

```powershell
.\SETUP.bat
```

- `scripts\build.ps1` finds Visual Studio, configures CMake, compiles in
  `%USERPROFILE%\FreeAiMatte\build` (a short path, because MSBuild has a 260-character
  path limit) and replaces the `FreeAiMatte.ofx.bundle` next to SETUP.bat. The OpenFX
  headers are in `third_party\openfx`.
- `SETUP.bat` then installs the server and the new plugin. Installing works even while
  Nuke is open: the old plugin file is renamed and the new one is used after Nuke restarts.

### Project layout

| Path | What |
|---|---|
| `plugin/FreeAiMatte.cpp` | The OFX plugin (OFX 1.4 C API, Winsock client, OpenGL viewer overlay) |
| `plugin/CMakeLists.txt` | Builds `FreeAiMatte.ofx.bundle` (static runtime: no VC++ redistributable needed) |
| `server/server.py` | The AI server (PyTorch + Hugging Face transformers + OpenCV) |
| `server/download_models.py` | Downloads the models in advance |
| `server/requirements.txt` | Python packages (PyTorch is installed separately from the CUDA 12.8 index) |
| `server/start_server.bat` | Starts the server; the plugin runs it automatically |
| `server/test_client.py` | Sends one image to the server, for testing without a host |
| `SETUP.bat`, `UNINSTALL.bat` | One-click install / uninstall |
| `scripts/setup_server.ps1` | Python (installed if missing), AI libraries, models |
| `scripts/install_plugin.ps1` | Copies the plugin into the OFX folder (asks for admin) |
| `scripts/uninstall.ps1`, `scripts/build.ps1` | Uninstall; compile the plugin |
| `FreeAiMatte.ofx.bundle/` | The built plugin, ready to install |
| `third_party/openfx` | OpenFX headers (BSD-3-Clause) |
| `licenses/` | Third-party notices, shipped inside the plugin bundle |
| `docs/` | This guide and the user guide |

### Testing the server without Nuke or Resolve

```powershell
cd "$env:USERPROFILE\FreeAiMatte\server"
```

```powershell
.\.venv\Scripts\python.exe test_client.py C:\path\to\photo.jpg --prompt person
```

This writes `photo_alpha.png` next to the photo.

---

## 7. Server settings

Open `%USERPROFILE%\FreeAiMatte\server\start_server.bat` in Notepad. Near the top is:

```bat
set AIMATTE_ARGS=
```

Add options after the `=`, save, then close the *AI MATTE server* window (the plugin
starts it again with the new settings). Examples:

| Setting | When |
|---|---|
| `set AIMATTE_ARGS=--max-vram-gb 4` | 6 GB card shared with a heavy Nuke/Resolve session |
| `set AIMATTE_ARGS=--max-vram-gb 10` | 16 GB or bigger card, to let the AI use more memory (for big plates or many objects) |
| `set AIMATTE_ARGS=--max-vram-gb 0` | No limit (not recommended: a full card can freeze the PC) |
| `set AIMATTE_ARGS=--backend backup` | Never use SAM 3, even if you have access |
| `set AIMATTE_ARGS=--port 50560` | Another program uses port 50551. Also set **Server Port** in the node's Help and Diagnostics to the same number |

Several options can be combined: `set AIMATTE_ARGS=--max-vram-gb 4 --backend backup`.

Running setup again does not overwrite `start_server.bat`, so your settings stay.

---

## 8. Updating

1. Download the new version (Code > Download ZIP, or Releases) and extract it to a new folder.
2. Double-click **`SETUP.bat`** in the new folder. It updates the server and the plugin; the Python packages
   and models that are already there are reused, so it is much faster than the first time.
3. Restart Nuke / Resolve, and close the *AI MATTE server* window so the new server starts.

Scripts and projects made with older versions open normally.

---

## 9. Uninstalling

Double-click **`UNINSTALL.bat`**. It removes the plugin (click **Yes** when Windows asks),
and asks you to type **YES** before it also deletes the AI server, logs and baked mattes
in `%USERPROFILE%\FreeAiMatte` (type anything else to keep them).

Python 3.12, if SETUP.bat installed it, stays installed; remove it in Windows
**Settings > Apps** if you no longer need it.

The AI models stay in `%USERPROFILE%\.cache\huggingface\hub` because other AI programs
may share them. To free that space too, delete the folders there that start with
`models--hustvl--vitmatte`, `models--facebook--sam` and `models--IDEA-Research--grounding-dino`.

---

## 10. Problems and fixes

| Problem | Fix |
|---|---|
| *"Python install failed"* or *"not signed by the Python Software Foundation"* | Install Python 3.12 yourself from <https://www.python.org/downloads/windows/> (64-bit installer), then double-click SETUP.bat again. |
| *"running scripts is disabled on this system"* | Start SETUP.bat (it allows its own scripts). If it still appears: right-click the downloaded zip > Properties > tick **Unblock** > OK, extract again. |
| Windows did not ask for permission and the plugin is not installed | The permission window may be hidden behind other windows: check the taskbar, click **Yes**, or run SETUP.bat again. |
| Step 5/6 shows `CUDA GPU: NOT FOUND` | Update the NVIDIA driver to 570 or newer, restart the PC, run SETUP.bat again. GTX 10 series and older cards are not supported. |
| PyTorch or model download fails | Check the internet connection (and any proxy/firewall), then run SETUP.bat again; it continues where it stopped. |
| The node is not in Nuke's Tab menu | Check that `C:\Program Files\Common Files\OFX\Plugins\FreeAiMatte.ofx.bundle\Contents\Win64\FreeAiMatte.ofx` exists, then restart Nuke. Run SETUP.bat again if the file is missing. |
| The node is not in Resolve | Restart Resolve. In Preferences > System > Memory and GPU make sure GPU processing uses **CUDA**. Then check the plugin file as above. |
| Node keeps saying *"AI server is starting ..."* | Wait 1-2 minutes (the first start loads the models) and click **Test Connection**. If no *AI MATTE server* window appears in the taskbar, double-click `%USERPROFILE%\FreeAiMatte\server\start_server.bat` and read the error in that window. |
| *"GPU memory full"* | Lower **Working Size** (Pre Processing), lower **Trimap Dilate** (Refiners), use fewer objects, or close other GPU-heavy programs. On 6 GB cards also see [section 7](#7-server-settings). |
| Very slow (minutes per frame) | The server is running on the CPU. Check `server.log` for the GPU line, and step 5/6 of the setup. |
| Edges flicker | Raise **Stabilization Strength** (Edge Stabilization). |
| Hair looks hard / misses strands | Raise **Trimap Dilate** (Refiners); keep **Refine At = Full Resolution** and **Refiner Model = ViTMatte Hair**. |
| Port 50551 is busy | Another program uses it: change the port in `start_server.bat` and in the node ([section 7](#7-server-settings)). |
| A Nuke script from Nuke 15 shows the node as unknown in Nuke 17 (or the other way) | Nuke 15 saves the node class in lower case and Nuke 17 with capitals. Recreate the node from the Tab menu. |
| Old frames still show after an update | In Nuke: Cache > Clear All. |

Still stuck? Open an issue on GitHub with: your GPU and VRAM, Windows version, Nuke or
Resolve version, and the files `server.log` and `plugin.log` from
`%USERPROFILE%\FreeAiMatte\logs`. Do not attach client footage or any passwords/tokens.
