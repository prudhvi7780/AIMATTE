# AI ALPHA GEN (Nuke node)

A separate Nuke node next to AI MATTE: a whole-shot alpha matte from the
**LTX-2.5 Alpha-Gen IC-LoRA** (Lightricks). No prompt and no mask: the model
decides what the foreground is. To pick ONE object, use AI MATTE.

## How it works

1. **Generate Alpha** renders the plate (display-referred, 16-bit PNG) to the
   node's cache folder.
2. The node starts **one background process**, `alphagen_engine.py`, with
   ComfyUI's own Python. It loads the code and models of your ComfyUI install
   **as a library**. There is no ComfyUI server, window or port, and of the
   custom nodes only ComfyUI-LTXVideo is loaded.
3. It runs the official LTX-2.5 V2V IC-LoRA graph (empty prompt, distilled,
   8 steps) on overlapping windows of frames. The overlaps are cross-faded.
4. It writes a 16-bit matte per frame, the node reads it back, and **the process
   exits**. Nothing stays running and nothing stays on the GPU.

## Small GPUs (6-8 GB)

- **GPU memory** knob (default **8 GB**): the most GPU memory the job may use.
  The parts of the model that don't fit stay in system RAM and are copied to the
  GPU when needed. The GPU still does all the work.
- The 22B transformer is kept in **fp8** (20 GB instead of 40 GB).
- The prompt is always empty, so the 25 GB Gemma text encoder runs **once ever**.
  Its 26 KB result is saved as `empty_prompt_ltx25.pt` next to the engine, and
  every later job skips the encoder.
- The transformer is unloaded before decoding. The encode and decode tile sizes
  are picked for the budget (no seams at any of them).

## Needs

- An NVIDIA GPU with 6 GB or more, and **about 48 GB of free system RAM** (the
  model waits in RAM)
- ComfyUI (portable / Easy-Install: a folder with `python_embeded` and `ComfyUI`)
  with the ComfyUI-LTXVideo custom nodes
- In ComfyUI's models folders: `ltx-2.5-22b-distilled-transformer-bf16.safetensors`,
  `gemma4-12b-with-proj-ltx-2.5-bf16.safetensors`, `ltx-2.5-video-vae-bf16.safetensors`,
  `ltx-2.5-audio-vae-bf16.safetensors` (Lightricks/LTX-2.5), and in `models/loras`
  `ltx-2.5-22b-ic-lora-alpha-gen-0.9.safetensors` (Lightricks/LTX-2.5-22b-IC-LoRA-Alpha-Gen)

Tested with Nuke 15.2 and 17.1 (same matte from both).

## Install

Copy `ai_alpha_gen.py`, `alphagen_engine.py` and `menu.py` to a folder on Nuke's
plugin path. Then, in Nuke, choose Nodes > CorridorKey > AI ALPHA GEN: set ComfyUI folder...

## Measured (RTX 4090 limited by the GPU memory knob, 74 frames of 2K)

| GPU memory knob | quality | GPU memory used (peak) | time, 74 frames | system RAM |
|---|---|---|---|---|
| 8 GB | 1024 | 7.6 GB | 2.5 min | 38 GB |
| 6 GB | 1024 | 5.5 GB | 2.9 min | 43 GB |
| 8 GB | 1920 | 7.6 GB | 8.3 min | 43 GB |
| 6 GB | 1920 | 5.8 GB | 8.9 min | 47 GB |

"GPU memory used" is the job's own use, measured with nvidia-smi, with what other
apps were using taken off. The 4090 was limited with the knob: a real 6 or 8 GB
card is slower than a 4090, so expect longer times. The fp8 matte differs from
the full-precision (bf16) one by 0.55% on average.

## License

LTX-2.5 and the Alpha-Gen IC-LoRA are by Lightricks under the LTX-2.x Community
License (https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x). This node
ships no model weights. Companies with $10M or more annual revenue need a
commercial agreement with Lightricks.
