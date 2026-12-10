# AI ALPHA GEN (Nuke node)

A separate Nuke node next to AI MATTE: a whole-shot alpha matte from the
**LTX-2.5 Alpha-Gen IC-LoRA** (Lightricks). No prompt and no mask: the model
decides what the foreground is. To pick ONE object, use AI MATTE.

How it works: the node renders the plate (display-referred, 16-bit PNG) to its
cache folder, `alphagen_engine.py` runs the official LTX-2.5 V2V IC-LoRA graph
(empty prompt, distilled 8 steps) through a headless ComfyUI on port 8199, in
overlapping windows that are cross-faded, and the 16-bit matte is read back.

## Needs

- ComfyUI (portable / Easy-Install: a folder with `python_embeded` and `ComfyUI`)
  with ComfyUI-LTXVideo and ComfyUI-VideoHelperSuite
- In ComfyUI's models folders: `ltx-2.5-22b-distilled-transformer-bf16.safetensors`,
  `gemma4-12b-with-proj-ltx-2.5-bf16.safetensors`, `ltx-2.5-video-vae-bf16.safetensors`,
  `ltx-2.5-audio-vae-bf16.safetensors` (Lightricks/LTX-2.5) and in `models/loras`
  `ltx-2.5-22b-ic-lora-alpha-gen-0.9.safetensors` (Lightricks/LTX-2.5-22b-IC-LoRA-Alpha-Gen)

## Install

Copy `ai_alpha_gen.py`, `alphagen_engine.py` and `menu.py` to a folder on Nuke's
plugin path, then in Nuke: Nodes > CorridorKey > AI ALPHA GEN: set ComfyUI folder...

## Speed (RTX 4090, 74 frames of 2K)

| quality | window | time |
|---|---|---|
| 1024 | 81 | ~2-3 min |
| 1536 | 41 | ~6 min |
| 1920 | 41 | ~7 min |

The first run after starting also loads ~65 GB of models from disk.

## License

LTX-2.5 and the Alpha-Gen IC-LoRA are by Lightricks under the LTX-2.x Community
License (https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x). This node
ships no model weights. Companies with $10M or more annual revenue need a
commercial agreement with Lightricks.
