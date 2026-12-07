"""Downloads the AI models AI MATTE uses into the Hugging Face cache
(%USERPROFILE%\\.cache\\huggingface\\hub), so the first render does not wait for them.

    .venv\\Scripts\\python.exe download_models.py            # the free models (about 2.9 GB)
    .venv\\Scripts\\python.exe download_models.py --sam3     # also SAM 3 (needs approved access)

Each model is loaded once on the CPU, exactly as the server loads it, so every file the
server needs is fetched. Running it again only checks the files; nothing downloads twice.
"""
import argparse
import gc
import sys


def load(proc_cls, model_cls, repo):
    proc_cls.from_pretrained(repo)
    m = model_cls.from_pretrained(repo)
    del m
    gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sam3", action="store_true", help="also download SAM 3 (needs approved access + hf auth login)")
    args = ap.parse_args()

    import transformers as tf

    todo = [
        ("ViTMatte Hair edge refiner (default)", "hustvl/vitmatte-base-distinctions-646",
         lambda r: load(tf.VitMatteImageProcessor, tf.VitMatteForImageMatting, r)),
        ("ViTMatte Classic edge refiner", "hustvl/vitmatte-base-composition-1k",
         lambda r: load(tf.VitMatteImageProcessor, tf.VitMatteForImageMatting, r)),
        ("Grounding DINO (finds objects from text)", "IDEA-Research/grounding-dino-base",
         lambda r: load(tf.AutoProcessor, tf.AutoModelForZeroShotObjectDetection, r)),
        ("SAM 2.1 (masks)", "facebook/sam2.1-hiera-large",
         lambda r: load(tf.Sam2Processor, tf.Sam2Model, r)),
        ("SAM 2.1 (tracking)", "facebook/sam2.1-hiera-large",
         lambda r: load(tf.Sam2VideoProcessor, tf.Sam2VideoModel, r)),
    ]
    if args.sam3:
        todo += [
            ("SAM 3 (optional, gated)", "facebook/sam3", lambda r: load(tf.Sam3Processor, tf.Sam3Model, r)),
            ("SAM 3 tracker (optional, gated)", "facebook/sam3",
             lambda r: load(tf.Sam3TrackerProcessor, tf.Sam3TrackerModel, r)),
        ]

    failed = []
    for what, repo, fn in todo:
        print("\n== %s\n   %s" % (what, repo), flush=True)
        try:
            fn(repo)
            print("   OK", flush=True)
        except Exception as e:  # noqa: BLE001 - report and go on with the next model
            print("   FAILED: %s: %s" % (type(e).__name__, (str(e).splitlines() or [""])[0][:200]), flush=True)
            failed.append(repo)
    if not failed:
        print("\nAll models are ready.")
        return 0
    print("\nNot downloaded: %s" % ", ".join(sorted(set(failed))))
    if set(failed) == {"facebook/sam3"}:
        print("SAM 3 is optional. AI MATTE works without it (it uses Grounding DINO + SAM 2.1).")
        print("To get it: accept the license at https://huggingface.co/facebook/sam3, run")
        print("  .venv\\Scripts\\hf.exe auth login   and then this script again with --sam3.")
        return 0
    print("Check your internet connection and run this again.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
