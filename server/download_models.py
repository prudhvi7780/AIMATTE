"""Downloads the AI models AI MATTE uses into the Hugging Face cache
(%USERPROFILE%\\.cache\\huggingface\\hub), so the first render does not wait for them.

    .venv\\Scripts\\python.exe download_models.py            # the free models (about 2.9 GB)
    .venv\\Scripts\\python.exe download_models.py --sam3     # also SAM 3 (needs approved access)
    .venv\\Scripts\\python.exe download_models.py --sam31    # also the SAM 3.1 tracker (about 3.5 GB)
    .venv\\Scripts\\python.exe download_models.py --ma2      # also the MatAnyone 2 refiner (0.15 GB)

Each model is loaded once on the CPU, exactly as the server loads it, so every file the
server needs is fetched. Running it again only checks the files; nothing downloads twice.
"""
import argparse
import gc
import os
import sys


def load(proc_cls, model_cls, repo):
    proc_cls.from_pretrained(repo)
    m = model_cls.from_pretrained(repo)
    del m
    gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sam3", action="store_true", help="also download SAM 3 (needs approved access + hf auth login)")
    ap.add_argument("--sam31", action="store_true", help="also download the SAM 3.1 tracker weights (about 3.5 GB)")
    ap.add_argument("--ma2", action="store_true", help="also download the MatAnyone 2 refiner (0.15 GB)")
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

    if args.sam31:
        def sam31(repo):
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import sam31_tracker
            if not sam31_tracker.available():
                raise RuntimeError("the SAM 3.1 tracker code (sam3 package) is not installed")
            from huggingface_hub import hf_hub_download
            hf_hub_download(repo, sam31_tracker.WEIGHTS)
            hf_hub_download(repo, "LICENSE")
        todo.append(("SAM 3.1 tracker (Tracker Model = SAM 3.1)", "AEmotionStudio/sam3.1", sam31))

    if args.ma2:
        def ma2(repo):
            import importlib.util
            if importlib.util.find_spec("matanyone2") is None:
                raise RuntimeError("the MatAnyone 2 code (matanyone2 package) is not installed")
            from huggingface_hub import hf_hub_download
            for name in ("config.json", "model.safetensors", "LICENSE"):
                hf_hub_download(repo, name)
        todo.append(("MatAnyone 2 refiner (Refiner Model = MatAnyone 2, optional)", "PeiqingYang/MatAnyone2", ma2))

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
    optional = {"AEmotionStudio/sam3.1", "PeiqingYang/MatAnyone2"}
    if set(failed) <= optional:
        if "AEmotionStudio/sam3.1" in failed:
            print("The SAM 3.1 tracker is optional (Tracker Model = SAM 3.1); SAM 2.1 works without it.")
        if "PeiqingYang/MatAnyone2" in failed:
            print("MatAnyone 2 is optional (Refiner Model = MatAnyone 2); the ViTMatte refiners work without it.")
        return 0
    if set(failed) == {"facebook/sam3"}:
        print("SAM 3 is optional. AI MATTE works without it (it uses Grounding DINO + SAM 2.1).")
        print("To get it: accept the license at https://huggingface.co/facebook/sam3, run")
        print("  .venv\\Scripts\\hf.exe auth login   and then this script again with --sam3.")
        return 0
    print("Check your internet connection and run this again.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
