"""AI ALPHA GEN - menu entries (Nodes toolbar > CorridorKey, next to AI MATTE)."""
import nuke

try:
    import ai_alpha_gen  # noqa: F401  (checks the module loads)
    _m = nuke.menu("Nodes").addMenu("CorridorKey", icon="Keyer.png")
    _m.addCommand("AI ALPHA GEN", "import ai_alpha_gen; ai_alpha_gen.create()")
    _m.addCommand("AI ALPHA GEN: set ComfyUI folder...", "import ai_alpha_gen; ai_alpha_gen.choose_comfyui()")
    _m.addCommand("AI ALPHA GEN: unload models from GPU", "import ai_alpha_gen; ai_alpha_gen.free_gpu()")
    _m.addCommand("AI ALPHA GEN: stop its ComfyUI", "import ai_alpha_gen; ai_alpha_gen.stop_engine()")
except Exception as _exc:  # never break Nuke start-up
    nuke.tprint(f"[AI ALPHA GEN] menu not loaded: {_exc}")
