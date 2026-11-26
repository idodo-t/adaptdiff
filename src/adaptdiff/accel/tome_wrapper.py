from contextlib import contextmanager


@contextmanager
def activer(pipe, ratio):
    import tomesd
    # Compatibilité : tomesd attend des attributs absents des versions récentes de diffusers.
    for module in pipe.unet.modules():
        if module.__class__.__name__ == "BasicTransformerBlock":
            for nom in ("use_ada_layer_norm", "use_ada_layer_norm_zero"):
                if not hasattr(module, nom):
                    setattr(module, nom, False)
    tomesd.apply_patch(pipe, ratio=ratio)
    try:
        yield
    finally:
        tomesd.remove_patch(pipe)
