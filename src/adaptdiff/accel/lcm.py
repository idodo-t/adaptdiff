from contextlib import contextmanager


@contextmanager
def activer(pipe):
    pipe.load_lora_weights("latent-consistency/lcm-lora-sdv1-5")
    try:
        yield
    finally:
        pipe.unload_lora_weights()
