"""Activation et retrait propres des accélérations."""
from contextlib import contextmanager, nullcontext

from . import deepcache_wrapper, lcm, materiel, tome_wrapper


@contextmanager
def methode(pipe, m):
    """Accélérations actives pendant toute une méthode."""
    with (lcm.activer(pipe) if m.get("lcm") else nullcontext()), \
         (tome_wrapper.activer(pipe, m["tome"]) if m.get("tome") else nullcontext()), \
         (materiel.attention_classique(pipe) if m.get("attention") == "classique" else nullcontext()), \
         (materiel.compiler(pipe) if m.get("compile") else nullcontext()):
        yield


def par_image(pipe, m):
    """DeepCache doit être réinitialisé à chaque image."""
    if m.get("deepcache"):
        return deepcache_wrapper.activer(pipe, m["deepcache"])
    return nullcontext()
