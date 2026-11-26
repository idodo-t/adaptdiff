"""Première génération de contrôle (phase 1). Lancer : python scripts/premiere_generation.py"""
import os, sys
sys.path.insert(0, "src")
from adaptdiff.pipeline import charger_config, creer_pipeline, generer

cfg = charger_config()
pipe = creer_pipeline(cfg)
image, t, mem = generer(pipe, "a red bicycle leaning against a brick wall", graine=0, cfg=cfg)
os.makedirs("outputs", exist_ok=True)
image.save("outputs/test_00.png")
print(f"OK : {t:.2f} s, pic mémoire {mem:.2f} Go -> outputs/test_00.png")
