"""Image de contrôle."""
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))
from adaptdiff import pipeline

cfg = pipeline.lire_config(RACINE / "configs" / "base.yaml")
pipe = pipeline.charger(cfg)
pipeline.choisir_solveur(pipe, "ddim")
r = pipeline.generer(pipe, "a red bicycle against a wall", 0, 50)
Path("outputs").mkdir(exist_ok=True)
r["image"].save("outputs/test_00.png")
print(f"OK : {r['temps_s']} s, pic mémoire {r['memoire_go']} Go -> outputs/test_00.png")
