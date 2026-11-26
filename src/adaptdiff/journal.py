"""Journal CSV des expériences (section 4.3), avec reprise après coupure."""
import csv
from pathlib import Path

COLONNES = ["identifiant", "methode", "solveur", "pas_demandes", "pas_effectifs",
            "guidance", "resolution", "prompt_id", "graine", "temps_s",
            "memoire_go", "image", "date", "commit"]


def deja_faits(chemin):
    chemin = Path(chemin)
    if not chemin.exists():
        return set()
    with chemin.open(encoding="utf-8", newline="") as f:
        return {ligne["identifiant"] for ligne in csv.DictReader(f)}


def ajouter(chemin, ligne):
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    nouveau = not chemin.exists()
    with chemin.open("a", encoding="utf-8", newline="") as f:
        ecrivain = csv.DictWriter(f, fieldnames=COLONNES)
        if nouveau:
            ecrivain.writeheader()
        ecrivain.writerow(ligne)
