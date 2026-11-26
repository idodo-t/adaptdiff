"""Journalisation : une ligne par génération dans un CSV commun."""
import csv, os, subprocess, datetime

COLONNES = ["id", "methode", "solveur", "pas_demandes", "pas_effectifs", "guidance",
            "resolution", "prompt_id", "graine", "temps_s", "memoire_go",
            "chemin_image", "date", "commit"]


def _commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "inconnu"


def ecrire_ligne(csv_path, **champs):
    champs.setdefault("date", datetime.datetime.now().isoformat(timespec="seconds"))
    champs.setdefault("commit", _commit())
    nouveau = not os.path.exists(csv_path)
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLONNES)
        if nouveau:
            w.writeheader()
        w.writerow({c: champs.get(c, "") for c in COLONNES})


def deja_fait(csv_path):
    """Ensemble des identifiants déjà générés (pour reprendre après une coupure)."""
    if not os.path.exists(csv_path):
        return set()
    with open(csv_path, encoding="utf-8") as f:
        return {row["id"] for row in csv.DictReader(f)}
