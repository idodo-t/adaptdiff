"""Génère un lot d'images. Reprend là où il s'est arrêté.
Exemple : python scripts/generer.py --jeu test --n 50 --graines 0 --methodes ref50 dpm20
"""
import argparse, csv, datetime, json, shutil, subprocess, sys, traceback
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))
from adaptdiff import accel, journal, pipeline
from adaptdiff.adaptatif import variantes

FICHIERS = {"calibration": "calibration_300.txt", "test": "test_700.txt",
            "manuels": "manuels_50.csv"}


def lire_prompts(jeu):
    chemin = RACINE / "prompts" / FICHIERS[jeu]
    with chemin.open(encoding="utf-8") as f:
        if chemin.suffix == ".csv":
            return [(l["id"], l["prompt"]) for l in csv.DictReader(f)]
        lignes = [l.strip() for l in f if l.strip()]
    return [(str(i), l.split("\t")[-1]) for i, l in enumerate(lignes)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jeu", choices=FICHIERS, default="test")
    p.add_argument("--n", type=int, help="nombre de prompts (tous par défaut)")
    p.add_argument("--graines", type=int, nargs="+")
    p.add_argument("--methodes", nargs="+")
    p.add_argument("--sortie", default="outputs")
    a = p.parse_args()

    cfg = pipeline.lire_config(RACINE / "configs" / "base.yaml")
    prompts = lire_prompts(a.jeu)[: a.n]
    graines = a.graines or cfg["graines"]
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=RACINE,
                            capture_output=True, text=True).stdout.strip()
    pipe = pipeline.charger(cfg)
    sortie = Path(a.sortie)

    echecs = []
    for nom in a.methodes or cfg["methodes"]:
        m = cfg["methodes"][nom]
        guidance = m.get("guidance", cfg["guidance"])
        fichier = sortie / "csv" / f"{a.jeu}_{nom}.csv"
        courbes = fichier.with_name(f"{a.jeu}_{nom}_deltas.jsonl")
        faits = journal.deja_faits(fichier)
        a_faire = [(pid, t, g) for pid, t in prompts for g in graines
                   if f"{nom}_{a.jeu}_{pid}_{g}" not in faits]
        dossier = sortie / "images" / a.jeu / nom
        dossier.mkdir(parents=True, exist_ok=True)
        try:
            if a_faire:
                with accel.methode(pipe, m):
                    pipeline.choisir_solveur(pipe, m["solveur"])
                    # Échauffement du GPU, non mesuré.
                    with accel.par_image(pipe, m):
                        pipeline.generer(pipe, "warm up", 0, m["pas"], guidance, cfg["resolution"])
                    for pid, texte, graine in a_faire:
                        arret = (variantes.politique(m["adaptatif"], cfg["adaptatif"], texte)
                                 if "adaptatif" in m else None)
                        with accel.par_image(pipe, m):
                            r = pipeline.generer(pipe, texte, graine, m["pas"], guidance,
                                                 cfg["resolution"], arret=arret)
                        ident = f"{nom}_{a.jeu}_{pid}_{graine}"
                        image = dossier / f"{pid}_{graine}.png"
                        r["image"].save(image)
                        journal.ajouter(fichier, {
                            "identifiant": ident, "methode": nom, "solveur": m["solveur"],
                            "pas_demandes": m["pas"], "pas_effectifs": r["pas_effectifs"],
                            "guidance": guidance, "resolution": cfg["resolution"],
                            "prompt_id": pid, "graine": graine, "temps_s": r["temps_s"],
                            "memoire_go": r["memoire_go"], "image": str(image),
                            "date": datetime.datetime.now().isoformat(timespec="seconds"),
                            "commit": commit})
                        with courbes.open("a", encoding="utf-8") as f:
                            f.write(json.dumps({"identifiant": ident, "deltas": r["deltas"]}) + "\n")
                        print(ident, r["temps_s"], "s,", r["pas_effectifs"], "pas")
        except Exception:
            traceback.print_exc()
            echecs.append(nom)
        brut = RACINE / "results" / "raw"
        brut.mkdir(parents=True, exist_ok=True)
        for f in (fichier, courbes):
            if f.exists():
                shutil.copy(f, brut / f.name)
        print("Méthode terminée :", nom)
    print("Méthodes en échec :", echecs or "aucune")


if __name__ == "__main__":
    main()
