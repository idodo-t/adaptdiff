"""Calcule les métriques d'un jeu. Reprenable.
python scripts/evaluer.py --jeu test --sortie <dossier> [--reelles <dossier val2017>]
"""
import argparse, sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))
import pandas as pd
from PIL import Image
from adaptdiff import metrics, pipeline
from generer import FICHIERS, lire_prompts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jeu", choices=FICHIERS, default="test")
    p.add_argument("--sortie", default="outputs")
    p.add_argument("--reelles")
    a = p.parse_args()
    cfg = pipeline.lire_config(RACINE / "configs" / "base.yaml")
    sortie, ref = Path(a.sortie), cfg["reference"]
    prompts = dict(lire_prompts(a.jeu))
    donnees = pd.concat([pd.read_csv(sortie / "csv" / f"{a.jeu}_{m}.csv", dtype={"prompt_id": str})
                         for m in cfg["methodes"]
                         if (sortie / "csv" / f"{a.jeu}_{m}.csv").exists()])
    detail = sortie / "csv" / f"eval_{a.jeu}.csv"
    faits = set(pd.read_csv(detail).identifiant) if detail.exists() else set()
    mesures = metrics.Mesures()
    for l in donnees.itertuples():
        if l.identifiant in faits:
            continue
        reference = sortie / "images" / a.jeu / ref / f"{l.prompt_id}_{l.graine}.png"
        if not reference.exists():
            continue
        image = Image.open(l.image)
        pd.DataFrame([{"identifiant": l.identifiant,
                       "lpips": mesures.lpips(image, Image.open(reference)),
                       "clip": mesures.clip_score(image, prompts[l.prompt_id])}]
                     ).to_csv(detail, mode="a", index=False, header=not detail.exists())

    tout = donnees.merge(pd.read_csv(detail), on="identifiant")
    noires = tout.image.map(lambda x: Image.open(x).getbbox() is None)
    exclus = set(zip(tout[noires].prompt_id, tout[noires].graine))
    tout = tout[[c not in exclus for c in zip(tout.prompt_id, tout.graine)]]
    print("Paires exclues (filtre de securite) :", sorted(exclus))
    resume = tout.groupby("methode", sort=False).agg(
        n=("identifiant", "count"), temps_moy=("temps_s", "mean"), temps_ecart=("temps_s", "std"),
        memoire_go=("memoire_go", "max"), pas_moy=("pas_effectifs", "mean"),
        pas_med=("pas_effectifs", "median"), lpips_moy=("lpips", "mean"),
        lpips_ecart=("lpips", "std"), clip_moy=("clip", "mean"), clip_ecart=("clip", "std"))
    resume["acceleration"] = resume.temps_moy[ref] / resume.temps_moy
    resume["ecart_clip_pct"] = 100 * (resume.clip_moy / resume.clip_moy[ref] - 1)
    resume["images_par_min"] = 60 / resume.temps_moy
    if a.reelles:
        for m in resume.index:
            try:
                f, k = metrics.fid_kid(sortie / "images" / a.jeu / m, a.reelles)
                resume.loc[m, "fid"], resume.loc[m, "kid"] = f, k
            except Exception as erreur:
                print("FID/KID impossible pour", m, ":", erreur)
    brut = RACINE / "results" / "raw"
    brut.mkdir(parents=True, exist_ok=True)
    tout.to_csv(brut / f"eval_{a.jeu}.csv", index=False)
    resume.round(4).to_csv(brut / f"resume_{a.jeu}.csv")
    print(resume.round(3).to_string())


if __name__ == "__main__":
    main()
