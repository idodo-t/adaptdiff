"""Calibre epsilon et k. Une seule génération par prompt, puis simulation de tous les réglages.
python src/adaptdiff/adaptatif/calibration.py --n 30 --sortie <dossier>
"""
import argparse, sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[3]
sys.path[0:0] = [str(RACINE / "src"), str(RACINE / "scripts")]

import pandas as pd
import yaml
from adaptdiff import metrics, pipeline
from adaptdiff.adaptatif.arret import pas_d_arret
from adaptdiff.adaptatif.variantes import categorie
from generer import lire_prompts

EPSILONS = [0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.16]
PATIENCES = [1, 2, 3]


def choisir(table, cible):
    g = table.groupby(["epsilon", "k"])[["pas", "lpips"]].mean().reset_index()
    ok = g[g.lpips <= cible]
    if ok.empty:
        print("ATTENTION : aucun réglage n'atteint la cible LPIPS ; on prend le LPIPS minimal.")
        return g.sort_values(["lpips", "pas"]).iloc[0]
    return ok.sort_values(["pas", "lpips"]).iloc[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--sortie", default="outputs")
    a = p.parse_args()
    cfg = pipeline.lire_config(RACINE / "configs" / "base.yaml")
    ad, m = cfg["adaptatif"], cfg["methodes"]["adapt_a"]
    fichier = Path(a.sortie) / "csv" / "calibration_grille.csv"
    fichier.parent.mkdir(parents=True, exist_ok=True)
    faits = set(pd.read_csv(fichier).prompt_id) if fichier.exists() else set()

    pipe = pipeline.charger(cfg)
    pipeline.choisir_solveur(pipe, m["solveur"])
    mesures = metrics.Mesures()
    for pid, texte in lire_prompts("calibration")[: a.n]:
        if int(pid) in faits:
            continue
        r = pipeline.generer(pipe, texte, 0, m["pas"], cfg["guidance"],
                             cfg["resolution"], garder_x0=True)
        total, cache, lignes = r["pas_effectifs"], {}, []
        for e in EPSILONS:
            for k in PATIENCES:
                s = pas_d_arret(r["deltas"], e, k, ad["min_pas"], total)
                if s not in cache:
                    cache[s] = 0.0 if s == total else mesures.lpips(
                        pipeline.decoder(pipe, r["trajectoire"][s - 1].to("cuda")), r["image"])
                lignes.append({"prompt_id": int(pid), "type": categorie(texte, ad["seuil_mots"]),
                               "epsilon": e, "k": k, "pas": s, "lpips": cache[s]})
        pd.DataFrame(lignes).to_csv(fichier, mode="a", index=False, header=not fichier.exists())
        print("calibration", pid)

    table = pd.read_csv(fichier)
    meilleur = choisir(table, ad["cible_lpips"])
    k = int(meilleur.k)
    resultat = {"epsilon": float(meilleur.epsilon), "k": k,
                "epsilon_prompt": {t: float(choisir(g[g.k == k], ad["cible_lpips"]).epsilon)
                                   for t, g in table.groupby("type")}}
    (RACINE / "configs" / "calibration.yaml").write_text(yaml.safe_dump(resultat), encoding="utf-8")
    brut = RACINE / "results" / "raw"
    brut.mkdir(parents=True, exist_ok=True)
    table.to_csv(brut / "calibration_grille.csv", index=False)
    print(table.groupby(["epsilon", "k"])[["pas", "lpips"]].mean().round(3).to_string())
    print("Réglage retenu :", resultat, "| pas moyens :", round(float(meilleur.pas), 1))


if __name__ == "__main__":
    main()
