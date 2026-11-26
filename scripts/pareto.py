"""Frontière de Pareto et figures. python scripts/pareto.py --jeu test"""
import argparse, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]


def frontiere(table, colonne, plus_petit=True):
    """Méthodes non dominées : aucune autre n'est à la fois plus rapide et meilleure."""
    garde, meilleur = [], None
    for l in table.sort_values("temps_moy").itertuples():
        v = getattr(l, colonne) * (1 if plus_petit else -1)
        if meilleur is None or v < meilleur:
            garde.append(l.methode)
            meilleur = v
    return table[table.methode.isin(garde)].sort_values("temps_moy")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jeu", default="test")
    a = p.parse_args()
    brut, figures = RACINE / "results" / "raw", RACINE / "results" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    resume = pd.read_csv(brut / f"resume_{a.jeu}.csv")
    for colonne, petit, nom in [("lpips_moy", True, "LPIPS (plus bas = mieux)"),
                                ("clip_moy", False, "CLIP Score (plus haut = mieux)")]:
        # La référence a un LPIPS nul par définition : elle est exclue de ce graphique.
        t = resume[resume.methode != "ref50"] if petit else resume
        plt.figure(figsize=(9, 6))
        plt.scatter(t.temps_moy, t[colonne])
        for l in t.itertuples():
            plt.annotate(l.methode, (l.temps_moy, getattr(l, colonne)), fontsize=8)
        f = frontiere(t, colonne, petit)
        plt.plot(f.temps_moy, f[colonne], "--", label="frontière de Pareto")
        plt.xlabel("temps moyen par image (s)"); plt.ylabel(nom); plt.legend(); plt.grid(alpha=.3)
        plt.savefig(figures / f"pareto_{a.jeu}_{colonne}.png", dpi=150, bbox_inches="tight")
        plt.close()
    plt.figure(figsize=(9, 5))
    for fichier in sorted(brut.glob(f"{a.jeu}_*_deltas.jsonl")):
        nom = fichier.name[len(a.jeu) + 1:-len("_deltas.jsonl")]
        if nom in ("ref50", "dpm25"):
            courbes = [json.loads(l)["deltas"] for l in fichier.read_text().splitlines()]
            plt.plot(pd.DataFrame(courbes).mean(), label=nom)
    plt.yscale("log"); plt.xlabel("pas"); plt.ylabel("delta_t moyen"); plt.legend()
    plt.savefig(figures / f"delta_{a.jeu}.png", dpi=150, bbox_inches="tight"); plt.close()
    ev = pd.read_csv(brut / f"eval_{a.jeu}.csv")
    ad = ev[ev.methode.str.startswith(("adapt", "combo"))]
    if len(ad):
        ad.hist(column="pas_effectifs", by="methode", bins=range(0, 27), figsize=(10, 6))
        plt.savefig(figures / f"pas_effectifs_{a.jeu}.png", dpi=150, bbox_inches="tight")
    print("Figures enregistrées dans", figures)


if __name__ == "__main__":
    main()
