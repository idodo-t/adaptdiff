"""(a) arrêt anticipé, (b) saut de pas en zone stable, (c) seuil selon le type de prompt."""
from .arret import Detecteur


def categorie(prompt, seuil_mots):
    return "complexe" if len(prompt.split()) > seuil_mots else "simple"


def politique(nom, cfg, prompt):
    epsilon = cfg["epsilon"]
    if nom == "prompt":
        par_type = cfg.get("epsilon_prompt", {})
        epsilon = par_type.get(categorie(prompt, cfg["seuil_mots"]), epsilon)
    detecteur = Detecteur(epsilon, cfg["k"], cfg["min_pas"])
    action = "saut" if nom == "saut" else "stop"
    return lambda delta, i: action if detecteur(delta, i) else None
