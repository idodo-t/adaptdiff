"""Démonstrateur AdaptDiff : deux méthodes, même prompt, même graine."""
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gradio as gr
from adaptdiff import accel, pipeline
from adaptdiff.adaptatif import variantes

cfg = pipeline.lire_config(RACINE / "configs" / "base.yaml")
pipe = pipeline.charger(cfg)
pipeline.choisir_solveur(pipe, "dpm")
pipeline.generer(pipe, "warm up", 0, 5)
METHODES = [m for m in cfg["methodes"] if m not in ("compile", "sans_sdpa")]


def lancer(prompt, graine, nom):
    m = cfg["methodes"][nom]
    with accel.methode(pipe, m):
        pipeline.choisir_solveur(pipe, m["solveur"])
        arret = (variantes.politique(m["adaptatif"], cfg["adaptatif"], prompt)
                 if "adaptatif" in m else None)
        with accel.par_image(pipe, m):
            return pipeline.generer(pipe, prompt, graine, m["pas"],
                                    m.get("guidance", cfg["guidance"]),
                                    cfg["resolution"], arret=arret)


def comparer(prompt, graine, gauche, droite):
    if not prompt.strip():
        raise gr.Error("Saisissez un prompt.")
    figure, axe = plt.subplots(figsize=(8, 3.5))
    sorties = []
    for nom in (gauche, droite):
        r = lancer(prompt, int(graine or 0), nom)
        sorties += [r["image"], f"**{nom}** : {r['temps_s']} s, "
                    f"{r['pas_effectifs']} pas calculés, {r['memoire_go']} Go"]
        axe.plot(range(2, len(r["deltas"]) + 2), r["deltas"], marker=".", label=nom)
    axe.set_yscale("log")
    axe.set_xlabel("pas calculé")
    axe.set_ylabel("delta_t")
    axe.legend()
    axe.grid(alpha=.3)
    plt.close(figure)
    return (*sorties, figure)


with gr.Blocks(title="AdaptDiff") as demo:
    gr.Markdown("# AdaptDiff\nAccélérer la diffusion latente : comparez deux méthodes.")
    prompt = gr.Textbox(label="Prompt (en anglais)", value="a red bicycle against a wall")
    graine = gr.Number(label="Graine", value=0, precision=0)
    with gr.Row():
        gauche = gr.Dropdown(METHODES, value="ref50", label="Méthode A")
        droite = gr.Dropdown(METHODES, value="adapt_a", label="Méthode B")
    bouton = gr.Button("Générer", variant="primary")
    with gr.Row():
        with gr.Column():
            image_a, infos_a = gr.Image(label="A", type="pil"), gr.Markdown()
        with gr.Column():
            image_b, infos_b = gr.Image(label="B", type="pil"), gr.Markdown()
    courbe = gr.Plot(label="Stabilisation de la prédiction (delta_t)")
    bouton.click(comparer, [prompt, graine, gauche, droite],
                 [image_a, infos_a, image_b, infos_b, courbe])

demo.launch(share=True)
