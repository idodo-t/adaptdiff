"""Pipeline de référence : boucle de débruitage explicite, commune à toutes les méthodes."""
import inspect
import time
from pathlib import Path

import torch
import yaml
from diffusers import (DDIMScheduler, DPMSolverMultistepScheduler, EulerDiscreteScheduler,
                       LCMScheduler,
                       StableDiffusionPipeline, UniPCMultistepScheduler)

SOLVEURS = {"ddim": DDIMScheduler, "euler": EulerDiscreteScheduler,
            "dpm": DPMSolverMultistepScheduler, "unipc": UniPCMultistepScheduler,
            "lcm": LCMScheduler}


def lire_config(chemin="configs/base.yaml"):
    with open(chemin, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    calibre = Path(chemin).with_name("calibration.yaml")
    if calibre.exists():
        cfg["adaptatif"].update(yaml.safe_load(calibre.read_text(encoding="utf-8")))
    return cfg


def charger(cfg):
    type_ = torch.float16 if cfg["precision"] == "fp16" else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(cfg["modele"], torch_dtype=type_).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    pipe.config_solveurs = dict(pipe.scheduler.config)
    return pipe


def choisir_solveur(pipe, nom):
    pipe.scheduler = SOLVEURS[nom].from_config(pipe.config_solveurs)


@torch.no_grad()
def decoder(pipe, latents):
    """Décode des latents en image PIL, filtre de sécurité conservé (ENF7)."""
    image = pipe.vae.decode(latents.to(pipe.vae.dtype) / pipe.vae.config.scaling_factor).sample
    image, nsfw = pipe.run_safety_checker(image, "cuda", pipe.unet.dtype)
    denorm = [True] * len(image) if nsfw is None else [not x for x in nsfw]
    return pipe.image_processor.postprocess(image.float(), output_type="pil",
                                            do_denormalize=denorm)[0]


@torch.no_grad()
def generer(pipe, prompt, graine, pas, guidance=7.5, resolution=512,
            arret=None, garder_x0=False):
    """Génère une image. `arret(delta, i)` renvoie "stop", "saut" ou None (ordonnanceur adaptatif)."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    debut = time.perf_counter()

    cfg_active = guidance > 1
    positif, negatif = pipe.encode_prompt(prompt, "cuda", 1, cfg_active)
    contexte = torch.cat([negatif, positif]) if cfg_active else positif

    sched = pipe.scheduler
    sched.set_timesteps(pas, device="cuda")
    # Bruit tiré sur CPU : identique pour toutes les méthodes avec la même graine.
    gen = torch.Generator("cpu").manual_seed(int(graine))
    cote = resolution // 8
    latents = torch.randn((1, 4, cote, cote), generator=gen)
    latents = latents.to("cuda", positif.dtype) * sched.init_noise_sigma
    options = ({"generator": gen}
               if "generator" in inspect.signature(sched.step).parameters else {})

    precedent, x0, eps, deltas, trajectoire = None, None, None, [], []
    action, appels, n = None, 0, len(sched.timesteps)
    for i, t in enumerate(sched.timesteps):
        # Saut : on réutilise le bruit précédent (jamais deux fois de suite ni au dernier pas).
        saut = action == "saut" and i < n - 1
        action = None
        entree = torch.cat([latents] * 2) if cfg_active else latents
        entree = sched.scale_model_input(entree, t)
        if not saut:
            eps = pipe.unet(entree, t, encoder_hidden_states=contexte).sample
            appels += 1
            if cfg_active:
                sans, avec = eps.chunk(2)
                eps = sans + guidance * (avec - sans)

        # Prédiction de l'image finale x0 à partir du bruit prédit.
        if isinstance(sched, EulerDiscreteScheduler):
            x0 = latents - sched.sigmas[i].to(latents.device) * eps
        else:
            ab = sched.alphas_cumprod[int(t)].to(latents.device)
            x0 = (latents - (1 - ab).sqrt() * eps) / ab.sqrt()
        x0 = x0.float()

        if not saut:
            if precedent is not None:
                delta = ((x0 - precedent).norm() / precedent.norm()).item()
                deltas.append(delta)
                if arret is not None and i < n - 1:
                    action = arret(delta, i)
            precedent = x0
        if garder_x0:
            trajectoire.append(x0.cpu())
        if action == "stop":
            break
        latents = sched.step(eps, t, latents, **options).prev_sample

    image = decoder(pipe, x0 if action == "stop" else latents)
    torch.cuda.synchronize()
    return {"image": image,
            "temps_s": round(time.perf_counter() - debut, 3),
            "memoire_go": round(torch.cuda.max_memory_allocated() / 1e9, 3),
            "pas_effectifs": appels,
            "deltas": deltas,
            "trajectoire": trajectoire}
