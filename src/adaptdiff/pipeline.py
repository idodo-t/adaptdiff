"""Pipeline de référence : Stable Diffusion 1.5, paramètres lus dans configs/base.yaml."""
import time
import torch
import yaml
from diffusers import (DDIMScheduler, EulerDiscreteScheduler,
                       DPMSolverMultistepScheduler, UniPCMultistepScheduler,
                       StableDiffusionPipeline)

SOLVEURS = {
    "ddim": DDIMScheduler,
    "euler": EulerDiscreteScheduler,
    "dpmpp": DPMSolverMultistepScheduler,
    "unipc": UniPCMultistepScheduler,
}


def charger_config(chemin="configs/base.yaml"):
    with open(chemin, encoding="utf-8") as f:
        return yaml.safe_load(f)


def creer_pipeline(cfg, solveur=None, device="cuda"):
    dtype = getattr(torch, cfg["modele"]["dtype"])
    pipe = StableDiffusionPipeline.from_pretrained(cfg["modele"]["id"], torch_dtype=dtype)
    nom = solveur or cfg["generation"]["solveur"]
    pipe.scheduler = SOLVEURS[nom].from_config(pipe.scheduler.config)
    return pipe.to(device)


def generer(pipe, prompt, graine, cfg, pas=None, guidance=None):
    """Génère une image ; renvoie (image, temps_s, memoire_go)."""
    g = cfg["generation"]
    gen = torch.Generator(device=pipe.device).manual_seed(int(graine))
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    image = pipe(prompt, num_inference_steps=pas or g["pas"],
                 guidance_scale=guidance or g["guidance"],
                 height=g["resolution"], width=g["resolution"], generator=gen).images[0]
    torch.cuda.synchronize()
    temps = time.perf_counter() - t0
    memoire = torch.cuda.max_memory_allocated() / 1e9
    return image, temps, memoire
