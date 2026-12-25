# AdaptDiff

Mesurer, comprendre et accélérer les modèles de diffusion latente grâce à un ordonnanceur de pas adaptatif.

Projet 4 – IA générative visuelle. Référence : Stable Diffusion 1.5, 512 × 512, 50 pas, guidance 7,5, fp16.

## Installation et exécution (moins de 10 minutes)
```bash
git clone https://github.com/idodo-t/adaptdiff.git
cd adaptdiff
pip install -r requirements.txt
python scripts/premiere_generation.py     # nécessite un GPU (Colab / Kaggle)
```

## Préparer les prompts
```bash
python scripts/preparer_prompts.py chemin/vers/captions_val2017.json
```

## Structure
Voir `docs/` pour le cahier des charges, la théorie et le journal de bord.
`configs/base.yaml` contient tous les paramètres de référence ; `results/raw/` les CSV d'expériences.
Les images et les poids ne sont pas versionnés (Google Drive : `AdaptDiff/outputs`).

## Notebook reconstruit
Le notebook Colab complet est disponible dans `notebooks/AdaptDiff.ipynb`.
Il couvre le mini-DDPM MNIST, Stable Diffusion 1.5, les variantes adaptatives,
le benchmark, les résultats documentés et le lancement Gradio.
