"""Sépare 1000 légendes MS-COCO (val2017) en 300 calibration + 700 test, sans recouvrement.
Pré-requis : télécharger annotations_trainval2017.zip (cocodataset.org) et extraire
annotations/captions_val2017.json. Lancer :
    python scripts/preparer_prompts.py chemin/vers/captions_val2017.json
"""
import json, random, sys

src = sys.argv[1]
with open(src, encoding="utf-8") as f:
    anns = json.load(f)["annotations"]

# une légende par image, pour éviter les doublons d'images
par_image = {}
for a in anns:
    par_image.setdefault(a["image_id"], a["caption"].strip().replace("\n", " "))

rng = random.Random(42)
ids = sorted(par_image)
rng.shuffle(ids)
legendes = [par_image[i] for i in ids[:1000]]

with open("prompts/calibration_300.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(legendes[:300]) + "\n")
with open("prompts/test_700.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(legendes[300:]) + "\n")
print("OK : 300 calibration, 700 test")
