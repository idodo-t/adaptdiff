"""LPIPS, CLIP Score, FID et KID."""
import numpy as np
import torch


class Mesures:
    def __init__(self):
        import lpips
        import open_clip
        self.reseau = lpips.LPIPS(net="alex", verbose=False).cuda().eval()
        self.clip, _, self.preparer = open_clip.create_model_and_transforms(
            "ViT-B-32-quickgelu", pretrained="openai")
        self.clip = self.clip.cuda().eval()
        self.decouper = open_clip.get_tokenizer("ViT-B-32-quickgelu")

    @torch.no_grad()
    def lpips(self, a, b):
        def tenseur(img):
            t = torch.from_numpy(np.array(img.convert("RGB"))).permute(2, 0, 1)[None]
            return t.float().cuda() / 127.5 - 1
        return self.reseau(tenseur(a), tenseur(b)).item()

    @torch.no_grad()
    def clip_score(self, image, texte):
        i = self.clip.encode_image(self.preparer(image)[None].cuda())
        t = self.clip.encode_text(self.decouper([texte]).cuda())
        return max(100 * torch.cosine_similarity(i, t).item(), 0.0)


def fid_kid(dossier_genere, dossier_reel):
    from cleanfid import fid
    return (fid.compute_fid(str(dossier_genere), str(dossier_reel)),
            fid.compute_kid(str(dossier_genere), str(dossier_reel)))
