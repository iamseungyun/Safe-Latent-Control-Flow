"""LAION aesthetic predictor: a linear head on CLIP ViT-L/14 image embeddings, scoring 1-10.

Checkpoint `sac+logos+ava1-l14-linearMSE.pth`. The tower is the QuickGELU ViT-L/14 the head was
trained with, and embeddings are L2-normalised before the head.
"""

import torch
import torch.nn as nn


class Aesthetic:
    PATH = "tasks/memorization/pretrained/sac+logos+ava1-l14-linearMSE.pth"

    def __init__(self, path=None, device="cuda", tower="ViT-L-14-quickgelu"):
        self.dev = device
        sd = torch.load(path or self.PATH, map_location="cpu")
        w = sd["layers.0.weight"]
        assert w.shape[1] == 768, (
            f"the head expects a 768-d CLIP embedding (ViT-L/14); got {w.shape[1]}")
        self.head = nn.Sequential(
            nn.Linear(768, 1024), nn.Dropout(0.2),
            nn.Linear(1024, 128), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.Dropout(0.1),
            nn.Linear(64, 16), nn.Linear(16, 1))
        # the checkpoint's keys carry a "layers." prefix from the Module it was saved from
        self.head.load_state_dict({k.split("layers.", 1)[-1]: v for k, v in sd.items()})
        self.head.to(device).eval()

        import open_clip
        self.clip, _, self.pre = open_clip.create_model_and_transforms(
            tower, pretrained="openai", device=device)
        self.clip.eval()

    @torch.no_grad()
    def score(self, images, batch=32):
        """list[PIL] -> (N,) aesthetic scores."""
        out = []
        for s in range(0, len(images), batch):
            x = torch.stack([self.pre(im) for im in images[s:s + batch]]).to(self.dev)
            e = self.clip.encode_image(x).float()
            e = e / e.norm(dim=-1, keepdim=True)
            out.append(self.head(e).squeeze(-1).cpu())
        return torch.cat(out).numpy() if out else torch.empty(0).numpy()
