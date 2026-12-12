"""
noisy | Noise2VST | ground truth for one FMD image.
Writes figures/teaser.png 
"""
import os
import random

import matplotlib.pyplot as plt
import torch

from run_eval import SEED, denoise, image_ids, load_denoisers, load_pair, score

SUBSET = "Confocal_FISH"
TOP, LEFT, SIZE = 128, 128, 256      # part of the image to show

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
drunet, ffdnet = load_denoisers(False, device)

# first noisy shot of the subset, and its position in run_eval's list (which sets the seed)
index, image_id = next((i, id_) for i, id_ in enumerate(image_ids("fmd")) if id_.startswith(SUBSET + "/"))
noisy, clean, _ = load_pair("fmd", image_id, index)
noisy, clean = noisy.to(device), clean.to(device)

random.seed(SEED + index)
torch.manual_seed(SEED + index)
out = denoise("Noise2VST", noisy, None, drunet, ffdnet)

fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))
for ax, title, img in zip(axes, ["Noisy", "Noise2VST", "Ground truth"], [noisy, out, clean]):
    if img is not clean:
        title += f" ({score(img, clean)[0]:.2f} dB)"
    ax.imshow(img[0, 0, TOP:TOP + SIZE, LEFT:LEFT + SIZE].clamp(0, 1).cpu().numpy(), cmap="gray", vmin=0, vmax=1)
    ax.set_title(title, fontsize=11)
    ax.axis("off")

plt.tight_layout()
os.makedirs("figures", exist_ok=True)
plt.savefig("figures/teaser.png", dpi=300, bbox_inches="tight")
print(f"saved figures/teaser.png ({image_id})")