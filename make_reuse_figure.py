import os
from types import SimpleNamespace

import matplotlib.pyplot as plt
import torch

from run_eval import load_denoisers, score
from reuse_eval import (FixedRangeVST, load_clean, load_noisy, seed_all, shared_transform,
                        source_range, test_images)

TARGET = "Confocal_FISH"
OTHER = "Confocal_MICE"
TOP, LEFT, SIZE = 128, 128, 256      # part of the image to show

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
drunet = load_denoisers(False, device)[0]                  # greyscale DRUNet
ctx = SimpleNamespace(device=device, iters=2000, drunet={"fmd": drunet})

item = test_images("fmd", TARGET)[0]
noisy = load_noisy("fmd", TARGET, item).to(device)
clean = load_clean("fmd", TARGET, item).to(device)

# per-image training (fixed range, same seed as experiment 0 of reuse_eval.py)
seed_all(f"perimage/fmd/{TARGET}/{item}")
per_image = FixedRangeVST(*source_range("fmd", TARGET)).to(device)
per_image.fit_many([noisy], drunet)

# saved shared transforms (K=10, first selection): same subset and a different subset
shared, _ = shared_transform("fmd", TARGET, 10, 0, ctx)
other, _ = shared_transform("fmd", OTHER, 10, 0, ctx)

with torch.no_grad():
    titles = ["Noisy", "Per-image", "Shared (K=10)", "From Confocal Mice", "Ground truth"]
    images = [noisy, per_image(noisy, drunet), shared(noisy, drunet), other(noisy, drunet), clean]

fig, axes = plt.subplots(1, len(images), figsize=(15, 3.4))
for ax, title, img in zip(axes, titles, images):
    if img is not clean:
        title += f"\n{score(img, clean)[0]:.2f} dB"
    ax.imshow(img[0, 0, TOP:TOP + SIZE, LEFT:LEFT + SIZE].clamp(0, 1).cpu().numpy(),
              cmap="gray", vmin=0, vmax=1)
    ax.set_title(title, fontsize=11)
    ax.axis("off")

plt.tight_layout()
os.makedirs("figures", exist_ok=True)
plt.savefig("figures/reuse_qualitative.png", dpi=300, bbox_inches="tight")
print("saved figures/reuse_qualitative.png")