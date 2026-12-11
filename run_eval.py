"""
Reproduce the Noise2VST results on Kodak (synthetic Poisson noise, Table 1) and FMD
(real microscopy noise, Table 2) with the code in the Noise2VST repository.

Each result is appended to results.csv as soon as it is computed, and anything already in
results.csv is skipped, so after a crash just run the same command again.
"""
import argparse
import csv
import os
import random
import sys
import time
import warnings
from collections import defaultdict
from glob import glob

import numpy as np
import torch
from skimage.metrics import structural_similarity
from torchvision.io import ImageReadMode, read_image

warnings.filterwarnings("ignore", message="Converting a tensor")
sys.path.insert(0, "src")
from noise2vst.models.drunet import DRUNet
from noise2vst.models.ffdnet import FFDNet
from noise2vst.models.noise2vst import Noise2VST
from noise2vst.utilities.utilities import f_GAT, f_GAT_inv

# ---------------------------------------------------------------- settings
DATA = {
    "kodak": "data/kodak",
    "fmd": "data/fmd",      # <subset>/raw/19/*.png (noisy shots), <subset>/gt/19/avg50.png (clean shots)
}
WEIGHTS = "src/noise2vst/pretrained_weights"
KODAK_REPEATS = 10 
FMD_SUBSETS = ["Confocal_FISH", "Confocal_MICE", "TwoPhoton_MICE"]
FMD_SHOTS = 50              # view 19
SEED = 0
NOISE_DIR = "noisy_cache"
OUT_DIR = "outputs"
METHODS = ["Noisy", "Noise2VST", "Noise2VST_dagger", "GAT_oracle"]  # GAT_oracle is Kodak only
FIELDS = ["dataset", "image", "method", "psnr", "ssim", "seconds", "lam"]


# ---------------------------------------------------------------- data
def image_ids(dataset):
    """ Get ids for images in a fixed order."""
    # Kodak
    if dataset == "kodak":
        names = sorted(os.path.splitext(f)[0] for f in os.listdir(DATA["kodak"]))
        return [f"{name}/r{r}" for r in range(KODAK_REPEATS) for name in names]
    
    # FMD
    ids = []                # Confocal_FISH/<shot>.png ...
    for subset in FMD_SUBSETS:
        shots = sorted(glob(os.path.join(DATA["fmd"], subset, "raw", "19", "*.png")))[:FMD_SHOTS]
        ids += [f"{subset}/{os.path.basename(p)}" for p in shots]
    return ids


def read(path, mode): # mode is RGB or GRAY
    """Read an image file and output as 1 x C x H x W float tensor in [0, 1] range."""
    return read_image(path, mode).float()[None] / 255


def load_pair(dataset, image_id, index):
    """Return (noisy, clean, lam). lam is the Poisson level for Kodak and is None for FMD."""
    # FMD
    if dataset == "fmd":
        subset, shot = image_id.split("/")
        folder = os.path.join(DATA["fmd"], subset)
        noisy = read(os.path.join(folder, "raw", "19", shot), ImageReadMode.GRAY)
        clean = read(os.path.join(folder, "gt", "19", "avg50.png"), ImageReadMode.GRAY)
        return noisy, clean, None

    # Kodak
    name = image_id.split("/")[0]
    clean = read(glob(os.path.join(DATA["kodak"], name + ".*"))[0], ImageReadMode.RGB)
    cache = os.path.join(NOISE_DIR, "kodak", image_id + ".npz") # spot for noisy image

    if not os.path.exists(cache):
        g = torch.Generator().manual_seed(SEED + index)
        lam = float(5 + 45 * torch.rand(1, generator=g)) # Poisson level, uniform in [5, 50]
        noisy = torch.poisson(clean * lam, generator=g) / lam
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez(cache, noisy=noisy.numpy(), lam=lam)
    saved = np.load(cache)
    return torch.from_numpy(saved["noisy"]), clean, float(saved["lam"])


def load_denoisers(color, device):
    """Pretrained DRUNet and FFDNet denoisers (colour for Kodak, greyscale for FMD)."""
    kind = "color" if color else "gray"
    models = []
    for name, cls in (("drunet", DRUNet), ("ffdnet", FFDNet)):
        m = cls(color=color).to(device).requires_grad_(False)
        m.load_state_dict(torch.load(f"{WEIGHTS}/{name}_{kind}.pth", map_location=device, weights_only=True))
        models.append(m)
    return models


# ---------------------------------------------------------------- methods and scoring
def denoise(method, noisy, lam, drunet, ffdnet, iters):
    if method == "Noisy": # no denoising: the baseline
        return noisy
    if method == "GAT_oracle": # classic VST using the true noise level, then DRUNet
        a, b, sigma = 1 / lam, 0.0, 25 / 255
        with torch.no_grad():
            return f_GAT_inv(drunet(f_GAT(noisy, a, b, sigma)), a, b, sigma)
    
    # Noise2VST: learn a VST on this one image through a frozen denoiser
    # (DRUNet, or FFDNet for the dagger variant), then denoise with DRUNet.
    model = Noise2VST().to(noisy.device)
    model.fit(noisy, drunet if method == "Noise2VST" else ffdnet, nb_iterations=iters)
    with torch.no_grad():
        return model(noisy, drunet)


def score(out, clean):
    """PSNR and SSIM, with both images clipped to [0, 1]."""
    out = out.cpu().double()[0].numpy().clip(0, 1) # C x H x W
    clean = clean.cpu().double()[0].numpy().clip(0, 1)
    psnr = 10 * np.log10(1.0 / np.mean((out - clean) ** 2))
    ssim = structural_similarity(clean, out, data_range=1.0, channel_axis=0)
    return psnr, ssim


def sync(device):
    """Wait for the GPU to finish, so that timings are real."""
    if device.type == "cuda":
        torch.cuda.synchronize()


# ---------------------------------------------------------------- main loop
def run(dataset, device, done, args):
    drunet, ffdnet = load_denoisers(dataset == "kodak", device)
    methods = METHODS if dataset == "kodak" else METHODS[:-1]
    ids = image_ids(dataset)[: args.limit]

    for index, image_id in enumerate(ids):
        todo = [m for m in methods if (dataset, image_id, m) not in done]
        if not todo:
            continue
        noisy, clean, lam = load_pair(dataset, image_id, index)
        noisy, clean = noisy.to(device), clean.to(device)

        for method in todo:
            random.seed(SEED + index)       # Noise2VST trains on random crops
            torch.manual_seed(SEED + index)
            sync(device)
            t0 = time.perf_counter()
            out = denoise(method, noisy, lam, drunet, ffdnet, args.iters)
            sync(device)
            seconds = time.perf_counter() - t0

            psnr, ssim = score(out, clean)
            append_row(args.results, dict(
                dataset=dataset, image=image_id, method=method, psnr=f"{psnr:.3f}", ssim=f"{ssim:.4f}",
                seconds=f"{seconds:.1f}", lam="" if lam is None else f"{lam:.2f}"))
            done.add((dataset, image_id, method))
            print(f"[{dataset} {index + 1}/{len(ids)}] {image_id:28s} {method:17s} "
                  f"PSNR {psnr:6.2f}  SSIM {ssim:.4f}  {seconds:6.1f} s", flush=True)

            if args.save and method != "Noisy":
                path = os.path.join(OUT_DIR, dataset, f"{image_id}_{method}.npy")
                os.makedirs(os.path.dirname(path), exist_ok=True)
                np.save(path, out.cpu().numpy()[0])


# ---------------------------------------------------------------- results
def append_row(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def summary(path):
    """Average PSNR, SSIM and seconds per dataset (and per FMD subset) and method."""
    groups = defaultdict(list)
    for r in read_rows(path):
        if r["dataset"] in DATA:
            subset = r["image"].split("/")[0] if r["dataset"] == "fmd" else ""
            groups[r["dataset"], subset, r["method"]].append(
                [float(r["psnr"]), float(r["ssim"]), float(r["seconds"])])

    print(f"{'dataset':8s} {'subset':16s} {'method':17s} {'n':>4s} {'PSNR':>7s} {'SSIM':>7s} {'sec/img':>8s}")
    for (dataset, subset, method), values in sorted(groups.items()):
        psnr, ssim, seconds = np.mean(values, axis=0)
        print(f"{dataset:8s} {subset:16s} {method:17s} {len(values):4d} {psnr:7.2f} {ssim:7.4f} {seconds:8.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(DATA), help="run one dataset (default: all, in order)")
    ap.add_argument("--limit", type=int, help="only the first N images of each dataset (for timing trials)")
    ap.add_argument("--summary", action="store_true", help="print averages from the results file and exit")
    ap.add_argument("--save", action="store_true", help="also save denoised images as .npy in outputs/")
    ap.add_argument("--results", default="results.csv")
    ap.add_argument("--iters", type=int, default=2000, help="training iterations (paper: 2000)")
    args = ap.parse_args()

    if args.summary:
        summary(args.results)
        return

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    done = {(r["dataset"], r["image"], r["method"]) for r in read_rows(args.results)} 
    for dataset in [args.dataset] if args.dataset else DATA:
        if not os.path.isdir(DATA[dataset]):
            print(f"skipping {dataset}: folder {DATA[dataset]} not found")
            continue
        run(dataset, device, done, args)


if __name__ == "__main__":
    main()