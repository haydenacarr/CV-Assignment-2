"""
Transform reuse experiments (Gap 2) for Noise2VST, on FMD (real noise) and Kodak (synthetic
Poisson noise at two fixed levels, lambda = 10 and 40).

Put this file next to run_eval.py (repo root); it uses the same dataset folders.

    python reuse_eval.py             # run all experiments in order (resumes where it left off)
    python reuse_eval.py --summary   # print averages, with the PSNR change vs per-image training

Experiments (each test image is scored against its ground truth):
  0  per-image training, original vs fixed knot range (the baseline for everything else)
  1  single-image transfer: learn on one image, apply unchanged to all test images
  2  shared transform: learn once on K = 1, 2, 5, 10 images (3 random selections each)
  3  warm start: start from the K = 10 shared transform, fine-tune T iterations per test image
  4  cross-setting: apply a source's shared transform to the other sources

Test and training images never overlap:
  FMD:   test = first 10 noisy shots of view 19 per set; training pool = first shot of views 1-18, 20
  Kodak: test = kodim01, 03, ..., 23;                    training pool = kodim02, 04, ..., 24
Results go to reuse_results.csv, learned transforms to transforms/ (reused, never retrained).
"""
import argparse
import copy
import csv
import functools
import os
import random
import time
import zlib
from collections import defaultdict
from glob import glob
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from torchvision.io import ImageReadMode

from run_eval import DATA, FMD_SUBSETS, SEED, Noise2VST, load_denoisers, read, score
from noise2vst.models.noise2vst import Donut3x3, augmentation

# ---------------------------------------------------------------- settings
KODAK_LAMS = [10, 40]
FMD_TEST_SHOTS = 10
K_VALUES = [1, 2, 5, 10]
DRAWS = 3
N_TRANSFER_SOURCES = 5
WARM_T = [0, 25, 50, 100, 200, 500]
WARM_LR = 1e-3              # lower than 1e-2: we start from an already good transform
TRANSFORM_DIR = "transforms"
FIELDS = ["experiment", "dataset", "source", "image", "method", "setting", "draw",
          "psnr", "ssim", "seconds", "train_seconds", "src_p1", "src_p99"]
KEY_FIELDS = FIELDS[:7]     # the columns that identify a result
DECIMALS = {"psnr": 3, "seconds": 3, "train_seconds": 3, "ssim": 4, "src_p1": 4, "src_p99": 4}

SOURCES = [("fmd", s) for s in FMD_SUBSETS] + [("kodak", f"lam{l}") for l in KODAK_LAMS]


# ---------------------------------------------------------------- model with a fixed knot range
class FixedRangeVST(Noise2VST):
    """Noise2VST whose knots cover a fixed intensity range [lo, hi] instead of each image's own
    min/max, so the same transform means the same curve on every image. Outside [lo, hi] the end
    segments are extended linearly (the Spline class already does this)."""

    def __init__(self, lo, hi):
        super().__init__()
        self.register_buffer("lo", torch.tensor(float(lo)))
        self.register_buffer("hi", torch.tensor(float(hi)))

    def norm(self, z):
        return (z - self.lo) / (self.hi - self.lo)

    def fit_many(self, zs, denoiser, iters=2000, lr=1e-2, patch=64, batch=4, stride=4):
        """Same training loop as Noise2VST.fit, except: fixed normalization, and patches are drawn
        from a list of images that may have different sizes."""
        zs = [self.norm(z) for z in zs]
        C = zs[0].shape[1]
        opt = optim.Adam(self.parameters(), lr=lr)
        sched = StepLR(opt, max(iters // 3, 1), gamma=0.1)
        conv = Donut3x3(C).to(zs[0].device)
        for _ in range(iters):
            opt.zero_grad()
            crops = []
            for _ in range(batch):
                z = zs[random.randint(0, len(zs) - 1)]
                H, W = z.shape[-2:]
                i, j = random.randint(0, H - patch), random.randint(0, W - patch)
                crops.append(augmentation(z[:, :, i:i + patch, j:j + patch], random.randint(0, 7)))
            x = torch.cat(crops)
            mask = torch.zeros_like(x)
            i, j, c = random.randint(0, stride - 1), random.randint(0, stride - 1), random.randint(0, C - 1)
            mask[:, c:c + 1, i::stride, j::stride] = 1.0
            v = self.spline1(x)
            den = self.spline1(denoiser(conv(v) * mask + v * (1 - mask)), inverse=True)
            loss = F.mse_loss(den[:, c:c + 1, i::stride, j::stride], x[:, c:c + 1, i::stride, j::stride])
            loss.backward()
            opt.step()
            sched.step()

    def forward(self, z, denoiser):
        out = self.spline1(denoiser(self.spline1(self.norm(z))), inverse=True)
        return out * (self.hi - self.lo) + self.lo


# ---------------------------------------------------------------- images
def kodak_names():
    return sorted(os.path.splitext(f)[0] for f in os.listdir(DATA["kodak"])
                  if f.lower().endswith((".png", ".jpg", ".jpeg")))


def test_images(dataset, source):
    if dataset == "fmd":
        shots = sorted(glob(os.path.join(DATA["fmd"], source, "raw", "19", "*.png")))[:FMD_TEST_SHOTS]
        return [f"19/{os.path.basename(p)}" for p in shots]
    return kodak_names()[0::2]


def pool_images(dataset, source):
    if dataset == "fmd":                # first shot of every view except 19
        items = []
        for v in [v for v in range(1, 21) if v != 19]:
            first = sorted(glob(os.path.join(DATA["fmd"], source, "raw", str(v), "*.png")))[0]
            items.append(f"{v}/{os.path.basename(first)}")
        return items
    return kodak_names()[1::2]


def load_clean(dataset, source, item):
    if dataset == "fmd":
        view = item.split("/")[0]
        return read(os.path.join(DATA["fmd"], source, "gt", view, "avg50.png"), ImageReadMode.GRAY)
    path = [p for p in glob(os.path.join(DATA["kodak"], item + ".*"))
            if p.lower().endswith((".png", ".jpg", ".jpeg"))][0]
    return read(path, ImageReadMode.RGB)


def load_noisy(dataset, source, item):
    if dataset == "fmd":
        view, name = item.split("/")
        return read(os.path.join(DATA["fmd"], source, "raw", view, name), ImageReadMode.GRAY)
    lam = int(source[3:])               # "lam10" -> 10
    cache = os.path.join("noisy_cache", "kodak_fixed", source, item + ".npz")
    if not os.path.exists(cache):       # created once with a fixed seed, then always reused
        g = torch.Generator().manual_seed(SEED + 100 * lam + kodak_names().index(item))
        noisy = torch.poisson(load_clean(dataset, source, item) * lam, generator=g) / lam
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez(cache, noisy=noisy.numpy())
    return torch.from_numpy(np.load(cache)["noisy"])


@functools.cache                        # computed once per source
def source_range(dataset, source):
    """Fixed knot range of a source: the 8-bit range [0, 1] for FMD, and [0, max of all noisy
    images at that noise level] for Kodak (Poisson noise pushes values above 1)."""
    if dataset == "fmd":
        return 0.0, 1.0
    return 0.0, max(float(load_noisy(dataset, source, n).max()) for n in kodak_names())


# ---------------------------------------------------------------- helpers
def seed_all(name):
    s = zlib.crc32(name.encode()) + SEED
    random.seed(s)
    torch.manual_seed(s)


def now(device):
    """Current time, after waiting for the GPU to finish (so that timings are real)."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def get_transform(name, dataset, source, items, ctx):
    """Train a FixedRangeVST on the listed pool images, or load it if it was trained before."""
    path = os.path.join(TRANSFORM_DIR, dataset, source, name + ".pt")
    model = FixedRangeVST(*source_range(dataset, source)).to(ctx.device)
    if os.path.exists(path):
        saved = torch.load(path, map_location=ctx.device)
        model.load_state_dict(saved["state"])
        return model, saved["train_seconds"]

    zs = [load_noisy(dataset, source, it).to(ctx.device) for it in items]
    seed_all(f"{dataset}/{source}/{name}")
    t0 = now(ctx.device)
    model.fit_many(zs, ctx.drunet[dataset], iters=ctx.iters)
    train_seconds = now(ctx.device) - t0
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"state": model.state_dict(), "train_seconds": train_seconds, "items": items}, path)
    return model, train_seconds


def evaluate(model, dataset, source, item, ctx, finetune=0):
    """Apply a transform to one test image (after fine-tuning a copy for `finetune` iterations)."""
    noisy = load_noisy(dataset, source, item).to(ctx.device)
    clean = load_clean(dataset, source, item).to(ctx.device)
    denoiser = ctx.drunet[dataset]
    t0 = now(ctx.device)
    if finetune:
        model = copy.deepcopy(model)
        seed_all(f"warm/{dataset}/{source}/{item}/{finetune}")
        model.fit_many([noisy], denoiser, iters=finetune, lr=WARM_LR)
    with torch.no_grad():
        out = model(noisy, denoiser)
    seconds = now(ctx.device) - t0
    return (*score(out, clean), seconds)


# ---------------------------------------------------------------- results file
def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def key(row):
    return tuple(str(row.get(k, "")) for k in KEY_FIELDS)


def is_done(ctx, **row):
    return key(row) in ctx.done


def record(ctx, **row):
    row = {k: row.get(k, "") for k in FIELDS}
    for k, n in DECIMALS.items():
        if row[k] != "":
            row[k] = f"{row[k]:.{n}f}"
    new = not os.path.exists(ctx.results)
    with open(ctx.results, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)
    ctx.done.add(key(row))
    print(f"[exp {row['experiment']}] {row['dataset']:5s} {row['source']:15s} {row['image']:24s} "
          f"{row['method']:15s} {row['setting']:18s} PSNR {float(row['psnr']):6.2f}  "
          f"{float(row['seconds']):6.2f} s", flush=True)


# ---------------------------------------------------------------- experiments
def exp0(ctx):
    """Per-image training on every test image: original Noise2VST vs fixed knot range."""
    for dataset, source in SOURCES:
        denoiser = ctx.drunet[dataset]
        for item in test_images(dataset, source):
            for method in ("perimage_orig", "perimage_fixed"):
                if is_done(ctx, experiment=0, dataset=dataset, source=source, image=item, method=method):
                    continue
                noisy = load_noisy(dataset, source, item).to(ctx.device)
                clean = load_clean(dataset, source, item).to(ctx.device)
                seed_all(f"perimage/{dataset}/{source}/{item}")
                t0 = now(ctx.device)
                if method == "perimage_orig":
                    model = Noise2VST().to(ctx.device)
                    model.fit(noisy, denoiser, nb_iterations=ctx.iters)
                else:
                    model = FixedRangeVST(*source_range(dataset, source)).to(ctx.device)
                    model.fit_many([noisy], denoiser, iters=ctx.iters)
                with torch.no_grad():
                    out = model(noisy, denoiser)
                seconds = now(ctx.device) - t0
                psnr, ssim = score(out, clean)
                record(ctx, experiment=0, dataset=dataset, source=source, image=item, method=method,
                       psnr=psnr, ssim=ssim, seconds=seconds, train_seconds=seconds)


def exp1(ctx):
    """Single-image transfer from N_TRANSFER_SOURCES pool images, spread evenly over the pool."""
    for dataset, source in SOURCES:
        pool = pool_images(dataset, source)
        tests = test_images(dataset, source)
        picks = np.linspace(0, len(pool) - 1, N_TRANSFER_SOURCES).round().astype(int)   # evenly spaced
        for src in [pool[i] for i in picks]:
            setting = f"from={src}"
            todo = [t for t in tests if not is_done(ctx, experiment=1, dataset=dataset, source=source,
                                                    image=t, method="transfer", setting=setting)]
            if not todo:
                continue
            model, train_s = get_transform(f"single_{src.replace('/', '_')}", dataset, source, [src], ctx)
            p1, p99 = (float(v) for v in np.percentile(load_noisy(dataset, source, src).numpy(), [1, 99]))
            for t in todo:
                psnr, ssim, sec = evaluate(model, dataset, source, t, ctx)
                record(ctx, experiment=1, dataset=dataset, source=source, image=t, method="transfer",
                       setting=setting, psnr=psnr, ssim=ssim, seconds=sec, train_seconds=train_s,
                       src_p1=p1, src_p99=p99)


def shared_items(dataset, source, K, draw):
    """The K pool images of one random draw (always the same for the same K and draw)."""
    rng = random.Random(zlib.crc32(f"{dataset}/{source}/K{K}/d{draw}".encode()) + SEED)
    return rng.sample(pool_images(dataset, source), K)


def shared_transform(dataset, source, K, draw, ctx):
    return get_transform(f"shared_K{K}_d{draw}", dataset, source, shared_items(dataset, source, K, draw), ctx)


def exp2(ctx):
    """Shared transform learned on K pool images, DRAWS random selections per K."""
    for dataset, source in SOURCES:
        tests = test_images(dataset, source)
        for K in K_VALUES:
            for d in range(DRAWS):
                todo = [t for t in tests if not is_done(ctx, experiment=2, dataset=dataset, source=source,
                                                        image=t, method="shared", setting=f"K={K}", draw=d)]
                if not todo:
                    continue
                model, train_s = shared_transform(dataset, source, K, d, ctx)
                for t in todo:
                    psnr, ssim, sec = evaluate(model, dataset, source, t, ctx)
                    record(ctx, experiment=2, dataset=dataset, source=source, image=t, method="shared",
                           setting=f"K={K}", draw=d, psnr=psnr, ssim=ssim, seconds=sec, train_seconds=train_s)


def exp3(ctx):
    """Warm start from the largest-K shared transform (draw 0), fine-tuned T iterations per test image."""
    for dataset, source in SOURCES:
        model, train_s = shared_transform(dataset, source, max(K_VALUES), 0, ctx)
        for t in test_images(dataset, source):
            for T in WARM_T:
                if is_done(ctx, experiment=3, dataset=dataset, source=source, image=t,
                           method="warmstart", setting=f"T={T}"):
                    continue
                psnr, ssim, sec = evaluate(model, dataset, source, t, ctx, finetune=T)
                record(ctx, experiment=3, dataset=dataset, source=source, image=t, method="warmstart",
                       setting=f"T={T}", psnr=psnr, ssim=ssim, seconds=sec, train_seconds=train_s)


def exp4(ctx):
    """Cross-setting: one source's largest-K shared transform (draw 0) applied to the other sources
    of the same dataset (FMD sets among themselves, Kodak lambda 10 <-> 40)."""
    for dataset, test_src in SOURCES:
        for train_src in [s for d, s in SOURCES if d == dataset and s != test_src]:
            model, train_s = shared_transform(dataset, train_src, max(K_VALUES), 0, ctx)
            for t in test_images(dataset, test_src):
                if is_done(ctx, experiment=4, dataset=dataset, source=test_src, image=t,
                           method="cross", setting=f"from={train_src}"):
                    continue
                psnr, ssim, sec = evaluate(model, dataset, test_src, t, ctx)
                record(ctx, experiment=4, dataset=dataset, source=test_src, image=t, method="cross",
                       setting=f"from={train_src}", psnr=psnr, ssim=ssim, seconds=sec, train_seconds=train_s)


EXPERIMENTS = [exp0, exp1, exp2, exp3, exp4]


# ---------------------------------------------------------------- summary
def summary(path):
    """Average per experiment / source / method / setting, with the mean PSNR change compared with
    per-image training with a fixed range (experiment 0) on the same test images."""
    rows = read_rows(path)
    base = {(r["dataset"], r["source"], r["image"]): float(r["psnr"])
            for r in rows if r["method"] == "perimage_fixed"}
    groups = defaultdict(list)
    for r in rows:
        groups[r["experiment"], r["dataset"], r["source"], r["method"], r["setting"]].append(r)

    def mean(rs, k):
        return np.mean([float(r[k]) for r in rs if r[k] != ""])

    print(f"{'exp':3s} {'dataset':7s} {'source':15s} {'method':15s} {'setting':28s} {'n':>4s} "
          f"{'PSNR':>7s} {'dPSNR':>7s} {'SSIM':>7s} {'sec/img':>8s} {'train s':>8s}")
    for (e, d, src, m, st), rs in sorted(groups.items()):
        deltas = [float(r["psnr"]) - base[d, src, r["image"]] for r in rs if (d, src, r["image"]) in base]
        dpsnr = f"{np.mean(deltas):+7.2f}" if deltas else " " * 7
        print(f"{e:3s} {d:7s} {src:15s} {m:15s} {st:28s} {len(rs):4d} {mean(rs, 'psnr'):7.2f} {dpsnr} "
              f"{mean(rs, 'ssim'):7.4f} {mean(rs, 'seconds'):8.2f} {mean(rs, 'train_seconds'):8.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true", help="print averages and exit")
    ap.add_argument("--results", default="reuse_results.csv")
    ap.add_argument("--iters", type=int, default=2000, help="training iterations (paper: 2000)")
    args = ap.parse_args()
    if args.summary:
        return summary(args.results)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    ctx = SimpleNamespace(
        device=device, iters=args.iters, results=args.results,
        done={key(r) for r in read_rows(args.results)},
        drunet={"fmd": load_denoisers(False, device)[0],      # greyscale DRUNet
                "kodak": load_denoisers(True, device)[0]})    # colour DRUNet

    for i, exp in enumerate(EXPERIMENTS):
        print(f"=== experiment {i}: {exp.__doc__.strip().splitlines()[0]}")
        exp(ctx)


if __name__ == "__main__":
    main()
