"""Image agreement of the rasteriser variants with the baseline renderer.

Compares the PNGs written by `forward_benchmark.py` for each optimised variant
against the baseline (R²-Gaussian) PNG of the same view, using PSNR, SSIM and
LPIPS (AlexNet), per view and averaged over the views. These measure agreement
with the baseline renderer, not quality against ground truth.

Example:
    uv run --group benchmark python scripts/benchmark/image_metrics.py results/forward
"""

import argparse
import json
from pathlib import Path

import numpy as np
from common import VARIANT_LABELS, VARIANTS
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

METRICS = ("PSNR", "SSIM", "LPIPS")


def load(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", help="output directory of forward_benchmark.py")
    parser.add_argument("--scenes", nargs="+", help="scenes to evaluate (default: all)")
    parser.add_argument("--per-view", action="store_true", help="also print the metrics of every view")
    args = parser.parse_args()

    import lpips
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    lpips_fn = lpips.LPIPS(net="alex", verbose=False).to(device)

    def lpips_distance(a: np.ndarray, b: np.ndarray) -> float:
        # Single-channel images in [-1, 1]; LPIPS broadcasts them to three channels.
        ta, tb = (torch.from_numpy(x)[None, None].to(device) * 2 - 1 for x in (a, b))
        with torch.no_grad():
            return lpips_fn(ta, tb).item()

    root = Path(args.results)
    scenes = args.scenes or sorted(p.name for p in root.iterdir() if (p / VARIANTS[0]).is_dir())
    results: dict[str, dict[str, dict[str, float]]] = {}
    for scene in scenes:
        baseline_dir = root / scene / VARIANTS[0]
        results[scene] = {}
        for v, name in VARIANTS.items():
            if v == 0 or not (root / scene / name).is_dir():
                continue
            per_view = []
            for ref_path in sorted(baseline_dir.glob("*.png"), key=lambda p: float(p.stem)):
                ref, img = load(ref_path), load(root / scene / name / ref_path.name)
                per_view.append(
                    {
                        "angle": float(ref_path.stem),
                        "PSNR": peak_signal_noise_ratio(ref, img, data_range=1.0),
                        "SSIM": structural_similarity(ref, img, data_range=1.0),
                        "LPIPS": lpips_distance(ref, img),
                    }
                )
            if args.per_view:
                print(f"\n{scene}, {name}")
                for m in per_view:
                    print(f"  {m['angle']:>5g}°  " + "  ".join(f"{k} {m[k]:.4f}" for k in METRICS))
            results[scene][name] = {k: float(np.mean([m[k] for m in per_view])) for k in METRICS}
            results[scene][name]["views"] = per_view

    with open(root / "image_metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    width = max(len(VARIANT_LABELS[v]) for v in VARIANTS)
    for metric, better in zip(METRICS, ("higher", "higher", "lower")):
        print(f"\n{metric} against the baseline renderer, mean over views ({better} is closer)")
        print(f"{'':{width}}  " + "".join(f"{s:>12}" for s in scenes))
        for v, name in VARIANTS.items():
            if v == 0 or not any(name in results[s] for s in scenes):
                continue
            cells = [f"{results[s][name][metric]:>12.4f}" if name in results[s] else f"{'-':>12}" for s in scenes]
            print(f"{VARIANT_LABELS[v]:{width}}  " + "".join(cells))
    print(f"\nResults saved to {root / 'image_metrics.json'}")


if __name__ == "__main__":
    main()
