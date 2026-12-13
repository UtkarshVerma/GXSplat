"""Training time with each rasteriser variant.

Trains each scene with each variant using `train.py`, and records the
wall-clock time of the whole run, including data loading and the evaluations
at the first and last iterations.

Example:
    uv run python scripts/benchmark/training_time.py \\
        chest=data/synthetic_dataset/cone_ntrain_25_angle_360/0_chest_cone -- --lambda_tv 0

Each SCENE is `[NAME=]PATH` of a dataset accepted by `train.py -s`. Arguments
after `--` are passed on to `train.py`. Runs that already have a time recorded
are skipped; pass `--force` to re-run them.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from common import REPO_ROOT, VARIANT_LABELS, VARIANTS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenes", nargs="+", metavar="SCENE", help="[NAME=]PATH of a dataset")
    parser.add_argument(
        "--variants", type=int, nargs="+", choices=list(VARIANTS), default=list(VARIANTS), help="raster variants"
    )
    parser.add_argument("--iterations", type=int, default=5000, help="training iterations (default: %(default)s)")
    parser.add_argument("--out", default="results/training", help="output directory (default: %(default)s)")
    parser.add_argument("--force", action="store_true", help="re-run scenes and variants that already have results")
    args, train_args = parser.parse_known_args()
    train_args = [a for a in train_args if a != "--"]
    out = Path(args.out).resolve()

    times_path = out / "training_time.json"
    times: dict[str, dict[str, float]] = json.loads(times_path.read_text()) if times_path.exists() else {}
    scenes = []
    for arg in args.scenes:
        name, sep, path = arg.partition("=")
        if not sep:
            name, path = Path(arg).name, arg
        scenes.append(name)
        for v in args.variants:
            if not args.force and VARIANTS[v] in times.get(name, {}):
                continue
            model_dir = out / name / VARIANTS[v]
            cmd = [
                sys.executable,
                "train.py",
                "-s",
                str(Path(path).expanduser().resolve()),
                "-m",
                str(model_dir),
                "--iterations",
                str(args.iterations),
                "--raster_variant",
                str(v),
                *train_args,
            ]
            print(f"Training {name} with variant {v} ({VARIANTS[v]})...", flush=True)
            model_dir.mkdir(parents=True, exist_ok=True)
            start = time.perf_counter()
            with open(model_dir / "train.log", "w") as log:
                subprocess.run(cmd, check=True, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT)
            times.setdefault(name, {})[VARIANTS[v]] = (time.perf_counter() - start) / 60
            out.mkdir(parents=True, exist_ok=True)
            times_path.write_text(json.dumps(times, indent=2))

    width = max(len(VARIANT_LABELS[v]) for v in args.variants)
    print(f"\nTraining time for {args.iterations} iterations in minutes (speed-up over baseline)")
    print(f"{'':{width}}  " + "".join(f"{s:>16}" for s in scenes))
    for v in args.variants:
        cells = []
        for s in scenes:
            t, base = times[s].get(VARIANTS[v]), times[s].get(VARIANTS[0])
            if t is None:
                cells.append(f"{'-':>16}")
            elif base is None or v == 0:
                cells.append(f"{t:>16.2f}")
            else:
                cells.append(f"{t:>8.2f} ({base / t:.2f}x)")
        print(f"{VARIANT_LABELS[v]:{width}}  " + "".join(cells))
    print(f"\nResults saved to {times_path}")


if __name__ == "__main__":
    main()
