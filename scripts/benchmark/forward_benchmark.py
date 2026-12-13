"""Forward-projection benchmark of the rasteriser variants.

Renders each scene with each rasteriser variant from a set of cone-beam views
and times every kernel with Nsight Compute (`ncu`), which locks the GPU clocks
to base and flushes caches between kernels. Then:

* each view is rendered `--repeats` times and the median per kernel is kept,
  which filters out renders disturbed by other work on the GPU
* per-kernel time is averaged over the views
* FPS is 1000 / (sum of the mean kernel times in ms)
* every view is saved as an 8-bit PNG, for `image_metrics.py`

Example:
    uv run python scripts/benchmark/forward_benchmark.py \\
        chest=output/0_chest_cone beetle=output/1_beetle_cone --size 512

Each SCENE is `[NAME=]PATH`, where PATH is an R²-Gaussian model directory or a
`point_cloud.pickle`. Results are written to `--out`. Runs
that already have results are skipped, so an interrupted benchmark can be
resumed; pass `--force` to re-run them.
"""

import argparse
import csv
import json
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

from common import (
    DEFAULT_ANGLES,
    DEFAULT_DETECTOR_SIZE,
    DEFAULT_SDD,
    DEFAULT_SIZE,
    DEFAULT_SOD,
    KERNEL_FILTER,
    KERNEL_GROUPS,
    REPO_ROOT,
    VARIANT_LABELS,
    VARIANTS,
    build_view,
    kernel_group,
    load_gaussians,
    parse_scene,
    to_uint8,
)


def render(args: argparse.Namespace) -> None:
    """Render all views of one scene with one variant. Runs under ncu."""
    import numpy as np
    import torch
    from PIL import Image
    from xray_gaussian_rasterization_voxelization import GaussianRasterizationSettings, GaussianRasterizer

    scene = parse_scene(args.scenes[0])
    gaussians = {k: torch.from_numpy(v).cuda() for k, v in load_gaussians(scene.path).items()}
    means2d = torch.zeros_like(gaussians["positions"])
    out_dir = Path(args.out) / scene.name / VARIANTS[args.render]
    out_dir.mkdir(parents=True, exist_ok=True)

    def to_device(matrix: np.ndarray) -> torch.Tensor:
        # The rasteriser reads matrices in column-major order.
        return torch.from_numpy(np.ascontiguousarray(matrix.T)).cuda()

    for angle in args.angles:
        view = build_view(angle, args.size, args.size, args.sdd, args.sod, args.detector_size)
        settings = GaussianRasterizationSettings(
            image_height=args.size,
            image_width=args.size,
            tanfovx=view.tan_fovx,
            tanfovy=view.tan_fovy,
            scale_modifier=1.0,
            viewmatrix=to_device(view.view_matrix),
            projmatrix=to_device(view.full_projection),
            campos=torch.from_numpy(view.position).cuda(),
            prefiltered=False,
            mode=1,  # cone beam
            debug=False,
            variant=args.render,
        )
        for _ in range(args.repeats):
            with torch.no_grad():
                image, _ = GaussianRasterizer(settings)(
                    means3D=gaussians["positions"],
                    means2D=means2d,
                    opacities=gaussians["densities"],
                    scales=gaussians["scales"],
                    rotations=gaussians["rotations"],
                )
        Image.fromarray(to_uint8(image[0].cpu().numpy()), mode="L").save(out_dir / f"{angle:g}.png")


def profile(args: argparse.Namespace, scene_arg: str, variant: int, run_dir: Path) -> None:
    """Run `render` for one scene and variant under ncu and save per-kernel times."""
    report = run_dir / "ncu.csv"
    cmd = [
        args.ncu,
        "--metrics",
        "gpu__time_duration.sum,sm__cycles_elapsed.avg.per_second",
        "--kernel-name",
        KERNEL_FILTER,
        "--csv",
        "--page",
        "raw",
        "--print-units",
        "base",
        "--log-file",
        str(report),
        *args.ncu_args,
        sys.executable,
        __file__,
        scene_arg,
        "--render",
        str(variant),
        "--out",
        args.out,
        "--size",
        str(args.size),
        "--sdd",
        str(args.sdd),
        "--sod",
        str(args.sod),
        "--detector-size",
        str(args.detector_size),
        "--repeats",
        str(args.repeats),
        "--angles",
        *[f"{a:g}" for a in args.angles],
    ]
    run_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, check=True, cwd=REPO_ROOT)

    with open(report) as f:
        rows = list(csv.DictReader(line for line in f if line.startswith('"')))
    kernels = []
    for row in rows:
        name, duration = row["Kernel Name"], row["gpu__time_duration.sum"].replace(",", "")
        group = kernel_group(name)
        if group is None or not duration.replace(".", "").isdigit():
            continue
        clock = float(row["sm__cycles_elapsed.avg.per_second"].replace(",", "")) / 1e6
        kernels.append((group, name, float(duration), round(clock)))

    # Kernels arrive in launch order and every render starts with preprocess.
    launch = -1
    with open(run_dir / "kernels.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["angle", "repeat", "group", "kernel", "duration_ns", "sm_clock_mhz"])
        for group, name, duration, clock in kernels:
            if group == "preprocess":
                launch += 1
            view, repeat = divmod(launch, args.repeats)
            writer.writerow([f"{args.angles[view]:g}", repeat, group, name, duration, clock])
    if launch + 1 != len(args.angles) * args.repeats:
        raise RuntimeError(f"Expected {len(args.angles) * args.repeats} renders in {report}, found {launch + 1}")
    report.unlink()


def summarize(run_dir: Path) -> dict:
    """Per-kernel-group mean/std over views (ms), FPS and slowest-view FPS."""
    renders: dict[tuple[str, str], dict[str, float]] = {}
    clocks: list[float] = []
    with open(run_dir / "kernels.csv") as f:
        for row in csv.DictReader(f):
            groups = renders.setdefault((row["angle"], row["repeat"]), dict.fromkeys(KERNEL_GROUPS, 0.0))
            groups[row["group"]] += float(row["duration_ns"]) / 1e6
            if row["group"] in ("duplicateWithKeys", "render"):
                clocks.append(float(row["sm_clock_mhz"]))

    # The median over repeats of a view discards renders disturbed by other GPU work.
    per_view: dict[str, dict[str, list[float]]] = {}
    for (angle, _), groups in renders.items():
        for g, t in groups.items():
            per_view.setdefault(angle, {}).setdefault(g, []).append(t)
    views = [{g: statistics.median(ts) for g, ts in groups.items()} for groups in per_view.values()]
    groups = {
        g: {"mean": statistics.fmean(v[g] for v in views), "std": statistics.pstdev(v[g] for v in views)}
        for g in KERNEL_GROUPS
    }
    total = sum(g["mean"] for g in groups.values())
    return {
        "views": len(views),
        "kernels_ms": groups,
        "total_ms": total,
        "fps": 1000.0 / total,
        "fps_slowest_view": 1000.0 / max(sum(v.values()) for v in views),
        "sm_clock_mhz": {"min": min(clocks), "max": max(clocks)},
    }


def print_tables(results: dict, variants: list[int]) -> None:
    scenes = list(results)
    width = max(len(VARIANT_LABELS[v]) for v in variants)

    print("\nForward-projection FPS (speed-up over baseline)")
    print(f"{'':{width}}  " + "  ".join(f"{s:>18}" for s in scenes))
    for v in variants:
        cells = []
        for s in scenes:
            r = results[s].get(VARIANTS[v])
            base = results[s].get(VARIANTS[0])
            if r is None:
                cells.append(f"{'-':>18}")
            elif base is None or v == 0:
                cells.append(f"{r['fps']:>18.2f}")
            else:
                cells.append(f"{r['fps']:>9.2f} ({r['fps'] / base['fps']:.2f}x)")
        print(f"{VARIANT_LABELS[v]:{width}}  " + "  ".join(cells))

    for s in scenes:
        print(f"\nKernel time per view on {s}, ms: mean ± std over views (share of total)")
        print(f"{'':20}" + "".join(f"{VARIANTS[v]:>24}" for v in variants if VARIANTS[v] in results[s]))
        for g in KERNEL_GROUPS:
            cells = []
            for v in variants:
                r = results[s].get(VARIANTS[v])
                if r is None:
                    continue
                k = r["kernels_ms"][g]
                cells.append(f"{k['mean']:.2f} ± {k['std']:.2f} ({100 * k['mean'] / r['total_ms']:.0f}%)".rjust(24))
            print(f"{g:20}" + "".join(cells))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenes", nargs="+", metavar="SCENE", help="[NAME=]PATH of a trained model")
    parser.add_argument(
        "--variants", type=int, nargs="+", choices=list(VARIANTS), default=list(VARIANTS), help="raster variants"
    )
    parser.add_argument("--out", default="results/forward", help="output directory (default: %(default)s)")
    parser.add_argument("--angles", type=float, nargs="+", default=DEFAULT_ANGLES, help="view angles in degrees")
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE, help="detector resolution in pixels")
    parser.add_argument("--sdd", type=float, default=DEFAULT_SDD, help="source-to-detector distance")
    parser.add_argument("--sod", type=float, default=DEFAULT_SOD, help="source-to-origin distance")
    parser.add_argument("--detector-size", type=float, default=DEFAULT_DETECTOR_SIZE, help="detector side length")
    parser.add_argument(
        "--repeats", type=int, default=5, help="renders per view; the median is used (default: %(default)s)"
    )
    parser.add_argument("--ncu", default=shutil.which("ncu") or "ncu", help="Nsight Compute CLI (default: %(default)s)")
    parser.add_argument(
        "--ncu-args", nargs=argparse.REMAINDER, default=[], help="extra arguments passed to ncu; must come last"
    )
    parser.add_argument("--force", action="store_true", help="re-run scenes and variants that already have results")
    parser.add_argument("--render", type=int, choices=list(VARIANTS), help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.out = str(Path(args.out).resolve())

    if args.render is not None:
        render(args)
        return

    results, unstable = {}, []
    for scene_arg in args.scenes:
        scene = parse_scene(scene_arg)
        results[scene.name] = {}
        for v in args.variants:
            run_dir = Path(args.out) / scene.name / VARIANTS[v]
            if args.force or not (run_dir / "kernels.csv").exists():
                print(f"Profiling {scene.name} with variant {v} ({VARIANTS[v]})...", flush=True)
                profile(args, f"{scene.name}={scene.path.resolve()}", v, run_dir)
            results[scene.name][VARIANTS[v]] = summarize(run_dir)
            clock = results[scene.name][VARIANTS[v]]["sm_clock_mhz"]
            if clock["max"] > 1.1 * clock["min"]:
                unstable.append(f"{scene.name}/{VARIANTS[v]}: {clock['min']:.0f}-{clock['max']:.0f} MHz")

    with open(Path(args.out) / "forward.json", "w") as f:
        json.dump(results, f, indent=2)
    print_tables(results, args.variants)
    if unstable:
        print(
            "\nWarning: the SM clock changed during these runs, so kernel times are less comparable."
            "\nThis happens when ncu cannot lock the clocks or the GPU is power"
            "\nor thermally limited. The clock of every kernel is in kernels.csv.\n  " + "\n  ".join(unstable)
        )
    print(f"\nResults saved to {args.out}")


if __name__ == "__main__":
    main()
