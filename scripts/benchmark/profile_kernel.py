"""Nsight Compute memory and warp metrics of one rasteriser kernel.

Profiles a kernel of the rasterisation pipeline for each rasteriser variant
and averages the metrics over the views. It renders the same views as
`forward_benchmark.py`, and the kernel is selected by a regular expression on
its name (for example `duplicateWithKeys`, `renderCUDA` or `preprocessCUDA`).

Example:
    uv run python scripts/benchmark/profile_kernel.py chest=output/0_chest_cone \\
        --kernel duplicateWithKeys --variants 1 2
"""

import argparse
import csv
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
    REPO_ROOT,
    VARIANTS,
    parse_scene,
)

METRICS = {
    "Kernel runtime (ms)": ("gpu__time_duration.sum", 1e-6),
    "Active threads per warp instruction": ("smsp__thread_inst_executed_per_inst_executed.ratio", 1),
    "Bytes used per 32-byte sector (load)": ("smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.ratio", 1),
    "Bytes used per 32-byte sector (store)": ("smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio", 1),
    "Load sectors transacted": ("l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum", 1),
    "Store sectors transacted": ("l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum", 1),
    "Occupancy (%)": ("sm__warps_active.avg.pct_of_peak_sustained_active", 1),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene", metavar="SCENE", help="[NAME=]PATH of a trained model")
    parser.add_argument(
        "--kernel", default="duplicateWithKeys", help="regex matching the kernel name (default: %(default)s)"
    )
    parser.add_argument(
        "--variants", type=int, nargs="+", choices=list(VARIANTS), default=[1, 2], help="raster variants"
    )
    parser.add_argument("--out", default="results/kernels", help="output directory (default: %(default)s)")
    parser.add_argument("--angles", type=float, nargs="+", default=DEFAULT_ANGLES, help="view angles in degrees")
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE, help="detector resolution in pixels")
    parser.add_argument("--sdd", type=float, default=DEFAULT_SDD, help="source-to-detector distance")
    parser.add_argument("--sod", type=float, default=DEFAULT_SOD, help="source-to-origin distance")
    parser.add_argument("--detector-size", type=float, default=DEFAULT_DETECTOR_SIZE, help="detector side length")
    parser.add_argument("--ncu", default=shutil.which("ncu") or "ncu", help="Nsight Compute CLI (default: %(default)s)")
    args = parser.parse_args()

    scene = parse_scene(args.scene)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for v in args.variants:
        report = out / f"{scene.name}_{VARIANTS[v]}.csv"
        print(f"Profiling {args.kernel} on {scene.name} with variant {v} ({VARIANTS[v]})...", flush=True)
        subprocess.run(
            [
                args.ncu,
                "--metrics",
                ",".join(m for m, _ in METRICS.values()),
                "--kernel-name",
                f"regex:{args.kernel}",
                "--csv",
                "--page",
                "raw",
                "--print-units",
                "base",
                "--log-file",
                str(report),
                sys.executable,
                str(Path(__file__).with_name("forward_benchmark.py")),
                f"{scene.name}={scene.path.resolve()}",
                "--render",
                str(v),
                "--repeats",
                "1",
                "--out",
                str(out / "images"),
                "--size",
                str(args.size),
                "--sdd",
                str(args.sdd),
                "--sod",
                str(args.sod),
                "--detector-size",
                str(args.detector_size),
                "--angles",
                *[f"{a:g}" for a in args.angles],
            ],
            check=True,
            cwd=REPO_ROOT,
        )
        with open(report) as f:
            rows = [r for r in csv.DictReader(line for line in f if line.startswith('"')) if r["Kernel Name"]]
        if not rows:
            raise RuntimeError(f"No kernel matching {args.kernel!r} was launched with variant {v}")
        results[v] = {
            label: statistics.fmean(float(r[metric].replace(",", "")) * scale for r in rows)
            for label, (metric, scale) in METRICS.items()
        }

    print(f"\n{args.kernel} on {scene.name}, mean over {len(args.angles)} views")
    print(f"{'Metric':40}" + "".join(f"{VARIANTS[v]:>20}" for v in args.variants))
    for label in METRICS:
        print(f"{label:40}" + "".join(f"{results[v][label]:>20,.2f}" for v in args.variants))
    print(f"\nRaw ncu reports saved to {out}")


if __name__ == "__main__":
    main()
