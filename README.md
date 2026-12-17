# GXSplat

_High performance GPU accelerated 3DGS-based X-ray imaging_

GXSplat (**G**aussian splatting for **X**-ray imaging, accelerated) is a set of optimisations that make Gaussian-splatting X-ray forward projection faster on GPUs. X-ray attenuation, unlike RGB alpha blending, doesn't depend on the order Gaussians are added in. GXSplat restructures the rasterisation pipeline around that fact without changing the Gaussian attenuation model or the trained scenes. The techniques aren't tied to a particular method: they apply to any Gaussian-based X-ray forward projector with the usual _preprocess → duplicate → sort → render_ pipeline, such as X-Gaussian, R²-Gaussian, Vol3DGS or X-Field. The method, the motivation behind each optimisation, and all results are in our paper: [_GXSplat: High performance GPU accelerated 3DGS-based X-ray imaging_](https://arxiv.org/abs/2612.27041).

As a reference implementation, this repository applies GXSplat to [R²-Gaussian](https://github.com/Ruyi-Zha/r2_gaussian), which was the baseline in the paper. Use it to reproduce our results, run GXSplat on your own machine and data, or as a guide for porting the optimisations to other X-ray Gaussian renderers.

## Installation

Requires a CUDA toolkit (`nvcc`) and [uv](https://docs.astral.sh/uv/).

```sh
git clone --recursive https://github.com/UtkarshVerma/gxsplat.git
cd gxsplat
uv sync
```

This builds the CUDA extensions and installs TIGRE and PyTorch (CUDA 13.0 wheels by default).

### Using a different CUDA version

Any CUDA version with PyTorch wheels works, as long as its major version matches your `nvcc`. Override the `pytorch` index, e.g. for CUDA 12.6:

```sh
export UV_INDEX=pytorch=https://download.pytorch.org/whl/cu126
uv sync
```

Keep `UV_INDEX` exported; a `uv run` without it re-syncs to the CUDA 13.0 wheels. Alternatively, change the index `url` in [pyproject.toml](pyproject.toml). Either way, don't commit the resulting `uv.lock` change.

## Usage

The R²-Gaussian reference implementation keeps R²-Gaussian's training, evaluation and data pipeline. The only addition is `--raster_variant`, which chooses the rasteriser:

| `--raster_variant` | Rasteriser                                          |
| ------------------ | --------------------------------------------------- |
| `0` (default)      | Baseline R²-Gaussian                                |
| `1`                | Depth-sort removal                                  |
| `2`                | Depth-sort removal + coalesced `duplicateWithKeys`  |
| `3`                | Depth-sort removal + AccuTile Gaussian–tile culling |

Variants `1` and `2` are lossless: they render the same images as the baseline. Variant `3` gives up a little accuracy for more speed. All variants use the same Gaussian representation, so a model trained with one variant can be rendered with any other.

```sh
# Train
uv run python train.py -s <path to data> --raster_variant 2

# Render and evaluate a trained model
uv run python test.py -m <path to trained model> --raster_variant 2
```

`--raster_variant` works with any script that takes the pipeline parameters. You can also put `raster_variant: <n>` in a YAML file and pass it with `--config`. This is useful with `scripts/train_all.py`, which only forwards `--config` to `train.py`.

For data formats, generating your own projections, point-cloud initialisation (`initialize_pcd.py`) and all other `train.py`/`test.py` arguments, see the [R²-Gaussian README](https://github.com/Ruyi-Zha/r2_gaussian/blob/main/README.md).

## Benchmarking

The scripts in [`scripts/benchmark`](scripts/benchmark) compare the rasteriser variants on any trained model. Pass models as `NAME=PATH`, where `PATH` is a model folder written by `train.py`. Each script takes `--variants`, writes to `results/`, and lists its options with `--help`.

| Script                 | Measures                                                                                                                                                                             |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `forward_benchmark.py` | Per-kernel time and FPS of each variant over a set of cone-beam views, timed with [Nsight Compute](https://developer.nvidia.com/nsight-compute) (`ncu`). Also saves the projections. |
| `image_metrics.py`     | PSNR, SSIM and LPIPS of each variant against the baseline, on the projections saved by `forward_benchmark.py`.                                                                       |
| `profile_kernel.py`    | `ncu` memory and warp metrics of one kernel (`--kernel`) across variants.                                                                                                            |
| `training_time.py`     | Wall-clock training time with each variant. Arguments after `--` go to `train.py`.                                                                                                   |

For example, to compare all variants on your own model at a lower resolution:

```sh
uv run python scripts/benchmark/forward_benchmark.py mymodel=output/<model> --size 512 --angles 0 45 90
uv run --group benchmark python scripts/benchmark/image_metrics.py results/forward
uv run python scripts/benchmark/profile_kernel.py mymodel=output/<model> --kernel renderCUDA --variants 0 3
```

The views orbit the origin; set the geometry with `--size`, `--sdd`, `--sod`, `--detector-size` and `--angles`.

### Reproducing the paper

The paper's results use the scripts' default settings on four scenes. For Chest, Mount and Beetle, use R²-Gaussian's pre-trained models, `synthetic_dataset/cone_ntrain_75_angle_360/{0_chest_cone,2_mount_cone,1_beetle_cone}` from the [models link in the R²-Gaussian README](https://github.com/Ruyi-Zha/r2_gaussian/blob/main/README.md). For BrainWeb, download our pre-trained model from Zenodo ([doi:10.5281/zenodo.25164706](https://doi.org/10.5281/zenodo.25164706)):

```sh
curl -L -o brainweb.zip https://zenodo.org/records/25164707/files/brainweb.zip
unzip brainweb.zip -d data/models
```

Then, with `MODELS="chest=<chest model> mount=<mount model> beetle=<beetle model> brainweb=data/models/brainweb"`:

```sh
# Tables I–V, Figures 5–7
uv run python scripts/benchmark/forward_benchmark.py $MODELS
uv run --group benchmark python scripts/benchmark/image_metrics.py results/forward

# Table VII (RTX 5090 in the paper)
uv run python scripts/benchmark/profile_kernel.py chest=<chest model>

# Table VI: R²-Gaussian's cone_ntrain_25_angle_360 datasets, and BrainWeb with 75 projections
uv run python scripts/benchmark/training_time.py chest=<chest data> mount=<mount data> beetle=<beetle data> brainweb=<brainweb data>
```

The BrainWeb projections can be generated from a [BrainWeb](http://www.bic.mni.mcgill.ca/brainweb/) volume with the [synthetic data pipeline](data_generator/synthetic_dataset/README.md).

## Contributing

Open directions include porting the optimisations to other X-ray Gaussian renderers, tighter lossless Gaussian–tile intersections, and combining AccuTile with coalesced `duplicateWithKeys`.

In this reference implementation, all the optimisations are in R²-Gaussian's rasteriser submodule, [`r2_gaussian/submodules/xray-gaussian-rasterization-voxelization`](r2_gaussian/submodules/xray-gaussian-rasterization-voxelization). These files are also the place to start when porting GXSplat to another renderer:

- [`cuda_rasterizer/rasterizer_impl.cu`](r2_gaussian/submodules/xray-gaussian-rasterization-voxelization/cuda_rasterizer/rasterizer_impl.cu): variant dispatch and the `duplicateWithKeys` kernels, including the coalesced and AccuTile versions.
- [`cuda_rasterizer/forward.cu`](r2_gaussian/submodules/xray-gaussian-rasterization-voxelization/cuda_rasterizer/forward.cu): `preprocess`, including AccuTile tile counting.
- [`cuda_rasterizer/auxiliary.h`](r2_gaussian/submodules/xray-gaussian-rasterization-voxelization/cuda_rasterizer/auxiliary.h): the `accuTileTouched` helper.
- [`xray_gaussian_rasterization_voxelization/rasterization.py`](r2_gaussian/submodules/xray-gaussian-rasterization-voxelization/xray_gaussian_rasterization_voxelization/rasterization.py): the Python binding, which maps `raster_variant` to a variant.

After changing the CUDA sources, rebuild the extension:

```sh
uv sync --reinstall-package xray-gaussian-rasterization-voxelization
```

If you add a new lossless variant, check that it reproduces the baseline output (`--raster_variant 0`) for the same model and views.

## Acknowledgement, license and citation

This reference implementation is built on [R²-Gaussian](https://github.com/Ruyi-Zha/r2_gaussian). R²-Gaussian is itself adapted from [Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting), [SAX-NeRF](https://github.com/caiyuanhao1998/SAX-NeRF), [NAF](https://github.com/Ruyi-Zha/naf_cbct) and the [TIGRE toolbox](https://github.com/CERN/TIGRE). AccuTile comes from [Speedy-Splat](https://arxiv.org/abs/2412.00578). This research was supported by Philips Innovation Engineering and the Eureka Xecs project TASTI (grant no. 2022005), funded by the Netherlands Enterprise Agency (RVO) and the European Union.

This project is under the license of [Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting); see [LICENSE.md](LICENSE.md).

If you use GXSplat, please cite our paper:

```bibtex
@misc{verma_gxsplat,
  title  = {GXSplat: High performance GPU accelerated 3DGS-based X-ray imaging},
  author = {Utkarsh Verma and Klaus J. Engel and H. Peter Hofstee and Zaid Al-Ars},
  eprint = {2612.27041},
  archivePrefix = {arXiv},
  year   = {2026},
}
```
