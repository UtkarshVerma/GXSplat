/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#include <torch/extension.h>
#include "rasterize_points.h"
#include "voxelize_points.h"


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  py::enum_<CudaRasterizer::Rasterizer::Variant>(m, "Variant")
      .value("Baseline", CudaRasterizer::Rasterizer::Variant::Baseline)
      .value("NoDepsort", CudaRasterizer::Rasterizer::Variant::NoDepsort)
      .value("Coalesce", CudaRasterizer::Rasterizer::Variant::Coalesce)
      .value("Accutile", CudaRasterizer::Rasterizer::Variant::Accutile);
  m.def("rasterize_gaussians", &RasterizeGaussiansCUDA);
  m.def("rasterize_gaussians_backward", &RasterizeGaussiansBackwardCUDA);
  m.def("voxelize_gaussians", &VoxelizeGaussiansCUDA);
  m.def("voxelize_gaussians_backward", &VoxelizeGaussiansBackwardCUDA);
  m.def("mark_visible", &markVisible);
}