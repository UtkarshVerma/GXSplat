/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 * 
 * Modified from code base https://github.com/graphdeco-inria/diff-gaussian-rasterization
 * by Tao Jun Lin
 * 
 */

#ifndef CUDA_RASTERIZER_AUXILIARY_H_INCLUDED
#define CUDA_RASTERIZER_AUXILIARY_H_INCLUDED

#include "config.h"
#include "stdio.h"

#define BLOCK_SIZE (BLOCK_X * BLOCK_Y)
#define NUM_WARPS (BLOCK_SIZE/32)

// Spherical harmonics coefficients
__device__ const float SH_C0 = 0.28209479177387814f;
__device__ const float SH_C1 = 0.4886025119029199f;
__device__ const float SH_C2[] = {
	1.0925484305920792f,
	-1.0925484305920792f,
	0.31539156525252005f,
	-1.0925484305920792f,
	0.5462742152960396f
};
__device__ const float SH_C3[] = {
	-0.5900435899266435f,
	2.890611442640554f,
	-0.4570457994644658f,
	0.3731763325901154f,
	-0.4570457994644658f,
	1.445305721320277f,
	-0.5900435899266435f
};

__forceinline__ __device__ float ndc2Pix(float v, int S)
{
	return ((v + 1.0) * S - 1.0) * 0.5;   // -1.0 is used to compensate for half pixel
}

__forceinline__ __device__ void getRect(const float2 p, int max_radius, uint2& rect_min, uint2& rect_max, dim3 grid)
{
	rect_min = {
		min(grid.x, max((int)0, (int)((p.x - max_radius) / BLOCK_X))),
		min(grid.y, max((int)0, (int)((p.y - max_radius) / BLOCK_Y)))
	};
	rect_max = {
		min(grid.x, max((int)0, (int)((p.x + max_radius + BLOCK_X - 1) / BLOCK_X))),
		min(grid.y, max((int)0, (int)((p.y + max_radius + BLOCK_Y - 1) / BLOCK_Y)))
	};
}

__forceinline__ __device__ float3 transformPoint4x3(const float3& p, const float* matrix)
{
	float3 transformed = {
		matrix[0] * p.x + matrix[4] * p.y + matrix[8] * p.z + matrix[12],
		matrix[1] * p.x + matrix[5] * p.y + matrix[9] * p.z + matrix[13],
		matrix[2] * p.x + matrix[6] * p.y + matrix[10] * p.z + matrix[14],
	};
	return transformed;
}

__forceinline__ __device__ float4 transformPoint4x4(const float3& p, const float* matrix)
{
	float4 transformed = {
		matrix[0] * p.x + matrix[4] * p.y + matrix[8] * p.z + matrix[12],
		matrix[1] * p.x + matrix[5] * p.y + matrix[9] * p.z + matrix[13],
		matrix[2] * p.x + matrix[6] * p.y + matrix[10] * p.z + matrix[14],
		matrix[3] * p.x + matrix[7] * p.y + matrix[11] * p.z + matrix[15]
	};
	return transformed;
}

__forceinline__ __device__ float3 transformVec4x3(const float3& p, const float* matrix)
{
	float3 transformed = {
		matrix[0] * p.x + matrix[4] * p.y + matrix[8] * p.z,
		matrix[1] * p.x + matrix[5] * p.y + matrix[9] * p.z,
		matrix[2] * p.x + matrix[6] * p.y + matrix[10] * p.z,
	};
	return transformed;
}

__forceinline__ __device__ float3 transformVec4x3Transpose(const float3& p, const float* matrix)
{
	float3 transformed = {
		matrix[0] * p.x + matrix[1] * p.y + matrix[2] * p.z,
		matrix[4] * p.x + matrix[5] * p.y + matrix[6] * p.z,
		matrix[8] * p.x + matrix[9] * p.y + matrix[10] * p.z,
	};
	return transformed;
}

__forceinline__ __device__ float dnormvdz(float3 v, float3 dv)
{
	float sum2 = v.x * v.x + v.y * v.y + v.z * v.z;
	float invsum32 = 1.0f / sqrt(sum2 * sum2 * sum2);
	float dnormvdz = (-v.x * v.z * dv.x - v.y * v.z * dv.y + (sum2 - v.z * v.z) * dv.z) * invsum32;
	return dnormvdz;
}

__forceinline__ __device__ float3 dnormvdv(float3 v, float3 dv)
{
	float sum2 = v.x * v.x + v.y * v.y + v.z * v.z;
	float invsum32 = 1.0f / sqrt(sum2 * sum2 * sum2);

	float3 dnormvdv;
	dnormvdv.x = ((+sum2 - v.x * v.x) * dv.x - v.y * v.x * dv.y - v.z * v.x * dv.z) * invsum32;
	dnormvdv.y = (-v.x * v.y * dv.x + (sum2 - v.y * v.y) * dv.y - v.z * v.y * dv.z) * invsum32;
	dnormvdv.z = (-v.x * v.z * dv.x - v.y * v.z * dv.y + (sum2 - v.z * v.z) * dv.z) * invsum32;
	return dnormvdv;
}

__forceinline__ __device__ float4 dnormvdv(float4 v, float4 dv)
{
	float sum2 = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
	float invsum32 = 1.0f / sqrt(sum2 * sum2 * sum2);

	float4 vdv = { v.x * dv.x, v.y * dv.y, v.z * dv.z, v.w * dv.w };
	float vdv_sum = vdv.x + vdv.y + vdv.z + vdv.w;
	float4 dnormvdv;
	dnormvdv.x = ((sum2 - v.x * v.x) * dv.x - v.x * (vdv_sum - vdv.x)) * invsum32;
	dnormvdv.y = ((sum2 - v.y * v.y) * dv.y - v.y * (vdv_sum - vdv.y)) * invsum32;
	dnormvdv.z = ((sum2 - v.z * v.z) * dv.z - v.z * (vdv_sum - vdv.z)) * invsum32;
	dnormvdv.w = ((sum2 - v.w * v.w) * dv.w - v.w * (vdv_sum - vdv.w)) * invsum32;
	return dnormvdv;
}

__forceinline__ __device__ float sigmoid(float x)
{
	return 1.0f / (1.0f + expf(-x));
}

__forceinline__ __device__ bool in_frustum(int idx,
	const float* orig_points,
	const float* viewmatrix,
	const float* projmatrix,
	bool prefiltered,
	float3& p_view)
{
	float3 p_orig = { orig_points[3 * idx], orig_points[3 * idx + 1], orig_points[3 * idx + 2] };

	// Bring points to screen space
	float4 p_hom = transformPoint4x4(p_orig, projmatrix);
	float p_w = 1.0f / (p_hom.w + 0.0000001f);
	float3 p_proj = { p_hom.x * p_w, p_hom.y * p_w, p_hom.z * p_w };
	p_view = transformPoint4x3(p_orig, viewmatrix);

	if (p_view.z <= 0.2f)// || ((p_proj.x < -1.3 || p_proj.x > 1.3 || p_proj.y < -1.3 || p_proj.y > 1.3)))
	{
		if (prefiltered)
		{
			printf("Point is filtered although prefiltered is set. This shouldn't happen!");
			__trap();
		}
		return false;
	}
	return true;
}

// AccuTile: tight ellipse-based tile bounds (SpeedySplat).
// When tile_list is null, the function only counts tiles.
__forceinline__ __device__ float2 computeEllipseIntersection(
	const float4 con_o, const float disc, const float t, const float2 p,
	const bool is_y, const float coord)
{
	float p_u = is_y ? p.y : p.x;
	float p_v = is_y ? p.x : p.y;
	float coeff = is_y ? con_o.x : con_o.z;
	float h = coord - p_u;
	float sqrt_term = sqrtf(disc * h * h + t * coeff);
	return {(-con_o.y * h - sqrt_term) / coeff + p_v,
		(-con_o.y * h + sqrt_term) / coeff + p_v};
}

__forceinline__ __device__ uint32_t accuTileTouched(
	const float2 p, const float4 con_o, const float opacity_mu, const dim3 grid,
	uint32_t* tile_list, uint32_t write_offset)
{
	float disc = con_o.y * con_o.y - con_o.x * con_o.z;

	if (con_o.x <= 0 || con_o.z <= 0 || disc >= 0)
		return 0;

	constexpr float kAlphaCutoff = 0.00001f;
	float t = -2.0f * logf(kAlphaCutoff / opacity_mu);
	t = fmaxf(9.0f, fminf(t, 24.0f));

	float x_term = sqrtf(-(con_o.y * con_o.y * t) / (disc * con_o.x));
	x_term = (con_o.y < 0) ? x_term : -x_term;
	float y_term = sqrtf(-(con_o.y * con_o.y * t) / (disc * con_o.z));
	y_term = (con_o.y < 0) ? y_term : -y_term;

	float2 bbox_argmin = {p.y - y_term, p.x - x_term};
	float2 bbox_argmax = {p.y + y_term, p.x + x_term};

	float2 bbox_min = {
		computeEllipseIntersection(con_o, disc, t, p, true, bbox_argmin.x).x,
		computeEllipseIntersection(con_o, disc, t, p, false, bbox_argmin.y).x};
	float2 bbox_max = {
		computeEllipseIntersection(con_o, disc, t, p, true, bbox_argmax.x).y,
		computeEllipseIntersection(con_o, disc, t, p, false, bbox_argmax.y).y};

	int2 rect_min = {max(0, min((int)grid.x, (int)(bbox_min.x / BLOCK_X))),
		max(0, min((int)grid.y, (int)(bbox_min.y / BLOCK_Y)))};
	int2 rect_max = {max(0, min((int)grid.x, (int)(bbox_max.x / BLOCK_X + 1))),
		max(0, min((int)grid.y, (int)(bbox_max.y / BLOCK_Y + 1)))};

	int y_span = rect_max.y - rect_min.y;
	int x_span = rect_max.x - rect_min.x;
	if (y_span * x_span == 0)
		return 0;

	bool is_y = y_span < x_span;
	float block_u = is_y ? BLOCK_Y : BLOCK_X;
	float block_v = is_y ? BLOCK_X : BLOCK_Y;

	if (is_y)
	{
		rect_min = {rect_min.y, rect_min.x};
		rect_max = {rect_max.y, rect_max.x};
		bbox_min = {bbox_min.y, bbox_min.x};
		bbox_max = {bbox_max.y, bbox_max.x};
		bbox_argmin = {bbox_argmin.y, bbox_argmin.x};
		bbox_argmax = {bbox_argmax.y, bbox_argmax.x};
	}

	uint32_t tiles_count = 0;
	float2 intersect_min_line, intersect_max_line;
	float ellipse_min, ellipse_max;
	intersect_max_line = {bbox_max.y, bbox_min.y};
	float min_line = rect_min.x * block_u;

	if (bbox_min.x <= min_line)
		intersect_min_line = computeEllipseIntersection(con_o, disc, t, p, is_y, min_line);
	else
		intersect_min_line = intersect_max_line;

	for (int u = rect_min.x; u < rect_max.x; ++u)
	{
		float max_line = min_line + block_u;
		if (max_line <= bbox_max.x)
			intersect_max_line = computeEllipseIntersection(con_o, disc, t, p, is_y, max_line);

		if (min_line <= bbox_argmin.y && bbox_argmin.y < max_line)
			ellipse_min = bbox_min.y;
		else
			ellipse_min = min(intersect_min_line.x, intersect_max_line.x);

		if (min_line <= bbox_argmax.y && bbox_argmax.y < max_line)
			ellipse_max = bbox_max.y;
		else
			ellipse_max = max(intersect_min_line.y, intersect_max_line.y);

		int min_tile_v = max(rect_min.y, min(rect_max.y, (int)(ellipse_min / block_v)));
		int max_tile_v = min(rect_max.y, max(rect_min.y, (int)(ellipse_max / block_v + 1)));
		int tiles_in_slice = max_tile_v - min_tile_v;
		tiles_count += tiles_in_slice;

		if (tile_list != nullptr)
		{
			for (int v = min_tile_v; v < max_tile_v; v++)
			{
				uint32_t tile_id = is_y ? (u * grid.x + v) : (v * grid.x + u);
				tile_list[write_offset++] = tile_id;
			}
		}

		intersect_min_line = intersect_max_line;
		min_line = max_line;
	}

	return tiles_count;
}

#define CHECK_CUDA(A, debug) \
A; if(debug) { \
auto ret = cudaDeviceSynchronize(); \
if (ret != cudaSuccess) { \
std::cerr << "\n[CUDA ERROR] in " << __FILE__ << "\nLine " << __LINE__ << ": " << cudaGetErrorString(ret); \
throw std::runtime_error(cudaGetErrorString(ret)); \
} \
}

#endif