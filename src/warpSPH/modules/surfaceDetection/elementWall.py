"""Solid support in the two passes of Barecasco detection and the covariance fit."""
import math
from dataclasses import replace

import torch
import warp as wp
from warpSPHBoundaries import fluxbridge as fb
from warpSPHBoundaries.fluxbridge.types.geometry import mat22, vec2
from warpSPHCore import (GradientScheme, OperationDirection, OperationProperties, RenormalizationState,
                         SupportScheme, WarpOperation, warpOperation)
from warpSPHCore.pinv import pinv_warp
from warpSPHCore.wp_type_config import scalar_t

from ...configurations.moduleConfigurations.surfaceDetection import NormalSource, SurfaceDetectionScheme
from .lambdaGrad import computeNormalsLambdaGrad
from .wp_barecascoCover import computeBarecascoCoverWarp
from .wp_barecascoCone import computeBarecascoConeCountWarp


def requireSurfaceWall(state, config, surface):
    if surface.scheme != SurfaceDetectionScheme.Barecasco or surface.normalSource != NormalSource.LambdaGrad:
        raise NotImplementedError('Element free-surface coverage requires Barecasco with LambdaGrad normals')
    fb.require_terms(state.rigidBodies, (fb.Term.cover_vector, fb.Term.sector_area,
                     fb.Term.kernel_occupancy, fb.Term.affine_gradient_trace), config.kernel, config.domain)


@wp.kernel(enable_backward=False)
def _completeSupport(rows: fb.InteractionRows, kernel: wp.int32, numberDensity: scalar_t,
                     cover: wp.array(dtype=vec2), covariance: wp.array(dtype=mat22),
                     wallCount: wp.array(dtype=scalar_t)):
    i = wp.tid()
    vector = vec2(scalar_t(0))
    moment = mat22()
    area = scalar_t(0)
    for j in range(fb.interaction_count(rows, i)):
        hit = fb.element_interaction(rows, i, j)
        if hit.active:
            vector += fb.cover_vector(rows, i, hit)
            area += fb.sector_area(rows, i, hit, vec2(scalar_t(0)), scalar_t(0), scalar_t(1))
            mass = fb.kernel_occupancy(rows, i, hit, kernel)
            moment += fb.kernel_affine_trace(rows, i, hit, kernel) + wp.identity(n=2, dtype=scalar_t) * mass
    cover[i] += numberDensity * vector
    covariance[i] += moment
    wallCount[i] += numberDensity * area


@wp.kernel(enable_backward=False)
def _completeCone(rows: fb.InteractionRows, axes: wp.array(dtype=vec2), sine: scalar_t, cosine: scalar_t,
                  numberDensity: scalar_t, count: wp.array(dtype=scalar_t)):
    i = wp.tid()
    area = scalar_t(0)
    for j in range(fb.interaction_count(rows, i)):
        hit = fb.element_interaction(rows, i, j)
        if hit.active:
            area += fb.sector_area(rows, i, hit, axes[i], sine, cosine)
    count[i] += numberDensity * area


def detectElementSurface(state, config, scheme, adjacency, boundary):
    surface = scheme.surfaceDetectionConfig
    op = OperationProperties(kernel=config.kernel, operation=WarpOperation.Gradient,
                             operationMode=OperationDirection.AllToAll, gradientMode=GradientScheme.Naive,
                             supportMode=SupportScheme.SuperSymmetric)
    cover = computeBarecascoCoverWarp(state, op, config.domain, adjacency=adjacency)
    covariance, counts = warpOperation(state, replace(op, operation=WarpOperation.Covariance), config.domain,
                                       adjacency=adjacency, covarianceReturnNumNeighbors=True)
    wallCount = torch.zeros_like(state.densities)
    numberDensity = 1 / config.dx**2
    boundary.evaluate(dict.fromkeys(boundary.lists, _completeSupport), state.positions, state.supports, config.domain,
                      inputs=(config.kernel.value, numberDensity),
                      outputs=(wp.from_torch(cover, dtype=vec2), wp.from_torch(covariance, dtype=mat22),
                               wp.from_torch(wallCount)))
    magnitude = torch.linalg.vector_norm(cover, dim=1, keepdim=True)
    axes = cover / torch.where(magnitude > 0, magnitude, 1.)
    angle = surface.barecascoThreshold / 2
    coneCount = computeBarecascoConeCountWarp(state, op, config.domain, axes, angle, adjacency=adjacency)
    boundary.evaluate(dict.fromkeys(boundary.lists, _completeCone), state.positions, state.supports, config.domain,
                      inputs=(wp.from_torch(axes, dtype=vec2), math.sin(angle), math.cos(angle), numberDensity),
                      outputs=(wp.from_torch(coneCount),))
    total = counts + wallCount
    # The undirected branch of the particle detector counts the particle itself.
    raw = torch.where(magnitude[:, 0] > 0, coneCount, total) < .5
    if surface.flagIsolated:
        raw = raw | ((counts <= 1) & (wallCount <= 0))
    inverse, eig = pinv_warp(covariance, total.to(torch.int32), symmetric=True)
    renorm = RenormalizationState(renormalizationMatrices=inverse)
    lambdas = eig.abs().amin(dim=-1)
    normals = computeNormalsLambdaGrad(state, config, scheme, surface, adjacency,
                                       lambdas=lambdas, renormalizationState=renorm)
    return raw, normals, renorm, lambdas
