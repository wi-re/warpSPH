#!/usr/bin/env python3
"""Focused native owner contracts. Full Cartesian qualification is explicit.

No runtime imports until pytest starts. Run from the owning checkout; see
 docs/native_test_selection.md. This runner does not change repository defaults.
"""
import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

FRONTEND = {
    'pressure_acceleration': ['tests/test_nativePressureAccelerationAD.py','tests/test_nativePressureAccelerationSimulation.py','tests/test_nativeProjectionOperators.py::test_independent_dense_wall_contact_and_pressure_equations','tests/test_nativeProjectionOperators.py::test_owned_projection_maps_preserve_global_field_roles','tests/test_nativeProjectionOperators.py::test_independent_csr_widths_unused_prefix_and_derivative_guard'],
    'pressure_diagonal': ['tests/test_nativePressureDiagonalAD.py','tests/test_nativePressureDiagonalSimulation.py','tests/test_nativeProjectionOperators.py::test_independent_dense_wall_contact_and_pressure_equations','tests/test_nativeProjectionOperators.py::test_owned_projection_maps_preserve_global_field_roles','tests/test_nativeProjectionOperators.py::test_independent_csr_widths_unused_prefix_and_derivative_guard'],
    'contact_diagonal': ['tests/test_nativeContactDiagonalAD.py','tests/test_nativeContactDiagonalSimulation.py','tests/test_nativeProjectionOperators.py::test_independent_dense_wall_contact_and_pressure_equations','tests/test_nativeProjectionOperators.py::test_owned_projection_maps_preserve_global_field_roles','tests/test_nativeProjectionOperators.py::test_independent_csr_widths_unused_prefix_and_derivative_guard'],
    'sampled_gravity': ['tests/test_nativeSampledGravityAD.py','tests/test_nativeSampledGravitySimulation.py','tests/test_nativeProjectionOperators.py::test_independent_dense_wall_contact_and_pressure_equations','tests/test_nativeProjectionOperators.py::test_owned_projection_maps_preserve_global_field_roles','tests/test_nativeProjectionOperators.py::test_independent_csr_widths_unused_prefix_and_derivative_guard'],
    'density_rate': ['tests/test_nativeDensityRateAD.py','tests/test_nativeDensityRateSimulation.py','tests/test_nativeProjectionOperators.py::test_independent_dense_wall_contact_and_pressure_equations','tests/test_nativeProjectionOperators.py::test_owned_projection_maps_preserve_global_field_roles','tests/test_nativeProjectionOperators.py::test_independent_csr_widths_unused_prefix_and_derivative_guard'],
    'gradient_sum': ['tests/test_nativeGradientSumAD.py','tests/test_nativeGradientSumSimulation.py','tests/test_nativeProjectionOperators.py::test_independent_dense_wall_contact_and_pressure_equations','tests/test_nativeProjectionOperators.py::test_owned_projection_maps_preserve_global_field_roles','tests/test_nativeProjectionOperators.py::test_independent_csr_widths_unused_prefix_and_derivative_guard'],
    'wall_gradient': ['tests/test_nativeWallGradientAD.py','tests/test_nativeWallGradientSimulation.py','tests/test_nativeProjectionOperators.py::test_independent_dense_wall_contact_and_pressure_equations','tests/test_nativeProjectionOperators.py::test_owned_projection_maps_preserve_global_field_roles','tests/test_nativeProjectionOperators.py::test_independent_csr_widths_unused_prefix_and_derivative_guard'],
    'wall_moment': ['tests/test_nativeWallMomentAD.py','tests/test_nativeWallMomentSimulation.py','tests/test_nativeIncompressibleOperators.py::test_dense_periodic_moment_and_diagonal','tests/test_nativeIncompressibleOperators.py::test_owned_global_roles','tests/test_nativeIncompressibleOperators.py::test_widths_and_guards'],
    'alpha': ['tests/test_nativeAlphaAD.py','tests/test_nativeAlphaSimulation.py','tests/test_nativeIncompressibleOperators.py::test_dense_periodic_moment_and_diagonal','tests/test_nativeIncompressibleOperators.py::test_owned_global_roles','tests/test_nativeIncompressibleOperators.py::test_widths_and_guards'],
    'surface_pressure': ['tests/test_nativeSurfacePressureAD.py','tests/test_nativeSurfacePressureSimulation.py','tests/test_nativeDeltaOperators.py::test_pressure_signs_broadcast_masks_and_corrections'],
    'per_side_pressure': ['tests/test_nativePerSidePressureAD.py','tests/test_nativePerSidePressureSimulation.py'],
    'implicit_pairs_scope': ['tests/test_nativeImplicitPairScope.py'],
    'sample_shift': ['tests/test_nativeSampleShiftAD.py','tests/test_nativeSampleShiftSimulation.py','tests/test_nativeShiftingOperators.py::test_sampling_scaling_stays_in_controller_and_products_are_native','tests/test_nativeShiftingOperators.py::test_raw_and_sampling_shift_corrections','tests/test_nativeShiftingOperators.py::test_owned_shift_and_maximum_keep_global_row_identity'],
    'raw_shift': ['tests/test_nativeRawShiftAD.py','tests/test_nativeShiftingOperators.py::test_raw_and_sampling_shift_corrections','tests/test_nativeShiftingOperators.py::test_owned_shift_and_maximum_keep_global_row_identity'],
    'shifting_velocity': ['tests/test_nativeShiftingVelocityAD.py','tests/test_nativeShiftingVelocitySimulation.py','tests/test_nativeShiftingOperators.py::test_characteristic_velocity_has_independent_maximum_oracle','tests/test_nativeShiftingOperators.py::test_owned_shift_and_maximum_keep_global_row_identity'],
    'surface_normalization': ['tests/test_nativeSurfaceNormalization.py'],
    'surface_counts': ['tests/test_nativeSurfaceCountsAD.py','tests/test_nativeSurfaceCountsSimulation.py'],
    'maximum_support': ['tests/test_nativeMaximumSupport.py','tests/test_nativeSurfaceDilateAD.py::test_maximum_support_nan_and_signed_zero_directions'],
    'surface_dilate': ['tests/test_nativeSurfaceDilateAD.py','tests/test_nativeSurfaceDilateSimulation.py',
        'tests/test_nativeSurfaceOperators.py::test_surface_family_warp_parity',
        'tests/test_nativeSurfaceOperators.py::test_owned_surface_global_self_and_extras',
        'tests/test_nativeSurfaceOperators.py::test_dense_cover_cone_dilation_and_nearest_winners'],
    'sum_volume': ['tests/test_nativeSumVolumeReplay.py',
        'tests/test_nativeSumContract.py::test_shared_roles_fields_and_geometry_only_native_dual',
        'tests/test_nativeSumContract.py::test_complete_native_tangent_reverse_actual_gradcheck',
        'tests/test_nativeSumContract.py::test_sole_unread_state_retains_zero_dependency'],
    'periodic_replay': ['tests/test_nativePeriodicReplay.py'],
    'barecasco_normal': ['tests/test_nativeBarecascoNormalAD.py','tests/test_nativeBarecascoNormalSimulation.py',
        'tests/test_nativeSurfaceOperators.py::test_surface_family_warp_parity',
        'tests/test_nativeSurfaceOperators.py::test_owned_surface_global_self_and_extras'],
    'surface_nearest': ['tests/test_nativeSurfaceNearestAD.py','tests/test_nativeSurfaceNearestSimulation.py',
        'tests/test_nativeSurfaceOperators.py::test_surface_family_warp_parity',
        'tests/test_nativeSurfaceOperators.py::test_owned_surface_global_self_and_extras'],
    'surface_cover': ['tests/test_nativeSurfaceCoverAD.py','tests/test_nativeSurfaceCoverSimulation.py',
        'tests/test_nativeSurfaceOperators.py::test_surface_family_warp_parity',
        'tests/test_nativeSurfaceOperators.py::test_owned_surface_global_self_and_extras'],
    'pinv_dispatch': ['tests/test_nativePinvDispatchSimulation.py'],
    'pesph_force': ['tests/test_nativePesphForceAD.py','tests/test_nativePesphForceSimulation.py'],
    'pesph_sums': ['tests/test_nativePesphSumsAD.py','tests/test_nativePesphSumsSimulation.py'],
    'inutsuka': ['tests/test_nativeInutsukaAD.py','tests/test_nativeInutsukaSimulation.py',
        'tests/test_nativeGodunovOperators.py::test_owned_gaussian_and_energy_fields',
        'tests/test_nativeGodunovOperators.py::test_csr_prefix_and_derivative_products',
        'tests/test_nativeGodunovOperators.py::test_inutsuka_pair_moments_remain_finite_in_small_length_units',
        'tests/test_nativeGodunovOperators.py::test_coincident_distinct_particles_have_zero_inutsuka_pair_gradient'],
    'gaussian_density': ['tests/test_nativeGaussianDensityAD.py','tests/test_nativeGaussianDensitySimulation.py',
        'tests/test_nativeGodunovOperators.py::test_independent_truncated_gaussian_equation',
        'tests/test_nativeGodunovOperators.py::test_owned_gaussian_and_energy_fields'],
    'comp_work': ['tests/test_nativeCompWorkAD.py','tests/test_nativeCompWorkSimulation.py',
        'tests/test_nativeCompOperators.py::test_shared_work_retained_replay_energy_and_native_derivatives',
        'tests/test_nativeCompOperators.py::test_native_accepted_steps_keep_stage_energy_and_order'],
    'comp_heating': ['tests/test_nativeCompHeatingAD.py','tests/test_nativeCompHeatingSimulation.py',
        'tests/test_nativeCompOperators.py::test_all_pi_models_force_pair_and_predictor_parity'],
    'comp_force': ['tests/test_nativeCompForceAD.py','tests/test_nativeCompForceSimulation.py',
        'tests/test_nativeCompOperators.py::test_all_pi_models_force_pair_and_predictor_parity',
        'tests/test_nativeCompOperators.py::test_riemann_viscosity_solver_selection',
        'tests/test_nativeCompOperators.py::test_shared_work_retained_replay_energy_and_native_derivatives',
        'tests/test_nativeCompOperators.py::test_regularized_momentum_balance_has_independent_pair_oracle'],
    'heating': ['tests/test_nativeHeatingAD.py','tests/test_nativeHeatingSimulation.py',
        'tests/test_nativeDissipationOperators.py::test_all_viscosity_heating_and_conductivity_models',
        'tests/test_nativeDissipationOperators.py::test_reconstruction_and_pair_limiters',
        'tests/test_nativeDissipationOperators.py::test_two_particle_signal_viscosity_and_conjugate_heat_oracle'],
    'dissipation_viscosity': ['tests/test_nativeDissipationViscosityAD.py',
        'tests/test_nativeDissipationViscositySimulation.py',
        'tests/test_nativeDissipationOperators.py::test_all_viscosity_heating_and_conductivity_models',
        'tests/test_nativeDissipationOperators.py::test_reconstruction_and_pair_limiters'],
    'conductivity': ['tests/test_nativeConductivityAD.py','tests/test_nativeConductivitySimulation.py',
        'tests/test_nativeDissipationOperators.py::test_all_viscosity_heating_and_conductivity_models',
        'tests/test_nativeDissipationOperators.py::test_conduction_scale_matches_pair_oracle_and_conserves_heat'],
    'delta_viscosity': ['tests/test_nativeDeltaViscosityAD.py','tests/test_nativeDeltaViscositySimulation.py',
        'tests/test_nativeDeltaOperators.py::test_velocity_branches_and_corrections',
        'tests/test_nativeDeltaOperators.py::test_reference_mass_metadata[1]'],
    'delta_density': ['tests/test_nativeDeltaDensityAD.py','tests/test_nativeDeltaDensitySimulation.py',
        'tests/test_nativeDeltaOperators.py::test_all_density_schemes_and_fields',
        'tests/test_nativeDeltaOperators.py::test_explicit_native_density_accepts_derivatives',
        'tests/test_nativeDeltaOperators.py::test_reference_mass_metadata[0]'],
    'rhentropy': ['tests/test_nativeReadHayfieldEntropy.py','tests/test_nativeReadHayfieldEntropySimulation.py',
        'tests/test_nativeShockOperators.py::test_matrix_signal_and_entropy_warp_parity',
        'tests/test_nativeShockOperators.py::test_owned_rows_preserve_global_self_identity_and_maximum'],
    'rhvmax': ['tests/test_nativeReadHayfieldVmax.py','tests/test_nativeReadHayfieldVmaxSimulation.py',
        'tests/test_nativeShockOperators.py::test_matrix_signal_and_entropy_warp_parity',
        'tests/test_nativeShockOperators.py::test_owned_rows_preserve_global_self_identity_and_maximum'],
    'vsig': ['tests/test_nativeVsigContract.py','tests/test_nativeVsigSimulation.py',
        'tests/test_nativeShockOperators.py::test_matrix_signal_and_entropy_warp_parity',
        'tests/test_nativeShockOperators.py::test_owned_rows_preserve_global_self_identity_and_maximum',
        'tests/test_nativeShockOperators.py::test_default_sound_and_explicit_derivative_contract'],
    'godunov': ['tests/test_nativeGodunovAD.py','tests/test_nativeGodunovSimulation.py','tests/test_nativeGodunovOperators.py',
        'tests/test_nativeDissipationOperators.py::test_reconstruction_and_pair_limiters',
        'tests/test_nativeUtilityOperators.py::test_mean_phi_reuses_pair_limiter_and_bounded_owned_rows'],
    'reconstruction_phi': ['tests/test_nativeReconstructionPhi.py',
        'tests/test_nativeUtilityOperators.py::test_mean_phi_reuses_pair_limiter_and_bounded_owned_rows',
        'tests/test_nativeDissipationOperators.py::test_reconstruction_and_pair_limiters',
        'tests/test_nativeDissipationOperators.py::test_moving_frame_reconstruction_matches_pair_force_and_heat_oracle',
        'tests/test_nativeDissipationOperators.py::test_large_finite_midpoint_corrections_do_not_overflow_the_pair_sum'],
    'reconstruction_matrix': ['tests/test_nativeReconstructionMatrix.py',
        'tests/test_nativeShockOperators.py::test_matrix_signal_and_entropy_warp_parity',
        'tests/test_nativeShockOperators.py::test_matrix_reuses_covariance_when_correction_policies_agree',
        'tests/test_nativeShockOperators.py::test_owned_rows_preserve_global_self_identity_and_maximum'],
    'sum': ['tests/test_nativeSumContract.py', 'tests/test_sumReferenceContract.py',
            'tests/test_nativeSumSimulation.py'],
    'liu': ['tests/test_nativeLiuContract.py', 'tests/test_nativeBoundaryOperators.py'],
    'mdbc': ['tests/test_nativeMdbcContract.py', 'tests/test_nativeBoundaryOperators.py'],
}
CORE = {
    owner: [f'tests/native/torch/test_{owner}_contract.py']
    for owner in ('density', 'interpolate', 'gradient', 'divergence', 'curl',
                  'laplacian', 'covariance', 'density_block', 'crk_volume',
                  'crk_moments', 'crk_density', 'polyfit')
}
for owner in ('density', 'interpolate', 'gradient', 'divergence', 'curl', 'laplacian', 'covariance'):
    CORE[owner].append(f'tests/native/torch/test_{owner}_explicit_contract.py')
CORE['pinv_dispatch'] = ['tests/warp/linalg/test_pinv_dispatch.py',
    'tests/warp/linalg/test_pinv.py::test_strided_batches_match_dense_reference',
    'tests/warp/linalg/test_pinv.py::test_rtolIsTheCutOff',
    'tests/warp/linalg/test_pinv.py::test_forward_ad_preserves_both_matrix_and_value_tangents',
    'tests/warp/linalg/test_pinv.py::test_forward_ad_of_values_alone',
    'tests/warp/linalg/test_pinv.py::test_native_precision_and_value_dtype_are_explicit',
    'tests/warp/linalg/test_pinv.py::test_noHostSync',
    'tests/warp/linalg/test_pinv.py::test_nondefault_stream_and_graph_replay']
CORE['polyfit'].append('tests/native/torch/test_polyfit.py')
CORE['crk_density'].append('tests/native/torch/test_crk_density_pipeline_contract.py')


# Keep small regressions for defects found during qualification in every routine.
# Large Cartesian boundary campaigns (for example sum) still use the cover.
ROUTINE_REGRESSIONS = {'test_invalid_coefficient_rejection_matches_warp','test_periodic_zero_replay_bounds_follow_actual_winding','test_calibrated_normalization_unused_kernel_replay','test_aliased_self_pair_singular_replay','test_discrete_count_singular_and_unused_replay','test_all_support_policies','test_nonzero_counts_and_public_threshold','test_support_cutoff_reverse_admission','test_maronne_normal_threshold','test_unused_scalar_kernel_singular_boundary','test_capture_primal_reverse_and_zero_jvp','test_maximum_support_entrypoint_products','test_maximum_support_nan_and_signed_zero_directions','test_singular_and_unused_reverse_replay',
                       'test_all_kernel_admission_and_products',
                       'test_all_support_policies','test_all_directionality_masks','test_unused_division_reverse_and_selected_forward',
                       'test_unvisited_singular_division_has_zero_adjoints','test_unwrapped_bounds_have_no_reverse_dependency',
                       'test_unwrapped_nan_bound_directions_leave_jvp_unchanged',
                       'test_wrapped_primal_reverse_and_forward_bounds_products','test_zero_cover_singular_and_unused_gradient_replay','test_first_winner_masks_sentinel_and_boundary_reverse','test_boundary_floor_and_nonfinite_reverse','test_boundaries_zero_and_singular_arithmetic',
                       'test_kernel_boundary_reverse_categories',
                       'test_contact_boundaries_and_zero_gate_derivatives',
                       'test_first_found_and_fallback_branches',
                       'test_early_continues_and_zero_factor_derivatives',
                       'test_clamps_zero_factors_and_morris_override',
                       'test_branch_boundaries_and_live_zero_factors',
                       'test_monaghan_gates_and_live_zero_factors',
                       'test_zero_factors_monaghan_and_live_pressure_branches'}


def coverage_rows(rows, tier):
    """Baseline plus changed axes for routine; all pairs for owner closeout.

    Always retain each test function. Routine varies each axis to its last value
    (kernel/dtype to its middle value too). Owner covers every value and every
    valid pair, including branch interactions, without the full Cartesian set.
    Work on actual callspecs so dependent parametrization remains valid.
    """
    if rows[0].path.name in {'test_nativeShiftingVelocityAD.py','test_nativeRawShiftAD.py','test_nativeSampleShiftAD.py','test_nativeImplicitPairScope.py'}:
        # This bounded owner avoids independent Cartesian axes. Keep every
        # policy, singular replay, derivative and capture contract in routine.
        return rows
    if tier == 'owner' and rows[0].path.name in {'test_nativePerSidePressureAD.py','test_nativeSurfacePressureAD.py','test_nativeAlphaAD.py','test_nativeWallMomentAD.py','test_nativeWallGradientAD.py','test_nativeGradientSumAD.py','test_nativeDensityRateAD.py','test_nativePressureAccelerationAD.py','test_nativePressureDiagonalAD.py','test_nativeContactDiagonalAD.py','test_nativeSampledGravityAD.py'}:
        return rows
    if tier == 'owner' and rows[0].path.name == 'test_nativeSurfaceCountsAD.py' and rows[0].originalname in {'test_scalar_weighted_reverse_zero_jvp_and_equation','test_sparse_strides_duplicate_edges_and_determinism'}:
        return rows
    if tier == 'routine' and rows[0].path.name == 'test_nativeSurfaceCountsAD.py':
        name=rows[0].originalname
        if name == 'test_all_kernel_metadata_and_unused_products':
            # Maronne uses xi; cone does not read the kernel value.
            return [r for r in rows if r.callspec.params['mode']=='maronne' or getattr(r.callspec.params['kernel'],'value',None) in (0,42)]
        if name == 'test_all_directionality_masks':
            # Direction masks are integer predicates shared by both modes.
            return [r for r in rows if r.callspec.params['mode']=='maronne' or getattr(r.callspec.params['direction'],'value',None)==0]
    if tier == 'routine' and rows[0].originalname in ROUTINE_REGRESSIONS:
        return rows
    if len(rows) < 2:
        return rows
    params = [getattr(item, 'callspec', None) for item in rows]
    names = list(params[0].params) if params[0] else []
    values = [{name: repr(p.params[name]) for name in names} for p in params]
    levels = {name: list(dict.fromkeys(v[name] for v in values)) for name in names}
    wanted = set()
    if tier == 'routine':
        for name in names:
            chosen = [levels[name][0], levels[name][-1]]
            if name in ('kernel', 'dtype'):
                chosen.append(levels[name][len(levels[name]) // 2])
            wanted.update(((name, value),) for value in chosen)
    else:
        for v in values:
            wanted.update(((name, v[name]),) for name in names)
            wanted.update(tuple((name, v[name]) for name in pair)
                          for pair in combinations(names, 2))
    def covered(v):
        return {token for token in wanted if all(v[name] == value for name, value in token)}
    if tier == 'routine':
        selected = {0}
        # Preserve the pressure-sum pole and fractional cutoff regressions
        # without multiplying the routine by all kernel/boundary pairs.
        if rows[0].originalname == 'test_force_kernel_boundary_and_zero_adjoint_reverse':
            selected.update(i for i,p in enumerate(params)
                if (getattr(p.params.get('kernel'),'value',None),p.params.get('separation'))
                in ((31,0.0),(40,1e-16),(42,1.0)))
        if rows[0].originalname in {'test_kernel_boundary_and_zero_adjoint_reverse','test_contact_kernel_boundary_and_zero_adjoint'}:
            selected.update(i for i,p in enumerate(params)
                if (getattr(p.params.get('kernel'),'value',None),p.params.get('separation'))
                in ((40,1e-16),(42,1.0)))
        for token in sorted(wanted):
            name, value = token[0]
            candidates = [i for i, v in enumerate(values) if v[name] == value]
            selected.add(min(candidates, key=lambda i: sum(values[i][k] != values[0][k] for k in names)))
        return [rows[i] for i in sorted(selected)]
    selected = [0]
    wanted -= covered(values[0])
    while wanted:
        # Tie-breaking by collection order makes the manifest reproducible.
        index = max(range(len(rows)), key=lambda i: len(covered(values[i])))
        hits = covered(values[index])
        if not hits:
            raise RuntimeError('Uncovered parameter contract')
        selected.append(index)
        wanted -= hits
    return [rows[i] for i in sorted(set(selected))]


class Selection:
    def __init__(self, tier, manifest):
        self.tier, self.manifest = tier, manifest

    def pytest_collection_modifyitems(self, config, items):
        if self.tier != 'exhaustive':
            groups = defaultdict(list)
            for item in items:
                groups[(str(item.path), item.originalname or item.name)].append(item)
            keep = {id(x) for group in groups.values() for x in coverage_rows(group, self.tier)}
            dropped = [x for x in items if id(x) not in keep]
            items[:] = [x for x in items if id(x) in keep]
            config.hook.pytest_deselected(items=dropped)

    def pytest_collection_finish(self, session):
        if self.manifest:
            Path(self.manifest).write_text('\n'.join(x.nodeid for x in session.items) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--layer', choices=('frontend', 'core'), default='frontend')
    parser.add_argument('--owner', required=True)
    parser.add_argument('--tier', choices=('routine', 'owner', 'exhaustive'), default='routine')
    parser.add_argument('--manifest', help='Write selected node IDs outside the checkout')
    args, extra = parser.parse_known_args()
    owners = FRONTEND if args.layer == 'frontend' else CORE
    if args.owner not in owners:
        parser.error('Unknown owner; choose from ' + ', '.join(owners))
    paths = owners[args.owner]
    if any(not Path(p.split('::')[0]).is_file() for p in paths):
        parser.error('Owner tests missing; run in the owning checkout after its contracts exist')
    import pytest
    return pytest.main([*paths, *extra], plugins=[Selection(args.tier, args.manifest)])


if __name__ == '__main__':
    raise SystemExit(main())
