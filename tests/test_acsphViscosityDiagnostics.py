"""Matching raw nu must not silently accept a different native viscosity floor."""
import pytest
from scripts.acsph_reference.viscosity_diagnostics import audit_viscosity


def native_input(tmp_path, *, nu=1e-6, alpha=.01):
    path=tmp_path/'input_values.dat'
    values=[.25,7.,110.73617295175053,nu,alpha,0.,1.,1e-5,.01,.4,2.]
    path.write_text(''.join(f'{v:.17g} # parameter\n' for v in values))
    return path


def test_same_raw_nu_rejects_recorded_wedge_comparison(tmp_path):
    result=audit_viscosity(native_input(tmp_path),.01,warp_nu=1e-6)
    assert result['effectiveNu']==pytest.approx(.0027684043237937634)
    assert not result['matches']


def test_zero_raw_nu_still_has_native_artificial_viscosity(tmp_path):
    result=audit_viscosity(native_input(tmp_path,nu=0.),.01,warp_nu=0.)
    assert result['effectiveNu']>0
    assert not result['matches']


def test_explicit_alpha_zero_matches_same_physical_coefficient(tmp_path):
    result=audit_viscosity(native_input(tmp_path,alpha=0.),.01,warp_nu=9.999999974752427e-7)
    assert result['matches']


def test_matching_rounded_effective_coefficient_is_allowed(tmp_path):
    result=audit_viscosity(native_input(tmp_path),.01,warp_nu=.0027684043161571026)
    assert result['matches']


@pytest.mark.parametrize('nu,alpha',[(float('nan'),.01),(-1.,.01),(0.,-.01)])
def test_invalid_coefficient_is_explicit(tmp_path,nu,alpha):
    with pytest.raises(ValueError):
        audit_viscosity(native_input(tmp_path,nu=nu,alpha=alpha),.01)


def test_matrix_requires_complete_consistent_explicit_coefficient():
    from scripts.acsph_reference.fluid_matrix import matched_viscosity
    assert matched_viscosity({}) is None
    record=dict(physicalNu=1e-6,alpha=.01,h=.02,soundSpeed=110.73617295175053,effectiveNu=.0027684043237937634)
    assert matched_viscosity(dict(acsph_viscosity=record))==record
    with pytest.raises(ValueError,match='native effective'):
        matched_viscosity(dict(acsph_viscosity=dict(record,effectiveNu=1e-6)))
    assert matched_viscosity(dict(acsph_viscosity=dict(record,physicalNu=.01,effectiveNu=.01)))['effectiveNu']==.01


def test_complete_restart_rejects_viscosity_model_change():
    from copy import deepcopy
    import torch
    from test_acsphMatrixRestart import saved_pair
    from scripts.acsph_reference.fluid_matrix import validate_restart
    saved,row=saved_pair()
    row['acsph_viscosity']=dict(physicalNu=0.,alpha=.01,h=.02,soundSpeed=10.,effectiveNu=.00025)
    with pytest.raises(ValueError,match='Restart changes acsph_viscosity'):
        validate_restart(saved,row,torch.float32)
    saved['matrixRow']['acsph_viscosity']=deepcopy(row['acsph_viscosity'])
    validate_restart(saved,row,torch.float32)


def test_explicit_comparison_pins_sound_speed_before_noise_initialization(tmp_path):
    from types import SimpleNamespace
    from test_acsphReferenceSolver import fixture
    from warpSPH.configurations import ArtificialCompressibleSPHConfig
    from scripts.acsph_reference.fluid_matrix import configure,VARIANT
    _,config,_=fixture([[0.,0.]],[0])
    sc=ArtificialCompressibleSPHConfig();ctx=SimpleNamespace(config=config,schemeConfig=sc)
    assert sc.acParams.uChar is None
    row=dict(boundary='periodic',acsph_variant=VARIANT,
        acsph_viscosity=dict(physicalNu=.01,alpha=.01,h=.0015,soundSpeed=10.,effectiveNu=.01))
    configure(ctx,row,tmp_path)
    assert sc.acParams.nu==.01 and sc.acParams.uChar==1.
    # randomFlow derives its scale only when no explicit value was supplied.
    measured_unit_max=.9999999403953552
    if sc.acParams.uChar is None:sc.acParams.uChar=measured_unit_max
    assert 10*sc.acParams.uChar==row['acsph_viscosity']['soundSpeed']
