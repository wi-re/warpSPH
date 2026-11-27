"""Shared pressure-moment consumer, with Scene and independent AD controls."""
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
import pytest
import torch
import test_fluxbridgeDensity as fixtures
from warpSPH.boundary import bindBodies
from warpSPH.modules.analyticBoundary import fluxbridgeDensity as module
from warpSPH.modules.iisph.boundaryIntegrals import computeIISPHBoundaryIntegrals

pytestmark=fixtures.pytestmark
DTYPE,DEVICE,TOL=fixtures.DTYPE,fixtures.DEVICE,fixtures.TOL


def moments(state,config,scheme):
    provider=scheme.boundaryProvider
    bindBodies(provider,scheme.rigidBodies,dtype=provider.compute_dtype(state))
    return computeIISPHBoundaryIntegrals(state,provider,.35,config.kernel)


def packed(aggregate):
    out=aggregate.out
    return torch.cat((out['lam'].reshape(-1),out['G'].reshape(-1),out['Cov'].reshape(-1)))


@pytest.mark.parametrize('solid',['inside','outside'])
@pytest.mark.parametrize('kernel',[fixtures.KernelFunctions.Wendland2,fixtures.KernelFunctions.Wendland4])
def test_world_moments_match_scene_share_density_workspace_and_own_outputs(solid,kernel,monkeypatch):
    state,config,scheme=fixtures.fixture(solid,kernel);old=fixtures.legacy(scheme)
    expected=moments(state,config,old)
    fixtures.density(state,config,scheme)
    step=scheme.boundaryProvider._fluxbridgeDensity.step
    actual=moments(state,config,scheme);snapshot=packed(actual).clone()
    assert scheme.boundaryProvider._fluxbridgeDensity.step is step
    def forbidden(*a,**k):raise AssertionError('qualified pressure moments used Scene evaluation')
    monkeypatch.setattr(scheme.boundaryProvider,'aggregate',forbidden)
    for key in ('lam','G','Cov'):torch.testing.assert_close(actual.out[key],expected.out[key],atol=TOL,rtol=TOL)
    state.positions=state.positions+.01
    moments(state,config,scheme)
    torch.testing.assert_close(packed(actual),snapshot,atol=0,rtol=0)


@pytest.mark.parametrize('solid',['inside','outside'])
def test_query_support_pose_reverse_forward_and_interleaved_snapshot(solid):
    state,config,scheme=fixtures.fixture(solid);old=fixtures.legacy(scheme)
    x,h=state.positions.clone(),state.supports.clone();rb=scheme.rigidBodies[0]
    center,angle=rb.centerOfMass.clone(),rb.orientation.clone()
    pattern=torch.sin(torch.arange(len(h),device=DEVICE,dtype=DTYPE)+.3)
    direction=x.new_tensor([.03,-.02,.01,.02,-.01,.03])
    def evaluate(control,sc):
        state.positions=x+control[:2];state.supports=h*(1+control[2]*pattern)
        rb.centerOfMass=center+control[3:5];rb.orientation=angle+control[5]
        return packed(moments(state,config,sc))
    control=x.new_zeros(6,requires_grad=True)
    value=evaluate(control,scheme);load=torch.sin(torch.arange(value.numel(),device=DEVICE,dtype=DTYPE)*.13)
    evaluate(control.detach()+.01*direction,scheme)
    reverse=torch.autograd.grad(value,control,load)[0]
    expected=evaluate(control,old);old_reverse=torch.autograd.grad(expected,control,load)[0]
    torch.testing.assert_close(value,expected,atol=TOL,rtol=TOL)
    torch.testing.assert_close(reverse,old_reverse,atol=4*TOL,rtol=4*TOL)
    with torch.autograd.forward_ad.dual_level():
        dual=torch.autograd.forward_ad.make_dual(control,direction)
        primal,tangent=torch.autograd.forward_ad.unpack_dual(evaluate(dual,scheme))
    torch.testing.assert_close(primal,value,atol=0,rtol=0)
    torch.testing.assert_close((reverse*direction).sum(),(load*tangent).sum(),atol=TOL,rtol=TOL)
    if DTYPE==torch.float64:
        with torch.no_grad():finite=(evaluate(control+2e-5*direction,old)-evaluate(control-2e-5*direction,old))/4e-5
        torch.testing.assert_close(tangent,finite,atol=3e-7,rtol=3e-6)
    with pytest.raises(NotImplementedError,match='first-order'):
        torch.autograd.grad(evaluate(control,scheme).sum(),control,create_graph=True)


def test_moment_budget_geometry_version_and_retained_scopes(monkeypatch):
    state,config,scheme=fixtures.fixture();state.positions.requires_grad_()
    value=packed(moments(state,config,scheme))
    with torch.no_grad():scheme.boundaryProvider.bodies[0].reps[0].hi.add_(.01)
    with pytest.raises(RuntimeError,match='modified by an inplace operation'):
        torch.autograd.grad(value.sum(),state.positions)
    with monkeypatch.context() as m:
        m.setattr(module,'MAX_BYTES',1)
        with pytest.raises(ValueError,match='budget'):moments(state,config,scheme)
    rb=scheme.rigidBodies[0];rb.dynamic=True
    class ReachedScene(Exception):pass
    monkeypatch.setattr(scheme.boundaryProvider,'aggregate',lambda *a,**k:(_ for _ in ()).throw(ReachedScene()))
    with pytest.raises(ReachedScene):moments(state,config,scheme)


@pytest.mark.parametrize('pressure',['hydrostatic','normal'])
def test_delta_stage_selected_moments_and_physical_scaling(pressure):
    from warpSPH.configurations.region import BCType
    from warpSPH.modules.analyticBoundary.wallTerms import evaluateWall
    state,config,scheme=fixtures.fixture()
    scheme.rigidBodies[0].kind=BCType.freeSlip
    scheme.fluid=NS(restDensity=3.)
    scheme.analyticWallPressure=pressure
    scheme._analyticSupport=.35
    old=fixtures.legacy(scheme)
    gravity=state.positions.new_tensor([.3,-2.])
    for packing,density in ((.37,3.),(1.6,7.)):
        scheme.analyticWallMass=old.analyticWallMass=packing
        scheme.fluid.restDensity=density
        actual=evaluateWall(scheme.boundaryProvider,state,config,scheme,gravity)
        expected=evaluateWall(old.boundaryProvider,state,config,old,gravity)
        assert actual.agg._fluxbridgeW
        for name in ('lam','G','A'):
            torch.testing.assert_close(getattr(actual,name),getattr(expected,name),atol=TOL,rtol=TOL)
        torch.testing.assert_close(actual.G,packing*actual.agg.out['G'],atol=0,rtol=0)


@pytest.mark.parametrize('pressure',['hydrostatic','normal'])
def test_actual_fixed_shape_trajectory_products(pressure,monkeypatch,tmp_path,*,two_boxes=False,surface_geometry=False):
    from test_nativeAnalyticWallAD import trajectory
    original=module.wallIntegrals
    seen=[]
    def observed(*a,**k):
        out=original(*a,**k)
        if out is not None:
            seen.append(1)
            if two_boxes:assert len(a[0]._fluxbridgeDensity.steps)==2 and out.out['lam'][1].abs().sum()>0
            if surface_geometry:
                from warpSPHBoundaries.scene import SurfaceRep
                assert type(a[0].bodies[1].reps[0]) is SurfaceRep and out.out['lam'].dtype==torch.float64
        return out
    monkeypatch.setattr(module,'wallIntegrals',observed)
    base={}
    def execute(control):return trajectory(control,boxes=True,pressure=pressure,base=base,shapeControls=False,twoBoxes=two_boxes,surfaceGeometry=surface_geometry)
    control=torch.tensor([0.,0.,.013,0.,0.,0.],device=DEVICE,dtype=DTYPE,requires_grad=True)
    direction=control.new_tensor([.03,-.02,.01,.02,.01,0.])
    if two_boxes:
        control=torch.cat((control.detach(),control.new_zeros(3))).requires_grad_()
        direction=torch.cat((direction,direction.new_tensor([.02,-.01,.013])))
    value=execute(control)
    assert seen
    load=torch.cos(torch.arange(value.numel(),device=DEVICE,dtype=DTYPE)*.31)
    reverse=torch.autograd.grad(value,control,load)[0]
    with torch.autograd.forward_ad.dual_level():
        primal,tangent=torch.autograd.forward_ad.unpack_dual(execute(torch.autograd.forward_ad.make_dual(control,direction)))
    torch.testing.assert_close(primal,value,atol=0,rtol=0)
    single=DTYPE==torch.float32
    torch.testing.assert_close((reverse.double()*direction.double()).sum(),(load.double()*tangent.double()).sum(),rtol=4e-5 if single else 3e-9,atol=4e-6 if single else 3e-10)
    reference=None
    if single and pressure=='normal':
        # Preserve the existing normal-pressure qualification policy: direct
        # FP32 differences do not resolve this fixture's unchanged error budget.
        source=tmp_path/'fixed-shape-input.pt';target=tmp_path/'fixed-shape-output.pt'
        torch.save(dict(base=base,control=control.detach().cpu(),direction=direction.cpu(),shapeControls=False,twoBoxes=two_boxes,surfaceGeometry=surface_geometry),source)
        env=os.environ|dict(warpSPHCore_PRECISION='float64',BOUNDARIES_TEST_PRECISION='float64',
            WARPSPH_TEST_DEVICE='cpu',WARPSPHCORE_NATIVE_BUILD='cpu',WARPSPHBOUNDARIES_NATIVE_BUILD='cpu')
        if 'WARPSPH_TEST_FP64_REFERENCE_EXTENSIONS' in env:
            env['TORCH_EXTENSIONS_DIR']=env['WARPSPH_TEST_FP64_REFERENCE_EXTENSIONS']
        subprocess.run([sys.executable,'-I',str(Path(sys.modules[trajectory.__module__].__file__).resolve()),str(source),str(target)],env=env,check=True,timeout=600)
        reference=torch.load(target,weights_only=True,map_location=DEVICE)['difference']
    eps=1e-2 if single else 1e-4
    selected=[*range(5),*range(6,len(control))]
    for index in (*selected,-1):
        d=direction if index==-1 else direction.diag()[index]
        with torch.autograd.forward_ad.dual_level():
            product=torch.autograd.forward_ad.unpack_dual(execute(torch.autograd.forward_ad.make_dual(control,d))).tangent
        if reference is None:
            with torch.no_grad():difference=(execute(control+eps*d)-execute(control-eps*d))/(2*eps)
        else:difference=reference[index]
        torch.testing.assert_close(product.double(),difference.double(),rtol=4e-3 if single else 3e-7,atol=4e-5 if single else 3e-9)
