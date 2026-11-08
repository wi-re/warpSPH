"""Native IISPH pressure maps, wall/contact terms and independent linear diagonal."""
from dataclasses import replace
import math,os
import pytest,torch
import warpSPHCore as sph
from test_nativeCRKOperators import fixture
from warpSPH.modules.iisph.wp_gradientSum import computeIISPHGradientSumWarp as gradient_sum
from warpSPH.modules.iisph.wp_wallGradient import computeIISPHWallGradientWarp as wall_gradient
from warpSPH.modules.iisph.wp_densityRate import computeIISPHDensityRateWarp as density_rate
from warpSPH.modules.iisph.wp_pressureAcceleration import computeIISPHPressureAccelerationWarp as pressure_force
from warpSPH.modules.iisph.wp_pressureDiagonal import computeIISPHPressureDiagonalWarp as pressure_diagonal
from warpSPH.modules.iisph.wp_contactPressureDiagonal import computeIISPHContactPressureDiagonalWarp as contact_diagonal
from warpSPH.modules.iisph.wp_sampledGravity import computeIISPHSampledGravityWarp as sampled_gravity

DEVICE=os.environ.get('WARPSPH_TEST_DEVICE','cpu');DTYPE=sph.get_torch_precision()


def prepare(dim,dtype=DTYPE,widths=None):
    ctx,e=fixture(dim,dtype,equal=True,widths=widths);q=ctx.query;q.kinds[4:]=1
    # Deliberately nonzero wall, contact, pressure and gravity channels.
    e=dict(restVolumes=q.masses/q.densities,densityRatio=q.densities,
        wallGradient=e['queryVelocities'],gradientSum=e['queryVelocities']*.7,
        contactPressure=e['queryPressures']*.1,normalizedPressure=e['queryPressures'],
        contactPoints=(q.positions+.03).contiguous(),denominator=1+q.densities,
        field=e['queryVelocities']*2,gravity=e['queryVelocities']*.3)
    e['denominator'][2]=0
    return ctx,e


def calls(ctx,e):
    common=dict(queryParticles=ctx.query,operationProperties=ctx.properties,domain=ctx.domain,
        adjacency=ctx.adjacency,referenceParticles=ctx.reference)
    def call(fn,*names):return fn(**common,**{k:e[k] for k in names})
    return (call(gradient_sum,'restVolumes','wallGradient'),call(wall_gradient,'restVolumes'),
        call(density_rate,'restVolumes','wallGradient','field'),
        call(pressure_force,'restVolumes','densityRatio','gradientSum','wallGradient','contactPressure','normalizedPressure'),
        call(pressure_diagonal,'restVolumes','densityRatio','gradientSum'),
        call(contact_diagonal,'restVolumes','wallGradient','gradientSum','contactPoints','denominator'),
        call(sampled_gravity,'restVolumes','contactPoints','gravity'))


@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('kernel',[sph.KernelFunctions.Wendland2,sph.KernelFunctions.Wendland4,sph.KernelFunctions.B7])
def test_full_pressure_family_warp_parity(monkeypatch,dim,kernel):
    ctx,e=prepare(dim);ctx=replace(ctx,properties=replace(ctx.properties,kernel=kernel))
    ctx.adjacency.numNeighbors[1]=0
    out=[]
    for backend in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',backend);out.append(calls(ctx,e))
    for a,b in zip(*out):torch.testing.assert_close(a,b,rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11)
    for value in out[1][2:]:assert value[4:].count_nonzero()==0


def w2_value(dx,h):
    dim=dx.shape[-1];p=3 if dim==1 else 4;C=(1.25,7/math.pi,21/(2*math.pi))[dim-1]
    z=dx.norm(dim=-1)/h;return C*(1-z).clamp_min(0)**p*(1+p*z)/h**dim


@pytest.mark.parametrize('dim',[1,2,3])
def test_independent_dense_wall_contact_and_pressure_equations(monkeypatch,dim):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native');ctx,e=prepare(dim);q=ctx.query;n=len(q.supports)
    dx=q.positions[:,None]-q.positions[None];dx=torch.remainder(dx+.5,1)-.5;r=dx.norm(dim=-1);h=q.supports
    power=3 if dim==1 else 4;C=(1.25,7/math.pi,21/(2*math.pi))[dim-1]
    def grad(h):return (-C*power*(power+1)*(1-r/h).clamp_min(0)**(power-1)/h**(dim+2))[...,None]*dx
    g=.5*(grad(h[:,None])+grad(h[None,:]));V=e['restVolumes'];fluid=q.kinds==0;wall=q.kinds==1
    weight=V[None,:]*fluid[None,:];W=e['wallGradient'];G=e['gradientSum'];P=e['normalizedPressure'];ratio=e['densityRatio'];F=e['field']
    expected_G=(weight[...,None]*g).sum(1)+W
    expected_W=(V[None,:,None]*wall[None,:,None]*g).sum(1)
    expected_C=(weight*((F[:,None]-F[None])*g).sum(-1)).sum(1)+(F*W).sum(1)
    expected_force=-G*P[:,None]/ratio[:,None]**2-W*e['contactPressure'][:,None]-(weight[...,None]*(P/ratio**2)[None,:,None]*g).sum(1)
    expected_diag=-(G.square().sum(1)+V*(weight*g.square().sum(-1)).sum(1))/ratio**2
    cx=q.positions[:,None]-e['contactPoints'][None];cx=torch.remainder(cx+.5,1)-.5
    cw=w2_value(cx,h[None,:]);den=e['denominator'];interp=V[:,None]*cw/den.clamp_min(1e-30)[None,:]
    interp=torch.where(den[None,:]>0,interp,0)
    expected_contact=(weight*interp*(g*W[None]).sum(-1)).sum(1)-interp.diagonal()*(G*W).sum(1)
    offset=q.positions[None]-e['contactPoints'][:,None];offset=torch.remainder(offset+.5,1)-.5
    expected_gravity=-(V[None,:,None]*wall[None,:,None]*(e['gravity'][:,None]*offset).sum(-1)[...,None]*g).sum(1)
    expected=(expected_G,expected_W,expected_C,expected_force,expected_diag,expected_contact,expected_gravity)
    for k,(a,b) in enumerate(zip(calls(ctx,e),expected)):
        if k>=2:b[~fluid]=0
        torch.testing.assert_close(a,b,rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11)


@pytest.mark.parametrize('widths',[(torch.int32,torch.int32),(torch.int32,torch.int64),(torch.int64,torch.int32),(torch.int64,torch.int64)])
def test_independent_csr_widths_unused_prefix_and_derivative_guard(monkeypatch,widths):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native');ctx,e=prepare(2,torch.float64,widths)
    expected=calls(ctx,e);adj=ctx.adjacency
    adj.paddedJ=torch.cat((adj.paddedJ.new_full((5,),-1),adj.paddedJ));adj.edgeOffsets+=5
    for a,b in zip(calls(ctx,e),expected):torch.testing.assert_close(a,b,rtol=0,atol=0)
    ctx.query.positions.requires_grad_()
    total=sum(value.sum() for value in calls(ctx,e));gradient=torch.autograd.grad(total,ctx.query.positions)[0]
    assert torch.isfinite(gradient).all() and gradient.abs().max()>0


@pytest.mark.parametrize('chunks',[1,2,4])
def test_owned_projection_maps_preserve_global_field_roles(monkeypatch,chunks):
    from warpSPHCore.radiusSearch import buildChunkedVerletList,RowChunkPolicy
    from warpSPHCore.radiusSearch.native import radiusSearch
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native');ctx,e=prepare(2)
    ctx=replace(ctx,adjacency=radiusSearch(ctx.query,ctx.domain,mode=sph.SupportScheme.SuperSymmetric,backend='native'))
    expected=calls(ctx,e)
    adj=buildChunkedVerletList(ctx.query,ctx.domain,policy=RowChunkPolicy(edgeBudget=65536,maxRows=math.ceil(7/chunks)),verletScale=1.,supportMode=sph.SupportScheme.SuperSymmetric,storeI=False)
    for a,b in zip(calls(replace(ctx,adjacency=adj),e),expected):torch.testing.assert_close(a,b,rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11)


def test_diagonal_is_the_diagonal_of_the_completed_linear_operator(monkeypatch):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native');ctx,e=prepare(2);n=len(ctx.query.supports)
    e['wallGradient']=calls(ctx,e)[1];e['gradientSum']=calls(ctx,e)[0];e['contactPressure'].zero_()
    diagonal=calls(ctx,e)[4];columns=[]
    for i in range(n):
        pressure=e['normalizedPressure'].new_zeros(n);pressure[i]=1
        basis=dict(e,normalizedPressure=pressure)
        force=calls(ctx,basis)[3];columns.append(calls(ctx,dict(e,field=force))[2])
    dense=torch.stack(columns,1)
    torch.testing.assert_close(diagonal,dense.diagonal(),rtol=3e-5 if DTYPE==torch.float32 else 3e-11,atol=3e-5 if DTYPE==torch.float32 else 3e-11)
