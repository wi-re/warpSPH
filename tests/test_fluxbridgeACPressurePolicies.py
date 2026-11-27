"""Actual surface-aware pair selectors, independent wall and fluid references."""
import math
import pytest
import torch
from test_fluxbridgeACSPH import fixture
from warpSPH.enumTypes import PressureForceScheme
from warpSPH.modules.analyticBoundary.fluxbridgeDevice import resolveFluxBridgeWall
from warpSPH.modules.artificialCompressible.residual import spatialResidual
from warpSPHBoundaries.validation.acsph import area_moments
from warpSPHBoundaries.validation.execution import ResidentExecution


def pair_weight(term,pi,pj,rhoi,rhoj,mask):
    if term==PressureForceScheme.conservative:return pj-pi
    if term==PressureForceScheme.nonConservative:return pj+pi
    if term==PressureForceScheme.Antuono:return pj+pi if pi>=0 or mask==1 else pj-pi
    if term==PressureForceScheme.i:return pi
    if term==PressureForceScheme.j:return pj
    if term==PressureForceScheme.symmetric:return (pj/rhoj**2+pi/rhoi**2)*rhoj
    raise AssertionError(term)


def pressure_oracle(st,sc,term):
    x=st.positions.cpu().double();p=st.pressures.cpu().double();rho=st.densities.cpu().double()
    mass=st.masses.cpu().double();h=st.supports.cpu().double();mask=st.surfaceIndicators.cpu()
    g=sc.gravityConfig;gravity=torch.tensor(g.direction,dtype=torch.float64)*(g.magnitude if g.active else 0)
    lo,hi=[a.cpu().tolist() for a in sc.fluxbridgeDomain]
    wall=[];fluid=[]
    for i in range(len(x)):
        # The continued wall pressure is affine. Integrate its constant and
        # linear parts independently, using polar area moments, not Green edges.
        M=torch.tensor(area_moments(x[i].tolist(),float(h[i]),lo,hi),dtype=torch.float64)
        base=pair_weight(term,p[i],p[i],rho[i],sc.fluid.restDensity,int(mask[i]))
        slope=(pair_weight(term,p[i],p[i]+1,rho[i],sc.fluid.restDensity,int(mask[i]))-base)
        wall.append(-sc.analyticWallMass/rho[i]*(base*M[:2]+slope*sc.fluid.restDensity*(M[2:6].reshape(2,2).T@gravity)))
        force=torch.zeros(2,dtype=torch.float64)
        for j in range(len(x)):
            d=x[i]-x[j];r=float(d.norm());q=r/float(h[i])
            if r==0 or q>=1:continue
            grad=-140/(math.pi*float(h[i])**3)*q*(1-q)**3*d/r
            force-=mass[j]/rho[j]/rho[i]*pair_weight(term,p[i],p[j],rho[i],rho[j],int(mask[i]))*grad
        fluid.append(force)
    return torch.stack(wall),torch.stack(fluid)


@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('mask_dtype',[torch.int32,torch.bool])
def test_six_pressure_selectors_variable_density_masks_updates_and_storage(device,mask_dtype):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from warpSPHCore.type_config import get_torch_precision
    from warpSPHCore import buildVerletList,SupportScheme
    precision='float32' if get_torch_precision()==torch.float32 else 'float64'
    st,cfg,sc,_,k1,k2,D,_=fixture(device,precision)
    st.surfaceIndicators=torch.tensor([0,1,1,0,1,0,1],dtype=mask_dtype,device=device)
    st.densities.copy_(torch.linspace(1.7,3.1,7,dtype=st.positions.dtype,device=device))
    sc.gravityConfig.active=True;sc.gravityConfig.direction=[-.3,-.7];sc.gravityConfig.magnitude=1.2
    st.velocities.zero_();nu=torch.zeros_like(D);zero=torch.zeros_like(st.velocities)
    adj=buildVerletList(st,cfg.domain,supportMode=SupportScheme.SuperSymmetric)
    wall=resolveFluxBridgeWall(st,cfg,sc,acsph_momentum=True)
    pointer=wall.outputs['ac_momentum'].ptr;pair_pointer=wall.batch.pairs.ptr
    budget=1e-5 if precision=='float32' else 1e-10
    errors=[];term_errors={t.name:0. for t in PressureForceScheme}
    for phase in range(2):
        components={}
        for term in PressureForceScheme:
            sc.pressureForceTerm=term
            wall=resolveFluxBridgeWall(st,cfg,sc,acsph_momentum=True)
            expected_wall,expected_fluid=pressure_oracle(st,sc,term)
            wall.momentum(st,nu,zero,zero,zero)
            with ResidentExecution(device,precision=precision,allocations=True):
                got_wall=wall.momentum(st,nu,zero,zero,zero).clone()
            spatialResidual(st,cfg,sc,adj,k1,k2,D,zero,nu)
            with ResidentExecution(device,precision=precision,allocations=True):
                rate,got=spatialResidual(st,cfg,sc,adj,k1,k2,D,zero,nu)
            for actual,expected in ((got_wall,expected_wall),(got,expected_wall+expected_fluid)):
                error=float(((actual.cpu().double()-expected).abs()/(1+expected.abs())).max())
                errors.append(error);term_errors[term.name]=max(term_errors[term.name],error)
                assert error<budget,(phase,term,error)
            components[term]=got.clone()
            assert wall.outputs['ac_momentum'].ptr==pointer and wall.batch.pairs.ptr==pair_pointer
            assert wall.batch.values.shape==(7,9) and wall.batch.work_storage.capacity==0
        torch.testing.assert_close(components[PressureForceScheme.i]+components[PressureForceScheme.j],
            components[PressureForceScheme.nonConservative],rtol=budget,atol=budget)
        st.pressures.mul_(-.7);st.surfaceIndicators.logical_not_();st.densities.mul_(1.1)
        st.positions.add_(st.positions.new_tensor([.01,-.012]))
    print({'precision':precision,'device':device,'max_scaled_error':max(errors),'term_errors':term_errors})
    wall.batch.check()


@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('ramp',[0.,.5,1.])
def test_contact_face_bounce_and_no_penetration_corner_laws(device,ramp):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from warpSPHCore.type_config import get_torch_precision
    from warpSPH.modules.artificialCompressible.wallClosure import makeWallBounce,bounceVelocities
    precision='float32' if get_torch_precision()==torch.float32 else 'float64'
    st,cfg,sc,*_=fixture(device,precision)
    st.positions.copy_(st.positions.new_tensor([[.01,.012],[.01,.012],[1.,.018],[.02,1.],[1.99,1.99],[-.01,.01],[1.,1.]]))
    st.velocities.copy_(st.velocities.new_tensor([[-.3,.4],[.3,-.4],[.2,-.6],[-.4,.1],[.3,.4],[-.2,-.3],[.2,.1]]))
    wall=resolveFluxBridgeWall(st,cfg,sc,acsph_momentum=True)
    sc.acParams.wallBounceBack=True;sc.acParams.wallBounceRamp=ramp;sc.acParams.wallBounceDistance=.25
    bounce=makeWallBounce(st,None,cfg,sc.acParams,sc)
    def reference(is_bounce):
        x=st.positions.cpu().double();v=st.velocities.cpu().double();out=v.clone() if is_bounce else torch.zeros_like(v)
        for i in range(len(x)):
            for d,n in ((x[i,1],[0.,1.]),(2-x[i,0],[-1.,0.]),(2-x[i,1],[0.,-1.]),(x[i,0],[1.,0.])):
                normal=torch.tensor(n,dtype=torch.float64);vn=float(v[i]@normal);factor=0.
                if is_bounce:
                    if abs(float(d))<.25*cfg.dx:
                        factor=2.
                        if ramp:
                            t=min(1.,max(0.,(abs(float(d))-(1-ramp)*.25*cfg.dx)/(ramp*.25*cfg.dx)))
                            factor*=1-t**3*(10-15*t+6*t*t)
                elif d<.25*cfg.dx and d<float(st.supports[i]):
                    factor=3-4*min(1.,max(.25,.5+float(d)/cfg.dx))
                if vn<0:out[i]-=factor*vn*normal
        return out
    for phase in range(2):
        expected_bounce,expected_impulse=reference(True),reference(False)
        bounceVelocities(bounce,st.positions,st.velocities);wall.impulse(st,cfg.dx)
        with ResidentExecution(device,precision=precision):
            actual_bounce=bounceVelocities(bounce,st.positions,st.velocities)
        with ResidentExecution(device,precision=precision,allocations=True):
            actual_impulse=wall.impulse(st,cfg.dx)
        for actual,expected in ((actual_bounce,expected_bounce),(actual_impulse,expected_impulse)):
            assert ((actual.cpu().double()-expected).abs()/(1+expected.abs())).max()<(1e-5 if precision=='float32' else 1e-10)
        st.positions.add_(st.positions.new_tensor([.001,-.002]));st.velocities.neg_()
    assert not hasattr(wall,'contact_views')  # face law retains no contact pack
    assert wall.batch.work_storage.capacity==0


@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('mode',['off','contact','vicinity','fluid'])
def test_contact_projection_and_isolation_account_for_solid_support(device,mode):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from types import SimpleNamespace as NS
    from warpSPHCore import buildVerletList,SupportScheme
    from warpSPHCore.type_config import get_torch_precision
    from warpSPH.modules.artificialCompressible.wallClosure import contactMasks,projectPressure
    precision='float32' if get_torch_precision()==torch.float32 else 'float64'
    st,cfg,sc,*_=fixture(device,precision)
    sc.acParams.cavitationProjection=mode;sc.acParams.isolatedZeroPressure=True
    adj=buildVerletList(st,cfg.domain,supportMode=SupportScheme.SuperSymmetric)
    surface=NS(dilated=torch.tensor([1,0,0,0,0,1,0],device=device,dtype=torch.bool))
    masks=contactMasks(st,cfg,sc,adj,surface)
    wall=sc._fluxbridgeWall
    with ResidentExecution(device,precision=precision):
        masks=contactMasks(st,cfg,sc,adj,surface);actual=projectPressure(masks,st.pressures)
    x=st.positions.cpu().double();h=st.supports.cpu().double()
    covered=torch.stack((x[:,0],x[:,1],2-x[:,0],2-x[:,1]),1).min(1).values<h
    neighbors=(torch.cdist(x,x)>0)&(torch.cdist(x,x)<h[:,None])
    isolated=~neighbors.any(1)&~covered
    cavity=None if mode=='off' else covered if mode=='contact' else surface.dilated.cpu()|isolated if mode=='vicinity' else torch.ones(len(x),dtype=torch.bool)
    expected=st.pressures.cpu().clone()
    if cavity is not None:expected[cavity]=expected[cavity].clamp_min(0)
    expected[isolated]=0
    assert torch.equal(masks.isolated.cpu(),isolated)
    if cavity is not None:assert torch.equal(masks.cavity.cpu(),cavity)
    assert torch.equal(actual.cpu(),expected)
    assert wall.batch.values.shape==(7,2) and wall.batch.work_storage.capacity==0


@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('bc',['freeSlip','noSlip'])
def test_pressure_selectors_and_contact_policies_complete_pseudo_time_steps(device,bc):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    import importlib
    from dataclasses import replace
    from unittest.mock import patch
    from warpSPHCore.type_config import get_torch_precision
    from warpSPH.cases import importAll
    from warpSPH.runner import getCase,run
    from warpSPH.runner.caseSpec import CaseSpec
    importAll();case=getCase('dambreak');base=case.configureScheme
    precision='float32' if get_torch_precision()==torch.float32 else 'float64'
    module=importlib.import_module('warpSPH.schemes.incompressible.artificialCompressible');solve=module.solveDualTime
    # Selector coverage is separate from policy coverage. Every row executes
    # complete converged pseudo-time solves; no fixed iteration shortcut.
    rows=[(t,'off',False,None,0.,False,'off') for t in PressureForceScheme if t not in (PressureForceScheme.i,PressureForceScheme.conservative)]
    if bc=='freeSlip':
        rows += [(PressureForceScheme.nonConservative,m,True,None,0.,False,'off') for m in ('contact','vicinity','fluid')]
        rows += [(PressureForceScheme.nonConservative,'off',False,t,r,False,'off') for t in ('position','stage','both') for r in (0.,.5)]
        rows += [(PressureForceScheme.nonConservative,'off',False,None,0.,True,'off')]
        rows += [(PressureForceScheme.nonConservative,'off',False,None,0.,False,m) for m in ('zero','lambda')]
    for term,mode,isolated,target,ramp,nopen,edge in rows:
        solves=[]
        def measured(*args,**kwargs):
            result=solve(*args,**kwargs);solves.append((result.iterations,result.epsilonV));return result
        def configure(ctx):
            base(ctx);sc=ctx.schemeConfig
            sc.pressureForceTerm=term;sc.fluxbridgeWallBC=bc;sc.noPenetrationShift=nopen
            sc.acParams.maxPseudoIterations=400;sc.acParams.cavitationProjection=mode;sc.acParams.isolatedZeroPressure=isolated
            sc.acParams.wallPressureEdgeRelax=edge
            sc.acParams.wallBounceBack=target is not None;sc.acParams.wallBounceTarget=target or 'position';sc.acParams.wallBounceRamp=ramp
        current=replace(case,configureScheme=configure)
        spec=CaseSpec(caseName=case.name,scheme='artificialCompressible',params={**case.params,
            'wallRepresentation':'fluxbridge','shifting':False,'calibratedLattice':False,
            'acBounceBack':False,'acLowCostAlign':False,'acAuthors':False,'acAuthorsOff':'d5','wallBC':bc})
        spec=spec.merged(**case.defaults).merged(nx=24,nSteps=3,dt=.0005,adaptiveDt=False,precision=precision,device=device,
            integrationScheme='forwardEuler',cudaGraph=False,execution='eager',plot=False,store=False,progress=False,video=False,show=False,quiet=True)
        torch.set_num_threads(1)
        with patch.object(module,'solveDualTime',measured):result=run(current,spec)
        assert result.nSteps==3 and not result.diverged,(term,mode,target,ramp,nopen)
        assert len(solves)==3 and max(e for _,e in solves)<=-6,(term,mode,target,ramp,nopen,solves)
        assert all(i<400 for i,_ in solves)
        st=result.state.state
        assert torch.isfinite(st.pressures).all() and torch.isfinite(st.velocities).all()
        assert result.ctx.schemeConfig._fluxbridgeWall.batch.work_storage.capacity==0
        print({'device':device,'precision':precision,'selector':term.name,'bc':bc,'projection':mode,
               'bounce':target,'ramp':ramp,'noPenetration':nopen,'edge_relax':edge,'solves':solves})



def face_gradients(q,h,hi=(2.,2.)):
    import mpmath as mp
    with mp.workdps(45):
        result=[];H=mp.mpf(h);q=[mp.mpf(v) for v in q]
        for axis,plane,sign in ((1,0.,-1),(0,hi[0],1),(1,hi[1],1),(0,0.,-1)):
            d=abs(q[axis]-plane);value=mp.mpf(0)
            if d<H:
                other=1-axis;r=mp.sqrt(H*H-d*d);lo=max(mp.mpf(0),q[other]-r);upper=min(mp.mpf(hi[other]),q[other]+r)
                if upper>lo:
                    def W(s):
                        z=mp.sqrt(d*d+(s-q[other])**2)/H
                        return 7/(mp.pi*H*H)*(1-z)**4*(1+4*z)
                    cuts=[lo]+([q[other]] if lo<q[other]<upper else [])+[upper]
                    value=sign*mp.quad(W,cuts)
            v=[0.,0.];v[axis]=float(value);result.append(v)
        return torch.tensor(result,dtype=torch.float64)


@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('narrow',[False,True])
def test_unilateral_affine_wall_force_and_matched_pressure_coupling(device,narrow):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from warpSPHCore import buildVerletList,SupportScheme
    from warpSPHCore.type_config import get_torch_precision
    from warpSPHBoundaries.validation.acsph import positive_pressure_moments
    precision='float32' if get_torch_precision()==torch.float32 else 'float64'
    st,cfg,sc,div,k1,k2,D,_=fixture(device,precision)
    sc.acParams.cavitationProjection='wall';sc.gravityConfig.active=True;sc.gravityConfig.direction=[.8,-1.3];sc.gravityConfig.magnitude=.7
    st.velocities.copy_(st.velocities.new_tensor([[-.3,.4],[.3,-.4],[.2,-.6],[-.4,.1],[.3,.4],[-.2,-.3],[.2,.1]]))
    hi=(.3,2.) if narrow else (2.,2.)
    if narrow:
        sc.fluxbridgeDomain[1][0]=.3;st.positions[:,0]=.15
    st.surfaceIndicators=torch.zeros(7,dtype=torch.int32,device=device)
    adj=buildVerletList(st,cfg.domain,supportMode=SupportScheme.SuperSymmetric)
    nu=torch.zeros_like(D);zero=torch.zeros_like(st.velocities)
    wall=resolveFluxBridgeWall(st,cfg,sc,acsph_momentum=True)
    assert wall.batch.work_storage.capacity==0 and wall.batch.values.shape==(7,9)
    expected_wall,fluid=pressure_oracle(st,sc,PressureForceScheme.nonConservative)
    expected=[];expected_rate=[]
    for i in range(7):
        q=st.positions[i].cpu().double().tolist();h=float(st.supports[i]);pi=float(st.pressures[i]);rho=float(st.densities[i])
        faces=face_gradients(q,h,hi);G=faces.sum(0)
        gradient=[sc.fluid.restDensity*c*sc.gravityConfig.magnitude for c in sc.gravityConfig.direction]
        moments=torch.tensor(positive_pressure_moments(q,h,pi,gradient,hi=hi),dtype=torch.float64)
        refined=torch.tensor(positive_pressure_moments(q,h,pi,gradient,hi=hi,order=256),dtype=torch.float64)
        assert ((moments-refined).abs()/(1+refined.abs())).max()<1e-12
        clipped,fine=moments[:2],refined[:2]
        assert ((clipped-fine).abs()/(1+fine.abs())).max()<1e-12
        expected.append(-sc.analyticWallMass/rho*(max(pi,0)*G+clipped))
        coupling=(G if pi>0 else torch.zeros_like(G))+refined[2:]
        rate=rho*sc.analyticWallMass*torch.dot(coupling,st.velocities[i].cpu().double())
        expected_rate.append(float(k1[i])*(rate-rho*float(div[i]))+float(k2[i])*float(D[i]))
    wall.momentum(st,nu,zero,zero,zero)
    with ResidentExecution(device,precision=precision,allocations=True):
        force=wall.momentum(st,nu,zero,zero,zero)
    budget=1e-5 if precision=='float32' else 1e-10
    assert ((force.cpu().double()-torch.stack(expected)).abs()/(1+torch.stack(expected).abs())).max()<budget
    from warpSPH.modules.artificialCompressible.residual import pressureEvolution
    pressureEvolution(st,cfg,sc,adj,k1,k2,D,divergence=div)
    with ResidentExecution(device,precision=precision,allocations=True):
        rate=pressureEvolution(st,cfg,sc,adj,k1,k2,D,divergence=div)
    expected_rate=torch.tensor(expected_rate,dtype=torch.float64)
    assert ((rate.cpu().double()-expected_rate).abs()/(1+expected_rate.abs())).max()<budget
    # Both consumers use the analytic force susceptibility. Fluid pressure
    # stays signed; the continuity equation must use that same active region.
    spatialResidual(st,cfg,sc,adj,k1,k2,D,zero,nu,unilateralWall=True)
    with ResidentExecution(device,precision=precision,allocations=True):
        rate,force=spatialResidual(st,cfg,sc,adj,k1,k2,D,zero,nu,unilateralWall=True)
    expected=fluid+torch.stack(expected)
    assert ((force.cpu().double()-expected).abs()/(1+expected.abs())).max()<budget
    # Independently assemble the real fluid divergence and replace the
    # supplied diagnostic divergence in the standalone reference above.
    X=st.positions.cpu().double();V=st.velocities.cpu().double()
    R=st.densities.cpu().double();H=st.supports.cpu().double();mass=st.masses.cpu().double()
    fluid_div=torch.zeros(7,dtype=torch.float64)
    for i in range(7):
        for j in range(7):
            delta=X[i]-X[j];radius=float(delta.norm());q=radius/float(H[i])
            if radius==0 or q>=1:continue
            grad=-140/(math.pi*float(H[i])**3)*q*(1-q)**3*delta/radius
            fluid_div[i]+=mass[j]/R[j]*torch.dot(V[j]-V[i],grad)
    combined_rate=expected_rate+k1.cpu().double()*R*(div.cpu().double()-fluid_div)
    assert ((rate.cpu().double()-combined_rate).abs()/(1+combined_rate.abs())).max()<budget
    wall.batch.check()


@pytest.mark.parametrize('term',[PressureForceScheme.i,PressureForceScheme.conservative])
def test_failed_standalone_selectors_reject_before_device_preparation(term):
    from warpSPH.configurations import ArtificialCompressibleSPHConfig
    from warpSPH.modules.artificialCompressible.fluxbridgeStep import validate
    sc=ArtificialCompressibleSPHConfig();sc.pressureForceTerm=term
    with pytest.raises(NotImplementedError,match='standalone pressure model'):validate(sc)


@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('mode',['zero','lambda'])
def test_contact_trace_relaxation_matches_physical_shepard_and_area_oracles(device,mode):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from warpSPHCore import buildVerletList,SupportScheme
    from warpSPHCore.type_config import get_torch_precision
    from warpSPHBoundaries.validation.acsph import positive_pressure_gradient
    precision='float32' if get_torch_precision()==torch.float32 else 'float64'
    st,cfg,sc,_,k1,k2,D,_=fixture(device,precision)
    sc.acParams.wallPressureEdgeRelax=mode;sc.gravityConfig.active=True
    sc.gravityConfig.direction=[.8,-1.3];sc.gravityConfig.magnitude=.7
    st.velocities.zero_();st.densities.copy_(torch.linspace(1.7,3.1,7,dtype=st.positions.dtype,device=device))
    st.surfaceIndicators=torch.zeros(7,dtype=torch.int32,device=device)
    st.acWallRawEdge=torch.tensor([0,1,1,0,1,0,0],dtype=torch.bool,device=device)
    st.acWallLambdas=st.pressures.new_tensor([.05,.1,.25,.5,.8,1.1,1.])
    adj=buildVerletList(st,cfg.domain,supportMode=SupportScheme.SuperSymmetric)
    wall=resolveFluxBridgeWall(st,cfg,sc,acsph_momentum=True)
    pointer=wall.outputs['ac_momentum'].ptr
    nu=torch.zeros_like(D);zero=torch.zeros_like(st.velocities)
    budget=1e-5 if precision=='float32' else 1e-10
    for phase in range(2):
        x=st.positions.cpu().double();h=st.supports.cpu().double();rho=st.densities.cpu().double();p=st.pressures.cpu().double()
        mass=st.masses.cpu().double();raw=st.acWallRawEdge.cpu();lam=st.acWallLambdas.cpu().double()
        factors=[];expected=[]
        for i in range(7):
            points=[torch.tensor([x[i,0],0.],dtype=torch.float64),torch.tensor([2.,x[i,1]],dtype=torch.float64),torch.tensor([x[i,0],2.],dtype=torch.float64),torch.tensor([0.,x[i,1]],dtype=torch.float64)]
            contact=min(points,key=lambda point:float((point-x[i]).square().sum()))
            den=0.;num=0.;near=False
            for j in range(7):
                r=float((contact-x[j]).norm());z=r/float(h[i])
                w=mass[j]/rho[j]*7/(math.pi*float(h[i])**2)*max(1-z,0)**4*(1+4*z)
                if w>0:den+=w;num+=w*max(0,2*float(lam[j])-1);near=near or bool(raw[j])
            factor=1. if not near else 0. if mode=='zero' else float(num/max(den,1e-12))
            factors.append(factor)
            G=face_gradients(x[i].tolist(),float(h[i])).sum(0)
            M=torch.tensor(area_moments(x[i].tolist(),float(h[i])),dtype=torch.float64)
            a=torch.tensor(sc.gravityConfig.direction,dtype=torch.float64)*sc.gravityConfig.magnitude*sc.fluid.restDensity
            continuation=p[i]*G+M[2:6].reshape(2,2).T@a
            positive=torch.tensor(positive_pressure_gradient(x[i].tolist(),float(h[i]),float(p[i]),a.tolist()),dtype=torch.float64)
            expected.append(-sc.analyticWallMass/rho[i]*(p[i]*G+factor*continuation+(1-factor)*positive))
        factors=st.pressures.new_tensor(factors)
        # The standalone force consumes an explicitly supplied physical factor;
        # the real residual must independently obtain it from Core's hash.
        wall.momentum(st,nu,zero,zero,zero,edge_factor=factors)
        with ResidentExecution(device,precision=precision,allocations=True):
            got=wall.momentum(st,nu,zero,zero,zero,edge_factor=factors).clone()
        expected=torch.stack(expected)
        assert ((got.cpu().double()-expected).abs()/(1+expected.abs())).max()<budget
        _,fluid=pressure_oracle(st,sc,PressureForceScheme.nonConservative)
        spatialResidual(st,cfg,sc,adj,k1,k2,D,zero,nu)
        with ResidentExecution(device,precision=precision,allocations=True):
            _,got=spatialResidual(st,cfg,sc,adj,k1,k2,D,zero,nu)
        expected+=fluid
        assert ((got.cpu().double()-expected).abs()/(1+expected.abs())).max()<budget
        assert wall.outputs['ac_momentum'].ptr==pointer and wall.batch.values.shape==(7,9)
        assert wall.batch.work_storage.capacity==0 and not hasattr(wall,'contact_views')
        st.acWallRawEdge.logical_not_();st.acWallLambdas.add_(.07)
    wall.batch.check()


def test_wall_only_impact_iteration_rejects_both_local_source_controls():
    from warpSPH.configurations import ArtificialCompressibleSPHConfig
    from warpSPH.modules.artificialCompressible.fluxbridgeStep import validate
    sc=ArtificialCompressibleSPHConfig();sc.acParams.cavitationProjection='wall'
    for implicit in (False,True):
        sc.acParams.wallPressureImplicit=implicit
        with pytest.raises(NotImplementedError,match='qualified wall-only impact iteration'):validate(sc)
        assert sc.acParams.cavitationProjection=='wall'


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_unilateral_zero_gravity_work_identity_and_zero_pressure_active_set(device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from warpSPHCore.type_config import get_torch_precision
    from warpSPH.modules.artificialCompressible.residual import pressureEvolution
    precision='float32' if get_torch_precision()==torch.float32 else 'float64'
    st,cfg,sc,div,k1,k2,D,_=fixture(device,precision)
    sc.acParams.cavitationProjection='wall';sc.gravityConfig.active=False
    st.pressures.copy_(st.pressures.new_tensor([-.2,0.,.3,-.4,.5,0.,.8]))
    one=torch.ones_like(D);zero=torch.zeros_like(D);zeroV=torch.zeros_like(st.velocities)
    wall=resolveFluxBridgeWall(st,cfg,sc,acsph_momentum=True)
    force=wall.momentum(st,zero,zeroV,zeroV,zeroV).clone()
    rate=pressureEvolution(st,cfg,sc,None,one,zero,zero,divergence=zero).clone()
    work=(st.velocities*force).sum(1)+st.pressures*rate/st.densities.square()
    budget=1e-5 if precision=='float32' else 1e-10
    assert float(work.abs().max())<budget
    assert bool((rate[st.pressures<=0]==0).all())
    pointer=wall.outputs['pressure_rate'].ptr
    st.pressures.neg_()
    pressureEvolution(st,cfg,sc,None,one,zero,zero,divergence=zero)
    with ResidentExecution(device,precision=precision,allocations=True):
        rate=pressureEvolution(st,cfg,sc,None,one,zero,zero,divergence=zero)
    assert bool((rate[st.pressures<=0]==0).all())
    assert wall.outputs['pressure_rate'].ptr==pointer and wall.batch.work_storage.capacity==0


@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('gravity',[False,True])
def test_wall_pressure_implicit_switch_uses_independent_moments_and_reuses_outputs(device,gravity):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from warpSPHCore import buildVerletList,SupportScheme
    from warpSPHCore.type_config import get_torch_precision
    from warpSPH.modules.artificialCompressible.wp_residual import residentSpatialResidual
    from warpSPHBoundaries.validation.acsph import pressure_chord_curvature,positive_pressure_moments
    precision='float32' if get_torch_precision()==torch.float32 else 'float64'
    st,cfg,sc,_,k1,k2,D,_=fixture(device,precision)
    sc.acParams.cavitationProjection='wall';sc.gravityConfig.active=gravity
    sc.gravityConfig.direction=[.8,-1.3];sc.gravityConfig.magnitude=.7
    st.surfaceIndicators=torch.zeros(7,dtype=torch.int32,device=device)
    # Measured beta^2 of the real nx24 dam-release failure, not an artificial
    # stiffness scale. The pseudo-stage coefficient is its actual RK value.
    k1.fill_(348957.73130903393);theta=.00005/1.15
    adj=buildVerletList(st,cfg.domain,supportMode=SupportScheme.SuperSymmetric)
    zero=torch.zeros_like(D);body=torch.zeros_like(st.velocities)
    budget=1e-5 if precision=='float32' else 1e-10
    worst=0.
    for phase in range(2):
        if phase:st.pressures.neg_()
        raw,force0=residentSpatialResidual(st,cfg,sc,adj,zero,k1,k2,D,body)
        raw=raw.clone();force0=force0.clone();wall=sc._fluxbridgeWall
        gradient=[sc.fluid.restDensity*c*(sc.gravityConfig.magnitude if gravity else 0) for c in sc.gravityConfig.direction]
        curves=torch.tensor([pressure_chord_curvature(q.tolist(),float(h),float(p),gradient)
            for q,h,p in zip(st.positions.cpu().double(),st.supports.cpu().double(),st.pressures.cpu().double())],dtype=torch.float64)
        diagonal=k1.cpu().double()*st.densities.cpu().double()*sc.analyticWallMass*(st.velocities.cpu().double()*curves).sum(1)
        # A genuinely different RK base pressure checks the stage-base term.
        base=st.pressures if phase==0 else -st.pressures
        G=torch.tensor([area_moments(q.tolist(),float(h))[:2]
            for q,h in zip(st.positions.cpu().double(),st.supports.cpu().double())],dtype=torch.float64)
        jump=(1 if gravity else 2)*k1.cpu().double()*st.densities.cpu().double()*sc.analyticWallMass*(st.velocities.cpu().double()*G).sum(1)
        residentSpatialResidual(st,cfg,sc,adj,zero,k1,k2,D,body,pressure_step=theta,pressure_base=base)
        ptr=wall.outputs['pressure_rate'].ptr
        with ResidentExecution(device,precision=precision,allocations=True):
            rate,force=residentSpatialResidual(st,cfg,sc,adj,zero,k1,k2,D,body,pressure_step=theta,pressure_base=base)
        # Check the defining implicit graph, rather than repeating the runtime
        # branch formula. At zero pressure H may take any value in [0,1].
        r=rate.cpu().double();p0=base.cpu().double();ps=st.pressures.cpu().double()
        endpoint=p0+theta*r
        stage_smooth=raw.cpu().double()-jump*(ps>0)
        zero_smooth=stage_smooth.clone()
        if gravity:
            delta=torch.tensor([[
                positive_pressure_moments(q.tolist(),float(h),0.,gradient)[j]
                -positive_pressure_moments(q.tolist(),float(h),float(p),gradient)[j]
                for j in (2,3)] for q,h,p in zip(st.positions.cpu().double(),st.supports.cpu().double(),ps)],dtype=torch.float64)
            zero_smooth+=k1.cpu().double()*st.densities.cpu().double()*sc.analyticWallMass*(st.velocities.cpu().double()*delta).sum(1)
        old_zero=stage_smooth-diagonal.clamp_max(0)*ps
        at_zero_rate=-p0/theta
        old_low=torch.minimum(old_zero,old_zero+jump);old_high=torch.maximum(old_zero,old_zero+jump)
        low=torch.minimum(zero_smooth,zero_smooth+jump);high=torch.maximum(zero_smooth,zero_smooth+jump)
        reanchor=(jump<0)&(old_low<=at_zero_rate)&(at_zero_rate<=old_high)&((at_zero_rate<low)|(at_zero_rate>high))
        secant=torch.where(ps!=0,(stage_smooth-zero_smooth)/ps,torch.zeros_like(ps)).clamp_max(0)
        smooth=torch.where(reanchor,zero_smooth+secant*endpoint,
            stage_smooth+diagonal.clamp_max(0)*(endpoint-ps))
        distance=torch.where(endpoint>0,r-smooth-jump,r-smooth).abs()
        near_zero=endpoint.abs()<budget*(1+p0.abs())
        interval_distance=torch.maximum(low-r,r-high).clamp_min(0)
        distance=torch.where(near_zero,interval_distance,distance)
        error=float((distance/(1+r.abs()+smooth.abs()+jump.abs())).max());worst=max(worst,error)
        assert error<budget,(phase,error,endpoint)
        torch.testing.assert_close(force,force0,rtol=budget,atol=budget)
        assert wall.outputs['pressure_rate'].ptr==ptr and wall.batch.work_storage.capacity==0
        assert wall.batch.values.shape==(7,9)
    with pytest.raises(TypeError,match='static Python'):
        residentSpatialResidual(st,cfg,sc,adj,zero,k1,k2,D,body,pressure_step=st.pressures[0])
    with pytest.raises(ValueError,match='positive pressure_step'):
        residentSpatialResidual(st,cfg,sc,adj,zero,k1,k2,D,body,pressure_base=st.pressures)
    with pytest.raises((ValueError,TypeError)):
        residentSpatialResidual(st,cfg,sc,adj,zero,k1,k2,D,body,pressure_step=theta,pressure_base=st.pressures[:-1])
    print({'device':device,'precision':precision,'implicit_graph_max_scaled_residual':worst})


def test_wall_pressure_implicit_configuration_roundtrip_and_static_guard():
    from warpSPH.configurations.artificialCompressible import ArtificialCompressibilityParams,_acParamsToDict,_dictToAcParams
    for enabled in (False,True):
        p=ArtificialCompressibilityParams(wallPressureImplicit=enabled)
        assert _dictToAcParams(_acParamsToDict(p)).wallPressureImplicit is enabled
    assert _dictToAcParams({}).wallPressureImplicit is True
    p=ArtificialCompressibilityParams();p.wallPressureImplicit=torch.tensor(True)
    with pytest.raises(TypeError,match='Python bool'):p.validate()


def test_wall_pressure_implicit_loader_does_not_coerce_device_values():
    from warpSPH.configurations.artificialCompressible import _dictToAcParams
    p=_dictToAcParams({'wallPressureImplicit':torch.tensor(True)})
    with pytest.raises(TypeError,match='Python bool'):p.validate()


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_zero_pressure_candidate_uses_its_own_active_region(device):
    """The measured -8.80 midpoint must not invent a zero-pressure fixed point."""
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from warpSPHCore import buildVerletList,SupportScheme
    from warpSPHCore.type_config import get_torch_precision
    from warpSPH.modules.artificialCompressible.wp_residual import residentSpatialResidual
    precision='float32' if get_torch_precision()==torch.float32 else 'float64'
    st,cfg,sc,_,k1,k2,D,_=fixture(device,precision)
    st.positions[:,0]=torch.linspace(.5,1.5,7,dtype=st.positions.dtype,device=device)
    st.positions[:,1]=.08
    st.velocities.zero_();st.velocities[:,1]=1.
    st.pressures.fill_(-8.802255630493164)
    st.surfaceIndicators=torch.zeros(7,dtype=torch.int32,device=device)
    sc.acParams.cavitationProjection='wall';sc.gravityConfig.active=True
    sc.gravityConfig.direction=[0.,-1.];sc.gravityConfig.magnitude=1.
    k1.fill_(348957.8125);k2.fill_(1.)
    base=torch.zeros_like(D);zero=torch.zeros_like(D);body=torch.zeros_like(st.velocities)
    theta=.0001/1.3
    adj=buildVerletList(st,cfg.domain,supportMode=SupportScheme.SuperSymmetric)
    G=torch.tensor([area_moments(q.tolist(),float(h))[:2]
        for q,h in zip(st.positions.cpu().double(),st.supports.cpu().double())],dtype=torch.float64)
    jump=k1.cpu().double()*st.densities.cpu().double()*sc.analyticWallMass*(st.velocities.cpu().double()*G).sum(1)
    assert bool((jump<0).all())
    D.copy_((-.5*jump).to(dtype=D.dtype,device=device))
    budget=1e-5 if precision=='float32' else 1e-10
    for phase in range(2):
        # At p_stage the continued pressure is fully inactive. At the zero
        # candidate it is positive on the entire bottom-wall overlap, so its
        # exact susceptibility is G. The fluid divergence is zero here.
        assert bool((st.pressures < -st.supports*sc.fluid.restDensity).all())
        _,force0=residentSpatialResidual(st,cfg,sc,adj,zero,k1,k2,D,body);force0=force0.clone()
        residentSpatialResidual(st,cfg,sc,adj,zero,k1,k2,D,body,pressure_step=theta,pressure_base=base)
        wall=sc._fluxbridgeWall;pointer=wall.outputs['pressure_rate'].ptr
        with ResidentExecution(device,precision=precision,allocations=True):
            rate,force=residentSpatialResidual(st,cfg,sc,adj,zero,k1,k2,D,body,pressure_step=theta,pressure_base=base)
        smooth0=D.cpu().double()+jump
        assert bool((smooth0<0).all())  # neither endpoint of the zero interval contains rate=0
        secant=-jump/st.pressures.cpu().double()
        expected=smooth0/(1-theta*secant)
        error=float(((rate.cpu().double()-expected).abs()/(1+expected.abs())).max())
        assert error<budget,(phase,error)
        assert bool((rate<0).all())
        torch.testing.assert_close(force,force0,rtol=budget,atol=budget)
        assert wall.outputs['pressure_rate'].ptr==pointer and wall.batch.work_storage.capacity==0
        assert wall.batch.values.shape==(7,9)
        st.pressures.mul_(.5)
    print({'device':device,'precision':precision,'zero_candidate_scaled_error':error})
