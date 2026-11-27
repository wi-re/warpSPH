"""Independent distributed field/material/RHS references; no runtime imports.

Reference integration runs on the host, on exact saved typed inputs. Repeated
relative geometries share validation results only. This cache is not production
profile preparation. Original masses and the prescribed varying gravity remain.
"""
import argparse,json,sys
from functools import lru_cache
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parents[2]/'tests/fluxbridge'))
from chain_reference import boundary_oracle,tensile_oracle
np.polynomial.legendre.leggauss=lru_cache(None)(np.polynomial.legendre.leggauss)
boundary_oracle=lru_cache(None)(boundary_oracle)
@lru_cache(None)
def tensile_reference(vertices,h,power,order):
    return tensile_oracle(np.asarray(vertices).reshape(3,2),np.zeros(2),h,power,order)


def scaled(a,b):return float(np.max(abs(a-b)/(1+abs(b)),initial=0))


def distributed_center(data):
    # The first vertex of each eight-triangle patch is its authored translation.
    origins = data['vertices'].reshape(-1, 8, 3, 2)[:, 0, 0]
    return origins.astype(float).mean(axis=0).astype(origins.dtype)


def torque_diagnostic(data, outputs, op, truth, budget):
    """Offline moment of the returned particle values for the one-body fixture."""
    if op not in ('delta_sph_rhs', 'pressure_loads', 'viscosity_loads'):
        return None
    lever = data['positions'][:, :2].astype(np.longdouble) - distributed_center(data)
    force = outputs['arr_0'].astype(np.longdouble)
    if op == 'delta_sph_rhs':
        # This fixture supplies zero fluid-only acceleration in chain_fixtures.
        force *= data['Mass'][:, None]
        pressure = np.longdouble(outputs['arr_3'][0, 2])
        viscosity = np.longdouble(outputs['arr_5'][0, 2])
        applied = pressure + viscosity
        components = dict(pressure_torque=float(pressure), viscous_torque=float(viscosity),
                          analytic_pressure_torque_error=scaled(pressure,truth[3][0,2]),
                          analytic_viscous_torque_error=scaled(viscosity,truth[5][0,2]))
        quantity = 'combined_acceleration'
    else:
        applied = np.longdouble(outputs['arr_2'][0, 2])
        components = dict(analytic_torque_error=scaled(applied,truth[2][0,2]))
        quantity = 'returned_particle_force'
    # Reaction on the body has the opposite sign of force on the fluid.
    moment = np.sum(lever[:, 1] * force[:, 0] - lever[:, 0] * force[:, 1])
    error = float(abs(applied - moment) / (1 + abs(moment)))
    return dict(particle_quantity=quantity, applied_torque=float(applied),
                particle_reaction_torque=float(moment), scaled_error=error,
                within_budget=error <= budget, **components)


def reference(data,kernel,precision,op,order):
    cast=lambda x:np.asarray(x,dtype=precision).astype(float)
    q=data['positions'][:,:2].astype(float);n=len(q);cells=n//4
    v=data['vertices'].astype(float).reshape(cells,8,3,2);h=float(data['supports'][0]);center=distributed_center(data)
    relative=(v[:,None]-q.reshape(cells,4,1,1,2)).reshape(-1,6)
    unique,inverse=np.unique(relative,axis=0,return_inverse=True)
    power={'w2':4,'w4':6,'w6':8}[kernel]
    z=np.array([boundary_oracle(tuple(x),(0.,0.),h,power,order) for x in unique])[inverse].reshape(n,8,15)
    m=data['Mass'].astype(float);u=data['Velocity'].astype(float);ub=data['Ub'].astype(float)
    pack=float(cast(.87));mu=float(cast(.03));P=float(cast(.1));lever=q-center
    def loads(pair):
        f=pair.sum(1);R=pair.reshape(cells,4,8,2).sum(1).reshape(cells*8,2)
        B=np.r_[f.sum(0),np.sum(lever[:,0]*f[:,1]-lever[:,1]*f[:,0])][None]
        return -f,R,B
    if op in ('resistance_loads','material_response_body'):
        D=cast([[2.,.1],[.1,1.5]]);Du=np.einsum('ij,qj->qi',D,u)
        pair=m[:,None,None]*z[:,:,0,None]*Du[:,None,:]
        force,R,_=loads(pair);power=np.einsum('qi,qei->q',u,pair)
        if op=='resistance_loads':return [force,R,power]
        A=z[:,:,0].sum(1)[:,None,None]*D;dt=float(cast(.1));B=np.linalg.inv(np.eye(2)+dt*A);y=np.einsum('qij,qj->qi',B,u)
        return [force,R,power,np.array([power.sum()]),y,B,R.sum(0)[None]]
    if op=='tensile_shift':
        radial,norm={4:([1,4,0,0],7/np.pi),6:([1,6,35/3,0],9/np.pi),8:([1,8,25,32],78/(7*np.pi))}[power]
        r0=np.sqrt(m/float(cast(1.2)))/(float(cast({4:1.897367,6:2.171239,8:2.41523}[power]))*h)
        W0=norm/h**2*(1-r0)**power*np.polynomial.polynomial.polyval(r0,radial)
        t=np.array([tensile_reference(tuple(x),h,power,order) for x in unique])[inverse].reshape(n,8,2)
        value=z[:,:,1:3].sum(1)+float(cast(.2))*t.sum(1)/W0[:,None]**4
        return [.25*pack*float(cast(1.2))*value]
    vr=(2*m*mu*pack)[:,None,None]*z[:,:,14,None]*u[:,None,:]
    vf,vR,vB=loads(vr)
    if op=='viscosity_loads':return [vf,vR,vB]
    H=np.tile(cast([.1,-.7]),(n,1))
    if op=='delta_sph_rhs':H=cast(np.resize([[.1,-.5],[.3,-.6],[0.,-.7]],(n,2)))-cast([.2,.1])
    G=pack*z[:,:,1:3].sum(1);A=pack*np.einsum('qa,qeaj->qj',H,z[:,:,8:12].reshape(n,8,2,2))
    ratio=np.einsum('qi,qi->q',A,G)/np.maximum(np.einsum('qi,qi->q',G,G),(1e-5*pack/h)**2)
    factor=2*P-np.where(ratio<0,np.minimum(ratio+P,0),0)
    pr=m[:,None,None]*pack*(factor[:,None,None]*z[:,:,1:3]+np.einsum('qa,qeaj->qej',H,z[:,:,8:12].reshape(n,8,2,2)))
    pf,pR,pB=loads(pr)
    if op=='pressure_loads':return [pf,pR,pB]
    rate=2*pack*np.einsum('qi,qi->q',u,z[:,:,1:3].sum(1))
    return [(pf+vf)/m[:,None],rate,pR,pB,vR,vB]


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--precisions',default='float32,float64');a=p.parse_args();records=[]
    wanted=set(a.precisions.split(','));families={'resistance_loads','material_response_body','pressure_loads','viscosity_loads','delta_sph_rhs','tensile_shift'}
    for path in sorted([*a.root.glob('direct-cpu-distributed-*.json'),*a.root.glob('direct-cuda-distributed-*.json')]):
        for row in json.loads(path.read_text()):
            op=row['operator'];precision=row['precision']
            if precision not in wanted or op not in families:continue
            cells=row['queries']//4;dev=row['device'].split(':')[0];kernel=row['kernel']
            with np.load(a.root/'inputs'/f'distributed-{precision}-{cells}.npz') as f:data={k:f[k] for k in f.files}
            truth=reference(data,kernel,precision,op,192)
            coarse=reference(data,kernel,precision,op,128)
            key=f'direct-{dev}-distributed-{kernel}-{precision}-{cells}-{op}'
            budget=row['accuracy_budget']
            with np.load(a.root/'outputs'/(key+'.npz')) as f:
                errors=[scaled(f[f'arr_{j}'],t) for j,t in enumerate(truth)]
                torque=torque_diagnostic(data,f,op,truth,budget)
            uncertainty=[scaled(c,t) for c,t in zip(coarse,truth)]
            record=dict(key=key,device=row['device'],precision=precision,kernel=kernel,operator=op,queries=row['queries'],errors=errors,oracle_refinement=uncertainty,budget=budget,passed=max(errors)<=budget and max(uncertainty)<=budget/4)
            if torque is not None:
                record['torque_diagnostic']=torque
                print(key,torque['particle_quantity'],'torque error',torque['scaled_error'],flush=True)
            records.append(record);print(key,'errors',errors,'refinement',uncertainty,flush=True)
            (a.root/'distributed-independent-accuracy.json').write_text(json.dumps(records,indent=2)+'\n')
    print('checked',len(records),'failures',sum(not r['passed'] for r in records),flush=True)
    if any(not r['passed'] for r in records):raise SystemExit(1)
if __name__=='__main__':main()
