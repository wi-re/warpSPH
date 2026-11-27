"""Independent constant-field/material checks for every matched timing cell."""
import argparse,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parents[2]/'tests/fluxbridge'))
from chain_reference import boundary_oracle,cone_oracle,polar_area_oracle,tensile_oracle

def direction_oracle(v,q,h,direction):
    norm=np.linalg.norm(direction)
    if not norm:return 0.
    v=(v-q)/h;u=direction/norm;sign=np.sign(np.linalg.det((v[1:]-v[0]).T))
    cross=lambda a,b:a[0]*b[1]-a[1]*b[0]
    for axis in (u,-u):
        lo=0.;hi=1.
        for x,y in zip(v,np.roll(v,-1,axis=0)):
            edge=y-x;c=sign*cross(edge,x);slope=sign*cross(edge,axis)
            if slope>0:lo=max(lo,c/slope)
            elif slope<0:hi=min(hi,c/slope)
            elif c>0:hi=-1.
        if hi>=lo and hi>0:return 1.
    points=[x for x in v if x@x<=1. and x@x>0.]
    for x,y in zip(v,np.roll(v,-1,axis=0)):
        edge=y-x
        for t in np.roots([edge@edge,2*x@edge,x@x-1.]):
            if np.isreal(t) and 0<=float(t.real)<=1:points.append(x+float(t.real)*edge)
    return max((abs(x@u)/np.linalg.norm(x) for x in points),default=0.)


def fluid_expected(z,v,q,h,data,precision,kernel,op):
    cast=lambda x:np.asarray(x,dtype=precision).astype(float)
    pack=float(cast(.87));rho0=float(cast(1.2));rho=cast([1.1,.9,1.]);mu=cast([.03,.04,.01]);P=cast([-.05,.02,3.]);signs=cast([-1,1,1])
    owners=np.array([0,0,1]);centers=cast([[.4,.4],[-.4,.2]])
    u=data['Velocity'][:3].astype(float);m=data['Mass'][:3].astype(float);ub=data['Ub'].astype(float)
    repeat=len(data['positions'])//3;ids=np.arange(len(data['positions']))%3
    power={'w2':4,'w4':6,'w6':8}[kernel]
    G=z[:,:,1:3].sum(1);C=z[:,:,8:12].sum(1).reshape(3,2,2)
    if op=='density':return [(rho+rho0*pack*z[:,:,0].sum(1))[ids]]
    if op=='continuity':return [(2*rho*pack*np.einsum('qej,qej->q',u[:,None]-ub[None],z[:,:,1:3]))[ids]]
    if op in ('shift_raw','concentration_gradient','tensile_shift'):
        value=G.copy()
        if op=='tensile_shift':
            radial,norm={4:([1,4,0,0],7/np.pi),6:([1,6,35/3,0],9/np.pi),8:([1,8,25,32],78/(7*np.pi))}[power]
            scale=float(cast({4:1.897367,6:2.171239,8:2.41523}[power]))
            for i in range(3):
                r=np.sqrt(m[i]/rho0)/(scale*h[i]);W0=norm/h[i]**2*(1-r)**power*np.polynomial.polynomial.polyval(r,radial)
                value[i]+=float(cast(.2))*sum((tensile_oracle(t,q[i],h[i],power,160) for t in v),start=np.zeros(2))/W0**4
        value*=pack*rho0/rho[:,None]
        if op!='concentration_gradient':value*=.25
        return [value[ids]]
    if op=='renormalization':
        A=np.eye(2)[None]+pack*C
        return [np.linalg.pinv(A,hermitian=True)[ids],np.min(abs(np.linalg.eigvalsh(A)),axis=1)[ids]]
    if op in ('cover_axis','detector','sector_area_action'):
        if op=='sector_area_action':axes=np.ones((3,2))
        else:
            cone=np.array([sum((cone_oracle(t,x,r) for t in v),start=np.zeros(2)) for x,r in zip(q,h)])
            cover=np.full((3,2),float(cast(.2)))-float(cast(.8))*np.pi*h[:,None]**3/3*cone
            axes=cover/np.linalg.norm(cover,axis=1)[:,None]
        if op=='cover_axis':return [axes[ids]]
        area=np.array([sum(polar_area_oracle(t,x,r,axis,float(cast(.7))) for t in v) for x,r,axis in zip(q,h,axes)])
        if op=='sector_area_action':return [area[ids]]
        return [((float(cast(.2))+float(cast(.8))*area)<.5).astype(int)[ids]]
    if op in ('characteristic_velocity','direction_extreme_action'):
        result=np.zeros((2,3));body_velocity=cast([[.02,-.01],[.1,.04]])
        for b in range(2):
            for i in range(3):
                if op=='direction_extreme_action':direction=np.ones(2)
                else:
                    grad=z[i,owners==b,1:3].sum(0);norm=np.linalg.norm(grad);normal=grad/norm if norm else np.zeros(2)
                    relative=u[i]-body_velocity[b];tangent=relative-(relative@normal)*normal
                    direction=body_velocity[b]-tangent-u[i] if b==0 else -u[i]
                value=max(direction_oracle(t,q[i],h[i],direction) for t in v[owners==b])
                result[b,i]=value*(np.linalg.norm(direction) if op=='characteristic_velocity' else 1.)
        return [result.max(0)[ids]] if op=='characteristic_velocity' else [np.tile(result,(1,repeat))]
    if op in ('pressure_loads','viscosity_loads','delta_sph_rhs'):
        hydro=cast([[[-.3,-.7],[.2,-.9],[0,-1]],[[.4,-.2],[.6,-.1],[.1,-.8]]])
        if op=='delta_sph_rhs':hydro=cast([[.1,-.5],[.3,-.6],[0,-.7]])[None]-cast([[.2,.1],[-.1,.05]])[:,None]
        pressure=np.zeros((3,3,2));viscous=np.zeros_like(pressure)
        for i in range(3):
            for b in range(2):
                selected=owners==b;g=pack*z[i,selected,1:3].sum(0);A=pack*np.einsum('a,eaj->j',hydro[b,i],z[i,selected,8:12].reshape(-1,2,2))
                positive=max(P[i],0.);ratio=A@g/max(g@g,(1e-5*pack/h[i])**2);removed=min(ratio+positive,0.) if ratio<0. else 0.
                for e in np.flatnonzero(selected):
                    pressure[i,e]=m[i]*pack/rho[i]*((positive+signs[i]*P[i]-removed)*z[i,e,1:3]+hydro[b,i]@z[i,e,8:12].reshape(2,2))
                    relative=u[i]-ub[e]
                    if b==1:relative=np.array([relative[0],0.])
                    viscous[i,e]=2*m[i]*mu[i]*pack/rho[i]*z[i,e,14]*relative
        def physical(pair):
            force=-pair.sum(1);reactions=pair.sum(0);loads=np.zeros((2,3))
            for b in range(2):
                f=pair[:,owners==b].sum(1);lever=q-centers[b];loads[b,:2]=f.sum(0);loads[b,2]=np.sum(lever[:,0]*f[:,1]-lever[:,1]*f[:,0])
            return force[ids],reactions*repeat,loads*repeat
        if op=='pressure_loads':return list(physical(pressure))
        if op=='viscosity_loads':return list(physical(viscous))
        pf,pr,pb=physical(pressure);vf,vr,vb=physical(viscous)
        rate=2*rho*pack*np.einsum('qej,qej->q',u[:,None]-ub[None],z[:,:,1:3])
        return [(pf+vf)/m[ids,None],rate[ids],pr,pb,vr,vb]
    return None

def expected(data,kernel,precision,operator):
    v=data['vertices'].astype(float);q=data['positions'][:3,:2].astype(float);h=data['supports'][:3].astype(float)
    power={'w2':4,'w4':6,'w6':8}[kernel]
    z=np.array([[boundary_oracle(tuple(tri.ravel()),tuple(x),float(r),power,192) for tri in v] for x,r in zip(q,h)])
    coarse=np.array([[boundary_oracle(tuple(tri.ravel()),tuple(x),float(r),power,128) for tri in v] for x,r in zip(q,h)])
    refinement=float(np.max(abs(z-coarse)/(1+abs(z))))
    n=len(data['positions']);repeat=n//3;ids=np.arange(n)%3
    fields=data['Fields'].astype(float);mass=data['Mass'][:3].astype(float);u=data['Velocity'][:3].astype(float);ub=data['Ub'].astype(float)
    if operator in ('kernel_sum','kernel_sum_jet'):
        cols=[0] if operator=='kernel_sum' else list(range(6));return [z[:,:,cols].sum(1)[ids]],refinement
    if operator.startswith('interpolation'):
        cols={'interpolation':[0],'interpolation_gradient':[1,2],'interpolation_hessian':[3,4,5]}[operator]
        return [np.einsum('qer,ec->qrc',z[:,:,cols],fields)[ids]],refinement
    if operator in ('field_transpose','field_value_loads'):
        load=float(np.array(.3,dtype=precision));coefficient=(z[:,:,0]*mass[:,None]).sum(0)[:,None]*np.full((1,2),load)*repeat
        values=np.einsum('qe,ec->qc',z[:,:,0],fields)[ids,None,:]
        return ([values,coefficient] if operator=='field_value_loads' else [coefficient]),refinement
    if operator in ('resistance_loads','material_response_body'):
        D=np.array([[2.,.1],[.1,1.5]],dtype=precision).astype(float)
        slip=u[:,None,:]-ub[None,:,:]
        pairs=mass[:,None,None]*z[:,:,0,None]*np.einsum('ij,qej->qei',D,slip)
        force=-pairs.sum(1);reaction=pairs.sum(0)*repeat;power=np.einsum('qei,qei->q',slip,pairs)
        results=[force[ids],reaction,power[ids]]
        if operator=='material_response_body':
            A=z[:,:,0].sum(1)[:,None,None]*D
            f=np.einsum('qe,ij,ej->qi',z[:,:,0],D,ub)
            dt=float(np.array(.1,dtype=precision));B=np.linalg.inv(np.eye(2)+dt*A)
            y=np.einsum('qij,qj->qi',B,u+dt*f)
            results.extend([np.array([power.sum()*repeat]),y[ids],B[ids],reaction.sum(0)[None]])
        return results,refinement
    return fluid_expected(z,v,q,h,data,precision,kernel,operator),refinement

def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();rows=[]
    for path in sorted(a.root.glob('*-concentrated-w*.json')):
        for row in json.loads(path.read_text()):
            if row.get('rejected'):continue
            key=f"{row['variant']}-{row['device'].split(':')[0]}-concentrated-{row['kernel']}-{row['precision']}-{row['queries']}-{row['operator']}"
            inp=a.root/'inputs'/f"concentrated-{row['precision']}-{row['queries']}.npz"
            with np.load(inp) as source:data={k:source[k] for k in source.files}
            truth,refinement=expected(data,row['kernel'],row['precision'],row['operator'])
            if truth is None:continue
            with np.load(a.root/'outputs'/(key+'.npz')) as output:
                errors=[float(np.max(abs(output[f'arr_{j}']-value)/(1+abs(value)),initial=0)) for j,value in enumerate(truth)]
            budget=row['accuracy_budget'];record=dict(key=key,variant=row['variant'],device=row['device'],kernel=row['kernel'],precision=row['precision'],operator=row['operator'],queries=row['queries'],errors=errors,oracle_refinement=refinement,budget=budget,passed=max(errors,default=0)<=budget and refinement<=budget/4)
            rows.append(record)
    (a.root/'matched-independent-accuracy.json').write_text(json.dumps(rows,indent=2)+'\n')
    print('checked',len(rows),'direct failures',sum(not r['passed'] for r in rows if r['variant']=='direct'),'control failures',sum(not r['passed'] for r in rows if r['variant']=='staged'))
    if any(not r['passed'] for r in rows if r['variant']=='direct'):raise SystemExit(1)
if __name__=='__main__':main()
