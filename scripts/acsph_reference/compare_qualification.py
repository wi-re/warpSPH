#!/usr/bin/env python3
"""Compare explicit original-IC series at their independent physical clocks."""
from pathlib import Path
import argparse,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read(paths):
    rows={}
    for path in paths:
        for line in Path(path).read_text().splitlines():
            row=json.loads(line)
            if row.get('pseudoIterations',0)>0:rows[row['t']]=row
    return sorted(rows.values(),key=lambda r:r['t'])


def interval(rows,field,end):
    # Original IC has zero velocity/KE and no fluid support at right-wall probes.
    time=np.r_[0.,[r['t'] for r in rows]]
    values=np.asarray([r[field] for r in rows],dtype=float)
    values=np.concatenate((np.zeros_like(values[:1]),values),axis=0)
    assert time[-1]>=end
    end_value=np.asarray([np.interp(end,time,values[:,j]) for j in range(values.shape[1])]) if values.ndim==2 else np.interp(end,time,values)
    mask=time<end
    return np.r_[time[mask],end],np.concatenate((values[mask],np.expand_dims(end_value,0)),axis=0)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--config',type=Path,required=True);ap.add_argument('--out-stem',type=Path,required=True);a=ap.parse_args()
    config=json.loads(a.config.read_text());end=config.get('endTime',2.);series=[];table=[];stem=a.out_stem.resolve();stem.parent.mkdir(parents=True,exist_ok=True)
    def output(suffix):return stem.with_name(stem.name+suffix)
    for item in config['series']:
        rows=read(item['progress']);assert rows[-1]['t']>=end,item['name']
        summary=json.loads(Path(item['summary']).read_text());series.append((item['name'],rows))
        t,v=interval(rows,'pressureProbes',end);probes=[]
        for j,height in enumerate((.003,.015,.030,.080)):
            peak=max(rows,key=lambda r:r['pressureProbes'][j])
            lo,hi=v[:-1,j],v[1:,j];width=np.diff(t);denom=np.abs(lo)+np.abs(hi)
            crossing=np.divide(lo*lo+hi*hi,denom,out=np.zeros_like(lo),where=denom>0)
            absolute_integral=float((.5*width*np.where(lo*hi<0,crossing,denom)).sum())
            square_integral=float((width*(lo*lo+lo*hi+hi*hi)/3).sum())
            minimum=min(rows,key=lambda r:r['pressureProbes'][j])
            probes.append(dict(heightM=height,maximumPa=peak['pressureProbes'][j],maximumTime=peak['t'],minimumPa=minimum['pressureProbes'][j],minimumTime=minimum['t'],signedIntegralPaS=float(np.trapezoid(v[:,j],t)),absoluteIntegralPaS=absolute_integral,rmsPa=float(np.sqrt(square_integral/end))))
        table.append(dict(name=item['name'],endpoint=summary['endpoint'],steps=summary['steps'],extrema=summary.get('extrema'),performance=summary['performance'],pressureProbes=probes,keIntegralDifferencePercent=summary.get('kineticEnergyIntegralDifferencePercent'),endpointComparison=summary.get('endpointComparison'),maximumPenetrationM=summary['endpointFields']['maximumPenetrationM'],caps=len(summary.get('caps',[])),maxIterationsAfterStartup=summary.get('maxIterationsAfterStartup')))
    base=table[0]['pressureProbes']
    for item in table:
        for j,probe in enumerate(item['pressureProbes']):
            for field in ('signedIntegralPaS','absoluteIntegralPaS','rmsPa'):probe[field+'DifferencePercent']=100*(probe[field]/base[j][field]-1)
    colors=['#222222',*plt.get_cmap('tab10').colors]
    fig,axes=plt.subplots(3,1,figsize=(11,9),sharex=True,layout='constrained')
    for i,(name,rows) in enumerate(series):
        t=[r['t'] for r in rows];color=colors[i%len(colors)];lw=1.1 if i==0 else .8
        axes[0].plot(t,[r['maxVelocity'] for r in rows],label=name,c=color,lw=lw,alpha=.8)
        axes[1].plot(t,np.asarray([r['maxPressure'] for r in rows])/1e6,c=color,lw=lw,alpha=.8)
        axes[2].plot(t,[r['kineticEnergy'] for r in rows],c=color,lw=lw,alpha=.8)
    for ax in axes:ax.grid(alpha=.2);ax.set_xlim(0,end)
    for ax,label in zip(axes,['Maximum speed [m/s]','Maximum pressure [MPa]','Kinetic energy [J]']):ax.set_ylabel(label)
    axes[-1].set_xlabel('Physical time [s]');axes[0].legend(loc='upper left',ncol=2,fontsize=8)
    fig.suptitle('Original-IC FP32: independent adaptive clocks\nRetained flags; finite completion does not establish accuracy',fontsize=12)
    fig.savefig(output('.png'),dpi=160);fig.savefig(output('.pdf'));plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,7),sharex=True,layout='constrained')
    for i,(name,rows) in enumerate(series):
        t=[r['t'] for r in rows]
        for j,ax in enumerate(axes.flat):ax.plot(t,np.asarray([r['pressureProbes'][j] for r in rows])/1000,label=name,c=colors[i%len(colors)],lw=1. if i==0 else .7,alpha=.8)
    for j,ax in enumerate(axes.flat):
        ax.set_title(f'Right wall: y = {[3,15,30,80][j]} mm');ax.set_xlim(0,end);ax.set_ylabel('Weighted pressure [kPa]');ax.grid(alpha=.2)
    for ax in axes[-1]:ax.set_xlabel('Physical time [s]')
    axes[0,0].legend(loc='upper left',ncol=2,fontsize=7)
    fig.suptitle('Fluid-weighted pressure probes at x = 1.61 m, support 3 mm\nDry samples are zero; these are pressure proxies, not integrated wall traction',fontsize=11)
    fig.savefig(output('-probes.png'),dpi=160);fig.savefig(output('-probes.pdf'));plt.close(fig)
    report=dict(rows=table,endTime=end,note='Pressure probe signed/absolute/square integrals use exact piecewise-linear formulas at each trajectory own accepted times, cut exactly at the declared end; initial right-wall samples are dry/zero. Probes are normalized fluid kernel averages, not wall traction. Endpoint K+PE uses actual near-endpoint times. No accuracy or adoption verdict follows from lower extrema.')
    output('.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(series=len(table),out=str(output('.json')))),flush=True)

if __name__=='__main__':main()
