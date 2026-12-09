#!/usr/bin/env python
"""Paired current diagnostics for individual Class2 moorings."""
import argparse
from pathlib import Path
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch, Ellipse
import cartopy.crs as ccrs
import cartopy.feature as cf
from Plot_maps_CL2_surface import read, vector, position

BINS = np.array([0,.1,.2,.4,.6,1,np.inf])
COLORS = plt.cm.viridis(np.linspace(.15,.95,len(BINS)-1))
LABELS = ['0–0.1','0.1–0.2','0.2–0.4','0.4–0.6','0.6–1','≥1']
THETA = np.arange(16)*2*np.pi/16
WIDTH = 2*np.pi/16

def histogram(z, good):
    speed = abs(z[good])
    direction = np.mod(np.arctan2(z[good].real,z[good].imag)+WIDTH/2,2*np.pi)
    h = np.histogram2d(direction,speed,bins=[np.linspace(0,2*np.pi,17),BINS])[0]
    return 100*h/max(1,len(speed))

def polar(ax,title):
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)
    ax.set_xticks(np.arange(8)*np.pi/4)
    ax.set_xticklabels(['N','NE','E','SE','S','SW','W','NW'])
    ax.set_title(title,pad=20,fontweight='bold')

def rose(ax,h,title,limit):
    polar(ax,title)
    bottom=np.zeros(16)
    for j,c in enumerate(COLORS):
        ax.bar(THETA,h[:,j],width=WIDTH*.92,bottom=bottom,color=c)
        bottom+=h[:,j]
    ax.set_ylim(0,limit)
    ax.set_rlabel_position(67.5)

def hodograph(ax,z,title,limit,color):
    ax.scatter(z.real,z.imag,s=8,alpha=.25,color=color)
    mean=z.mean()
    ax.quiver(0,0,mean.real,mean.imag,angles='xy',scale_units='xy',scale=1,color='black',width=.008)
    cov=np.cov(np.stack([z.real,z.imag]),bias=True)
    eig,vec=np.linalg.eigh(cov)
    angle=np.degrees(np.arctan2(vec[1,1],vec[0,1]))
    ax.add_patch(Ellipse((mean.real,mean.imag),2*np.sqrt(max(0,eig[1])),2*np.sqrt(max(0,eig[0])),angle=angle,fill=False,color='black',lw=1.5))
    ax.set(xlim=(-limit,limit),ylim=(-limit,limit),xlabel='Eastward U (m/s)',ylabel='Northward V (m/s)',title=title,aspect='equal')
    ax.axhline(0,color='.7');ax.axvline(0,color='.7');ax.grid(alpha=.2)

def figures(a,r,station,args,pos):
    o=a.observation_u.to_numpy()+1j*a.observation_v.to_numpy()
    m=a.model_u.to_numpy()+1j*a.model_v.to_numpy()
    good=(abs(o)>=args.min_speed)&(abs(m)>=args.min_speed)
    ho,hm=histogram(o,good),histogram(m,good)
    limit=max(5,5*np.ceil(max(ho.sum(1).max(),hm.sum(1).max())/5))
    fig=plt.figure(figsize=(19,13))
    gs=fig.add_gridspec(3,3,height_ratios=[1,1,.48],left=.06,right=.96,top=.89,bottom=.06,hspace=.55,wspace=.35)
    rose(fig.add_subplot(gs[0,0],projection='polar'),ho,'Observation rose (%)',limit)
    rose(fig.add_subplot(gs[0,1],projection='polar'),hm,'Model rose (%)',limit)
    ax=fig.add_subplot(gs[0,2],projection='polar')
    polar(ax,'Model − observation (percentage points)')
    diff=hm.sum(1)-ho.sum(1)
    ax.bar(THETA,abs(diff),width=WIDTH*.92,color=np.where(diff>=0,'#b2182b','#2166ac'))
    ax.set_ylim(0,max(5,5*np.ceil(abs(diff).max()/5)))
    ax.legend(handles=[Patch(color='#b2182b',label='Overrepresented'),Patch(color='#2166ac',label='Underrepresented')],loc='upper center',bbox_to_anchor=(.5,-.13),ncol=2,fontsize=9)
    lim=max(.05,1.05*max(abs(o).max(),abs(m).max()))
    hodograph(fig.add_subplot(gs[1,0]),o,'Observation U/V distribution',lim,'#2166ac')
    hodograph(fig.add_subplot(gs[1,1]),m,'Model U/V distribution',lim,'#b2182b')
    ax=fig.add_subplot(gs[1,2])
    ax.scatter(abs(o),abs(m),s=9,alpha=.35)
    ax.plot([0,lim],[0,lim],'k--',lw=1)
    ax.set(xlim=(0,lim),ylim=(0,lim),aspect='equal',xlabel='Observed speed (m/s)',ylabel='Model speed (m/s)',title='Speed comparison')
    ax.grid(alpha=.2)
    ax=fig.add_subplot(gs[2,0],projection=ccrs.EckertIV())
    ax.set_global();ax.add_feature(cf.LAND,facecolor='#bdbdbd');ax.coastlines(lw=.5)
    ax.plot(pos['longitude'],pos['latitude'],'ro',ms=7,transform=ccrs.PlateCarree())
    ax.set_title(f"Mooring: {pos['latitude']:.2f}°, {pos['longitude']:.2f}°")
    ax=fig.add_subplot(gs[2,1:]);ax.axis('off')
    ax.text(0,.95,f"Paired vectors: {len(a)}   |   Direction pairs: {good.sum()}   |   Minimum speed: {args.min_speed:g} m/s",va='top',fontsize=12)
    ax.text(0,.65,f"Vector RMSD: {r['vector_rmsd']:.3f} m/s   |   Speed bias: {r['speed_bias']:+.3f} m/s   |   Direction MAE: {r['direction_mae']:.1f}°",va='top',fontsize=12)
    ax.text(0,.35,f"Complex correlation: {r['complex_corr']:.2f}   |   Rotation (CCW): {r['rotation_deg']:.1f}°   |   KE ratio: {r['ke_ratio']:.2f}",va='top',fontsize=12)
    fig.suptitle(f'{args.system} — {station} — {args.month}',fontsize=23,fontweight='bold')
    fig.legend(handles=[Patch(color=c,label=l) for c,l in zip(COLORS,LABELS)],loc='upper center',bbox_to_anchor=(.5,.945),ncol=6,title='Current speed (m/s); roses use common non-calm pairs')
    ts,axes=plt.subplots(4,1,figsize=(19,11),sharex=True)
    for ax,ov,mv,label in zip(axes[:3],[o.real,o.imag,abs(o)],[m.real,m.imag,abs(m)],['U (m/s)','V (m/s)','Speed (m/s)']):
        ax.plot(a.index,ov,label='Observation',color='#2166ac',lw=.9)
        ax.plot(a.index,mv,label='Model',color='#b2182b',lw=.9)
        ax.set_ylabel(label);ax.grid(alpha=.25)
    axes[0].legend()
    # Paired angular error, positive clockwise in compass convention.
    axes[3].scatter(a.index[good],np.angle(o[good]*np.conj(m[good]),deg=True),s=8)
    axes[3].set(ylabel='Direction error (°)',ylim=(-180,180))
    axes[3].grid(alpha=.25)
    ts.suptitle(f'{args.system} — {station} — {args.month}: paired current time series',fontsize=20)
    ts.tight_layout(rect=[0,0,1,.95])
    return fig,ts

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default='/scratch/work/regnierc/CLASS2/SURFACE')
    p.add_argument('--system',default='GLO12V4')
    p.add_argument('--month',default='202611')
    p.add_argument('--output')
    p.add_argument('--min-pairs',type=int,default=24)
    p.add_argument('--min-speed',type=float,default=.05)
    p.add_argument('--depth-tolerance',type=float,default=.1)
    args=p.parse_args()
    if args.min_pairs<2 or args.min_speed<=0 or args.depth_tolerance<0:p.error('Invalid thresholds')
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    root=Path(args.root)/args.system/args.month
    out=Path(args.output or root/'statistics'/'current_stations')
    out.mkdir(parents=True,exist_ok=True)
    data={};errors=[];rows=[]
    for key in ('U','V'):
        data[key]={}
        for path in sorted((root/key).glob('*.nc')):
            try:
                station,f,source,variables=read(path)
                if station in data[key]:raise ValueError('Duplicate station')
                data[key][station]=(f,source,variables)
            except Exception as e:errors.append(dict(station=str(path),error=str(e)))
    for station in sorted(data['U'].keys() ^ data['V'].keys()):
        errors.append(dict(station=station,error='Missing U or V'))
    with PdfPages(out/f'CURRENT_stations_{args.month}.pdf') as pdf:
        for station in sorted(data['U'].keys() & data['V'].keys()):
            try:
                u,us,uv=data['U'][station];v,vs,vv=data['V'][station]
                if not us or us!=vs or (uv,vv) not in [('EWCT','NSCT'),('HCSP,HCDT','HCSP,HCDT')]:raise ValueError('Incompatible current observation sources')
                a,r=vector(u,v,args.min_speed,args.depth_tolerance)
                if len(a)<args.min_pairs:raise ValueError(f'Only {len(a)} paired vectors')
                if r['n_direction']<args.min_pairs:r['direction_mae']=np.nan
                pos=position(a.rename(columns={'longitude_u':'longitude','latitude_u':'latitude'}))
                figs=figures(a,r,station,args,pos)
                for fig,kind in zip(figs,['diagnostics','timeseries']):
                    fig.savefig(out/f'{station}_{kind}_{args.month}.png',dpi=200,bbox_inches='tight')
                    pdf.savefig(fig,bbox_inches='tight')
                    plt.close(fig)
                rows.append(dict(station=station,**pos,**r))
                logging.info('%s: %d pairs',station,len(a))
            except Exception as e:
                plt.close('all')
                errors.append(dict(station=station,error=str(e)))
    pd.DataFrame(rows).to_csv(out/f'CURRENT_station_statistics_{args.month}.csv',index=False)
    pd.DataFrame(errors,columns=['station','error']).to_csv(out/f'CURRENT_station_errors_{args.month}.csv',index=False)
    logging.info('FINISHED: %d stations, %d errors; %s',len(rows),len(errors),out)
    if not rows:raise SystemExit('No station diagnostics generated')

if __name__=='__main__':main()
