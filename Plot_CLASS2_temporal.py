#!/usr/bin/env python
"""Daily temporal monitoring from paired Class2 surface NetCDF files."""
import argparse
import logging
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.backends.backend_pdf import PdfPages
from Plot_maps_CL2_surface import read, position, vector

def sector(lon,lat):
    lon=(lon+180)%360-180
    if lat>=66:return 'Arctic sector'
    if lat< -60:return 'Southern Ocean sector'
    ocean='Indian' if 20<=lon<147 and lat<30 else ('Atlantic' if -70<=lon<20 else 'Pacific')
    return f'{ocean} sector'

def latitude_band(lat,width):
    lo=min(90-width,int(np.floor(lat/width))*width)
    def label(x):return f'{abs(x)}°'+('S' if x<0 else 'N' if x>0 else '')
    return lo, f'{label(lo)}–{label(lo+width)}'

def daily(o,m,args):
    e=m-o
    d=pd.DataFrame(dict(observation=abs(o) if np.iscomplexobj(o) else o,
                        model=abs(m) if np.iscomplexobj(m) else m,
                        squared=abs(e)**2),index=o.index)
    d['bias']=d.model-d.observation
    if np.iscomplexobj(o):
        good=(abs(o)>=args.min_speed)&(abs(m)>=args.min_speed)
        d['direction_mae']=np.where(good,abs(np.angle(m*np.conj(o),deg=True)),np.nan)
    g=d.resample('D')
    result=g.mean()
    result['n']=g.size()
    result['rmsd']=np.sqrt(result.pop('squared'))
    if 'direction_mae' in d:
        result['n_direction']=g.direction_mae.count()
        result.loc[result.n_direction<args.min_daily_pairs,'direction_mae']=np.nan
    return result.loc[result.n>=args.min_daily_pairs]

def save(fig,out,name):
    for ext in ('png','pdf'):
        fig.savefig(out/f'{name}.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)

def heatmaps(df,meta,key,days,out,args):
    metrics=['bias','rmsd']+(['direction_mae'] if key=='CURRENT' else [])
    order=meta.sort_values(['basin','band_start','latitude']).index
    lim={'SST':1,'SSS':.5,'U':.2,'V':.2,'CURRENT':.2}[key]
    fig,axes=plt.subplots(1,len(metrics),figsize=(8*len(metrics),max(9,min(24,len(order)*.045))),squeeze=False)
    for ax,metric in zip(axes.flat,metrics):
        mat=df.pivot(index='station',columns='date',values=metric).reindex(index=order,columns=days)
        cmap=plt.get_cmap('RdBu_r' if metric=='bias' else 'viridis').copy();cmap.set_bad('.8')
        hi=180 if metric=='direction_mae' else (lim if metric=='bias' else 2*lim)
        im=ax.imshow(mat.to_numpy(),aspect='auto',interpolation='nearest',cmap=cmap,vmin=-lim if metric=='bias' else 0,vmax=hi)
        groups=meta.loc[order].groupby('region',sort=False).size()
        ends=groups.cumsum().to_numpy();starts=np.r_[0,ends[:-1]]
        ax.set_yticks((starts+ends-1)/2);ax.set_yticklabels(groups.index,fontsize=9)
        for end in ends[:-1]:ax.axhline(end-.5,color='k',lw=.5)
        ticks=np.arange(0,len(days),5);ax.set_xticks(ticks);ax.set_xticklabels(days[ticks].strftime('%d %b'),rotation=30)
        ax.set_title(('Vector RMSD' if key=='CURRENT' and metric=='rmsd' else metric.replace('_',' ').upper()))
        fig.colorbar(im,ax=ax,orientation='horizontal',fraction=.035,pad=.09)
    fig.suptitle(f'{args.system} {args.month} — {key}: daily station errors (gray = missing)')
    fig.tight_layout();save(fig,out,f'{key}_daily_heatmaps_{args.month}')

def regional(df,key,days,out,args):
    metrics=['observation','model','bias','rmsd']+(['direction_mae'] if key=='CURRENT' else [])
    data=pd.concat([df,df.assign(region='Basin: '+df.basin),df.assign(region='GLOBAL')],ignore_index=True)
    g=data.groupby(['region','date'])
    stats=g[metrics].agg(['median',lambda x:x.quantile(.25),lambda x:x.quantile(.75),'count'])
    stats.columns=[f'{a}_{b}' for a,b in stats.columns]
    stats=stats.rename(columns=dict([(f'{m}_<lambda_0>',f'{m}_q25') for m in metrics]+[(f'{m}_<lambda_1>',f'{m}_q75') for m in metrics]))
    stats['stations']=g.station.nunique();stats['pairs']=g.n.sum()
    stats.to_csv(out/f'{key}_regional_daily_{args.month}.csv')
    regions=['GLOBAL']+['Basin: '+b for b in sorted(df.basin.unique())]+df[['basin','band_start','region']].drop_duplicates().sort_values(['basin','band_start']).region.tolist()
    for page in range(0,len(regions),6):
        fig,axes=plt.subplots(2,3,figsize=(24,12))
        for ax,region in zip(axes.flat,regions[page:page+6]):
            s=stats.loc[region].reindex(days)
            for m,c in [('observation','#2166ac'),('model','#b2182b')]:
                ax.plot(days,s[f'{m}_median'],color=c,label=m)
                ax.fill_between(days,s[f'{m}_q25'].to_numpy(float),s[f'{m}_q75'].to_numpy(float),color=c,alpha=.12)
            ax.set_title(region);ax.grid(alpha=.2);ax.legend(fontsize=9)
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
            ax.tick_params(axis='x',rotation=25)
            ax.set_ylabel('Speed (m/s)' if key=='CURRENT' else key)
            twin=ax.twinx();twin.plot(days,s.stations,color='.45',ls=':',alpha=.7);twin.set_ylabel('Stations',color='.45');twin.set_ylim(bottom=0)
        for ax in axes.flat[len(regions[page:page+6]):]:ax.axis('off')
        fig.suptitle(f'{key} {args.month} — daily station medians and IQR; dotted = station count')
        fig.tight_layout();save(fig,out,f'{key}_regional_evolution_{args.month}_{page//6+1:02d}')
        fig,axes=plt.subplots(2,3,figsize=(24,12))
        for ax,region in zip(axes.flat,regions[page:page+6]):
            s=stats.loc[region].reindex(days)
            for m,c in [('bias','#b2182b'),('rmsd','#542788')]:
                ax.plot(days,s[f'{m}_median'],color=c,label=m)
                ax.fill_between(days,s[f'{m}_q25'].to_numpy(float),s[f'{m}_q75'].to_numpy(float),color=c,alpha=.12)
                ax.plot(days,s[f'{m}_median'].rolling(7,min_periods=4).mean(),color=c,ls='--',alpha=.7)
            ax.axhline(0,color='.5',lw=.6);ax.set_title(region);ax.grid(alpha=.2);ax.legend()
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'));ax.tick_params(axis='x',rotation=25)
        for ax in axes.flat[len(regions[page:page+6]):]:ax.axis('off')
        fig.suptitle(f'{key} {args.month} — daily errors; dashed = 7-day rolling median-error mean')
        fig.tight_layout();save(fig,out,f'{key}_regional_errors_{args.month}_{page//6+1:02d}')

def station_pages(df,meta,key,days,out,args):
    rank=meta.sort_values(['basin','band_start','rmsd'],ascending=[True,True,False]).index.tolist()
    def page(stations,title):
        fig,axes=plt.subplots(4,3,figsize=(20,15),sharex=True)
        for ax,station in zip(axes.flat,stations):
            s=df[df.station==station].set_index('date').reindex(days)
            ax.plot(days,s.observation,color='#2166ac',label='Observation')
            ax.plot(days,s.model,color='#b2182b',label='Model')
            ax.set_title(f"{station} | RMSD {meta.loc[station,'rmsd']:.3f}",fontsize=10)
            ax.grid(alpha=.2);ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
        for ax in axes.flat[len(stations):]:ax.axis('off')
        handles,labels=axes.flat[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.96),ncol=2)
        fig.suptitle(f'{key} {args.month} — {title} (daily paired means)')
        fig.tight_layout(rect=[0,0,1,.93]);return fig
    with PdfPages(out/f'{key}_all_stations_{args.month}.pdf') as pdf:
        for i in range(0,len(rank),12):
            fig=page(rank[i:i+12],f'Stations {i+1}–{min(i+12,len(rank))}')
            pdf.savefig(fig);plt.close(fig)
    ordered=meta.sort_values('rmsd').index.tolist()
    for label,stations in [('best',ordered[:12]),('worst',ordered[-12:][::-1])]:
        save(page(stations,label+' stations'),out,f'{key}_{label}_stations_{args.month}')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default='/scratch/work/regnierc/CLASS2/SURFACE')
    p.add_argument('--system',default='GLO12V4');p.add_argument('--month',default='202611')
    p.add_argument('--output');p.add_argument('--min-pairs',type=int,default=24)
    p.add_argument('--min-daily-pairs',type=int,default=4)
    p.add_argument('--min-speed',type=float,default=.05);p.add_argument('--depth-tolerance',type=float,default=.1)
    p.add_argument('--region-mask',help='Trusted CMEMS polygon pickle; first matching region used')
    p.add_argument('--latitude-band',type=int,choices=[5,10],default=10)
    args=p.parse_args()
    if args.min_pairs<2 or args.min_daily_pairs<1 or args.min_speed<=0 or args.depth_tolerance<0:p.error('Invalid thresholds')
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    start=pd.Timestamp(args.month+'01');end=start+pd.offsets.MonthBegin(1)
    days=pd.date_range(start,end-pd.Timedelta(days=1))
    root=Path(args.root)/args.system/args.month;out=Path(args.output or root/'statistics'/'temporal'/f'lat{args.latitude_band}deg');out.mkdir(parents=True,exist_ok=True)
    masks=None
    if args.region_mask:
        with open(args.region_mask,'rb') as f:masks=pickle.load(f,encoding='latin')
    def region(pos):
        if masks is None:return sector(pos['longitude'],pos['latitude'])
        for name,poly in masks.items():
            if name.upper()=='GLOBAL':continue
            lon=pos['longitude']%360 if 'Pacific' in name else pos['longitude']
            if poly.contains_points([[lon,pos['latitude']]])[0]:return name
        return 'Unassigned'
    data={};errors=[];total=0
    for key in ('SST','SSS','U','V'):
        data[key]={}
        for path in sorted((root/key).glob('*.nc')):
            try:
                station,f,source,variables=read(path)
                if station in data[key]:raise ValueError('Duplicate station')
                data[key][station]=(f.loc[(f.index>=start)&(f.index<end)],source,variables)
            except Exception as e:errors.append(dict(variable=key,station=str(path),error=str(e)))
    for key in ('SST','SSS','U','V','CURRENT'):
        rows=[];meta=[]
        stations=sorted(data[key]) if key!='CURRENT' else sorted(data['U'].keys() & data['V'].keys())
        for station in stations:
            try:
                if key=='CURRENT':
                    u,us,uv=data['U'][station];v,vs,vv=data['V'][station]
                    if not us or us!=vs or (uv,vv) not in [('EWCT','NSCT'),('HCSP,HCDT','HCSP,HCDT')]:raise ValueError('Incompatible current sources')
                    a,_=vector(u,v,args.min_speed,args.depth_tolerance)
                    if len(a)<args.min_pairs:continue
                    o=a.observation_u+1j*a.observation_v;m=a.model_u+1j*a.model_v
                    pos=position(a.rename(columns={'longitude_u':'longitude','latitude_u':'latitude'}))
                else:
                    a,_,_=data[key][station]
                    if len(a)<args.min_pairs:continue
                    o=a.observation;m=a.model;pos=position(a)
                d=daily(o,m,args)
                if d.empty:continue
                basin=region(pos)
                band_start,band=latitude_band(pos['latitude'],args.latitude_band)
                reg=f'{basin} | {band}'
                tags=dict(station=station,region=reg,basin=basin,band_start=band_start,latitude_band=band)
                d=d.rename_axis('date').reset_index().assign(**tags)
                rows.append(d);meta.append(dict(**tags,**pos,rmsd=np.sqrt(np.mean(abs(m-o)**2))))
            except Exception as e:errors.append(dict(variable=key,station=station,error=str(e)))
        if not rows:logging.warning('%s: no eligible stations',key);continue
        df=pd.concat(rows,ignore_index=True);md=pd.DataFrame(meta).set_index('station')
        df.to_csv(out/f'{key}_station_daily_{args.month}.csv',index=False)
        md.to_csv(out/f'{key}_station_index_{args.month}.csv')
        heatmaps(df,md,key,days,out,args);regional(df,key,days,out,args);station_pages(df,md,key,days,out,args)
        total+=len(md);logging.info('%s: %d stations',key,len(md))
    pd.DataFrame(errors,columns=['variable','station','error']).to_csv(out/f'temporal_errors_{args.month}.csv',index=False)
    if not total:raise SystemExit('No eligible stations')
    logging.info('FINISHED: %s',out)

if __name__=='__main__':main()
