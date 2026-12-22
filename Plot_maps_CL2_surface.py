#!/usr/bin/env python
"""Station statistics and Eckert IV maps from hourly surface Class2 NetCDF."""
import argparse
from pathlib import Path
import logging
import numpy as np
import pandas as pd
import xarray as xr

FIELDS = ('SST', 'SSS', 'U', 'V')
UNITS = {'SST':'°C', 'SSS':'1', 'U':'m/s', 'V':'m/s', 'SPEED':'m/s'}

def scalar(o,m):
    e=m-o; n=len(e); var=np.var(o)
    return dict(n=n, bias=np.mean(e), rmsd=np.sqrt(np.mean(e**2)),
                mae=np.mean(abs(e)), crmsd=np.std(e),
                corr=np.corrcoef(o,m)[0,1] if n>1 and np.std(o)>0 and np.std(m)>0 else np.nan,
                ve=100*(1-np.var(e)/var) if var>0 else np.nan,
                si=100*np.sqrt(np.mean(e**2))/abs(np.mean(o)) if abs(np.mean(o))>1e-10 else np.nan)

def read(path):
    """Read both split Class2 files and pre-existing paired files."""
    with xr.open_dataset(path) as d:
        t = pd.DatetimeIndex(d.time.values)
        if t.has_duplicates or t.hasnans:
            raise ValueError('Duplicate or missing observation time')
        if 'observation' in d and 'model' in d:
            def arr(k):
                return np.asarray(d[k].broadcast_like(d.observation).transpose('time').values)
            data = {k: arr(k) for k in ('observation','model','depth','model_time','latitude','longitude')}
        else:
            from modules.class2_output import observation_path
            companion = observation_path(path)
            with xr.open_dataset(companion) as o:
                if not t.equals(pd.DatetimeIndex(o.time.values)):
                    raise ValueError('Mismatched model and observation timestamps')
                if (not d.attrs.get('pair_id') or d.attrs.get('pair_id') != o.attrs.get('pair_id') or
                        d.attrs.get('station') != o.attrs.get('station') or
                        d.attrs.get('source_file') != o.attrs.get('source_file') or
                        d.attrs.get('model_system') != o.attrs.get('model_system') or
                        o.attrs.get('model_file') != Path(path).name):
                    raise ValueError('Mismatched model and observation files')
                name = d.attrs['model_output_variable']
                obs_name = d.attrs['observation_output_variable']
                model = d[name].sel(forecasts=0).isel(depth=0).transpose('time').values
                data = dict(model=model)
                for k, v in [('observation', obs_name), ('depth', 'DEPH'),
                             ('latitude', 'LATITUDE'), ('longitude', 'LONGITUDE'),
                             ('model_time', 'model_time')]:
                    data[k] = np.asarray(o[v].broadcast_like(o[obs_name]).transpose('time').values)
        f = pd.DataFrame(data, index=t)
        f = f.replace([np.inf,-np.inf],np.nan)
        f.loc[abs(f.observation)>=1e20,'observation']=np.nan
        f.loc[abs(f.model)>=1e20,'model']=np.nan
        f = f.dropna(subset=['observation','model','model_time','latitude','longitude'])
        return str(d.attrs['station']), f.sort_index(), str(d.attrs.get('source_file','')), str(d.attrs.get('source_variables',''))


def position(f):
    lon=np.deg2rad(f.longitude.to_numpy())
    return dict(latitude=f.latitude.mean(),longitude=np.rad2deg(np.arctan2(np.sin(lon).mean(),np.cos(lon).mean())))

def vector(u,v,threshold,depth_tol):
    a=u.join(v,lsuffix='_u',rsuffix='_v',how='inner')
    a=a[(abs(a.depth_u-a.depth_v)<=depth_tol)&(a.model_time_u==a.model_time_v)&(abs(a.latitude_u-a.latitude_v)<1e-4)&(abs((a.longitude_u-a.longitude_v+180)%360-180)<1e-4)]
    if a.empty:return a,{}
    o=a.observation_u.to_numpy()+1j*a.observation_v.to_numpy(); m=a.model_u.to_numpy()+1j*a.model_v.to_numpy()
    so,sm=abs(o),abs(m); e=m-o; oc=o-o.mean(); mc=m-m.mean()
    den=np.sqrt(np.sum(abs(oc)**2)*np.sum(abs(mc)**2)); z=np.sum(mc*np.conj(oc))/den if den>0 else complex(np.nan,np.nan)
    good=(so>=threshold)&(sm>=threshold); angle=np.angle(m[good]*np.conj(o[good]),deg=True)
    r=dict(n=len(a),vector_rmsd=np.sqrt(np.mean(abs(e)**2)),vector_crmsd=np.sqrt(np.mean(abs(e-e.mean())**2)),complex_corr=abs(z),rotation_deg=np.angle(z,deg=True),direction_mae=np.mean(abs(angle)) if len(angle) else np.nan,n_direction=len(angle),ke_ratio=np.mean(sm**2)/np.mean(so**2) if np.mean(so**2)>0 else np.nan,u_bias=e.real.mean(),v_bias=e.imag.mean())
    r.update({'speed_'+k:v for k,v in scalar(so,sm).items()})
    return a,r

def maps(df, specs, title, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    import cartopy.feature as cf
    from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
    from matplotlib.ticker import MaxNLocator
    fig=plt.figure(figsize=(36,17))
    gs=fig.add_gridspec(2,3,left=.035,right=.985,bottom=.04,top=.95,
                        wspace=.055,hspace=.18)
    for i,(key,label,lo,hi,cmap) in enumerate(specs):
        sub=gs[i//3,i%3].subgridspec(3,1,height_ratios=[1,.045,.045],hspace=.08)
        ax=fig.add_subplot(sub[0],projection=ccrs.EckertIV())
        ax.set_global()
        ax.add_feature(cf.LAND,facecolor='#bdbdbd')
        ax.coastlines(linewidth=.5)
        gl=ax.gridlines(draw_labels=True,xlocs=np.arange(-180,181,30),
                        ylocs=np.arange(-80,81,20),x_inline=False,y_inline=False,
                        linewidth=.35,alpha=.5)
        gl.top_labels=False;gl.right_labels=False;gl.geo_labels=False;gl.rotate_labels=False
        gl.xlabel_style={'size':16};gl.ylabel_style={'size':16}
        gl.xformatter=LongitudeFormatter();gl.yformatter=LatitudeFormatter()
        d=df.dropna(subset=[key,'longitude','latitude'])
        sc=ax.scatter(d.longitude,d.latitude,c=d[key],vmin=lo,vmax=hi,cmap=cmap,
                      s=55,edgecolors='k',linewidths=.2,transform=ccrs.PlateCarree(),zorder=5)
        ax.set_title(f'{label} (N={len(d)})',fontsize=25,fontweight='bold',pad=12)
        # Explicit colorbar axes prevent colorbars from shrinking the map.
        ax.apply_aspect()
        pos=ax.get_position()
        slot=sub[2].get_position(fig)
        width=.60*pos.width
        cax=fig.add_axes([pos.x0+(pos.width-width)/2,slot.y0,width,.009])
        cb=fig.colorbar(sc,cax=cax,orientation='horizontal',
                        extend='neither' if key in ('ve','corr') else ('both' if lo<0 else 'max'))
        cb.locator=MaxNLocator(nbins=5)
        cb.update_ticks()
        if key == 've':
            cb.set_ticks([-100,-50,0,50,100])
        elif key == 'corr':
            cb.set_ticks([-1,-.5,0,.5,1])
        cb.ax.tick_params(labelsize=15,length=4)
    fig.suptitle(title,fontsize=30,fontweight='bold',y=.975)
    for ext in ('png','pdf'):
        fig.savefig(str(output)+'.'+ext,dpi=250,bbox_inches='tight',pad_inches=.15)
    plt.close(fig)

def basin_summary(df, key, args, out):
    """Use CMEMS polygon masks if supplied; otherwise use approximate sectors."""
    if df.empty:
        return
    import pickle
    from matplotlib.path import Path as Polygon
    regions = {}
    if args.region_mask:
        # Only load trusted local pickle files.
        with open(args.region_mask, 'rb') as f:
            masks = pickle.load(f, encoding='latin')
        for name, polygon in masks.items():
            lon = df.longitude.to_numpy().copy()
            if 'Pacific' in name:
                lon = lon % 360
            regions[name] = polygon.contains_points(np.column_stack([lon, df.latitude]))
    else:
        lon = (df.longitude.to_numpy()+180)%360-180
        lat = df.latitude.to_numpy()
        middle = (lat >= -60) & (lat < 66)
        indian = (lon >= 20) & (lon < 147) & (lat < 30)
        atlantic = (lon >= -70) & (lon < 20)
        pacific = ~(indian | atlantic)
        for name, mask in [('Atlantic',atlantic),('Pacific',pacific),('Indian',indian)]:
            for band, condition in [('North',lat>=20),('Tropical',abs(lat)<20),('South',lat<=-20)]:
                regions[band+' '+name+' sector'] = middle & mask & condition
        regions['Arctic sector'] = lat>=66
        regions['Southern Ocean sector'] = lat < -60
    regions['GLOBAL'] = np.ones(len(df),dtype=bool)
    metrics = ['vector_rmsd','speed_bias','speed_rmsd','direction_mae','complex_corr','ke_ratio'] if key=='CURRENT' else ['bias','rmsd','mae','crmsd','ve','corr']
    rows=[]
    for name,mask in regions.items():
        d=df.loc[mask]
        if d.empty: continue
        row=dict(region=name,stations=len(d),pairs=int(d.n.sum()))
        for metric in metrics:
            x=d[metric].dropna()
            row.update({metric+'_mean':x.mean(),metric+'_median':x.median(),metric+'_n':len(x),metric+'_q25':x.quantile(.25),metric+'_q75':x.quantile(.75)})
        rows.append(row)
    result=pd.DataFrame(rows)
    result.to_csv(out/f'{key}_basins_{args.month}.csv',index=False)
    if args.no_maps: return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,2,figsize=(22,max(12,len(result)*.65+8)))
    for ax,metric in zip(axes.flat,metrics):
        y=np.arange(len(result))
        med=result[metric+'_median'].to_numpy()
        lo=result[metric+'_q25'].to_numpy()
        hi=result[metric+'_q75'].to_numpy()
        ax.errorbar(med,y,xerr=[med-lo,hi-med],fmt='o',capsize=4)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{r} (N={n})" for r,n in zip(result.region,result[metric+'_n'])],fontsize=10)
        ax.invert_yaxis()
        ax.set_title(metric.replace('_',' ').upper(),fontsize=16)
        ax.grid(axis='x',alpha=.3)
    fig.suptitle(f'{args.system} {args.month} — {key}: regional station medians and interquartile ranges',fontsize=20)
    fig.tight_layout(rect=[0,0,1,.95])
    for ext in ('png','pdf'):
        fig.savefig(out/f'{key}_basins_{args.month}.{ext}',dpi=200,bbox_inches='tight')
    plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default='/scratch/work/regnierc/CLASS2/SURFACE');p.add_argument('--system',default='GLO12V4');p.add_argument('--month',default='202611');p.add_argument('--output');p.add_argument('--min-pairs',type=int,default=24);p.add_argument('--min-speed',type=float,default=.05);p.add_argument('--depth-tolerance',type=float,default=.1);p.add_argument('--no-maps',action='store_true');p.add_argument('--region-mask',help='Trusted CMEMS polygon pickle; otherwise approximate geographical sectors');args=p.parse_args()
    if args.min_pairs<2 or args.min_speed<=0 or args.depth_tolerance<0:p.error('Invalid thresholds')
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s');root=Path(args.root)/args.system/args.month;out=Path(args.output or root/'statistics');out.mkdir(parents=True,exist_ok=True)
    currents={};errors=[];summary=[]
    for key in FIELDS:
        rows=[]; currents[key]={}
        for path in sorted((root/key).glob('*.nc')):
            try:
                station,f,source,variables=read(path)
                if station in currents[key]:raise ValueError('Duplicate station')
                if key in ('U','V'):currents[key][station]=(f,source,variables)
                if len(f)<args.min_pairs:continue
                rows.append(dict(station=station,**position(f),**scalar(f.observation.to_numpy(),f.model.to_numpy())))
            except Exception as e:errors.append(dict(file=str(path),error=str(e)))
        df=pd.DataFrame(rows);df.to_csv(out/f'{key}_statistics_{args.month}.csv',index=False);summary.append((key,len(df)));logging.info('%s: %d stations',key,len(df))
        basin_summary(df,key,args,out)
        if not df.empty and not args.no_maps:
            unit=UNITS[key];lim={'SST':1,'SSS':.5,'U':.2,'V':.2}[key]
            maps(df,[(k,f'{label} [{unit}]',a,b,c) for k,label,a,b,c in [('bias','Bias',-lim,lim,'RdBu_r'),('rmsd','RMSD',0,2*lim,'viridis'),('mae','MAE',0,2*lim,'viridis'),('crmsd','Centered RMSD',0,2*lim,'viridis')]]+[('ve','Variance explained [%]',-100,100,'RdBu_r'),('corr','Correlation',-1,1,'RdBu_r')],f'{args.system} {args.month} — {key}',out/f'{key}_maps_{args.month}')
    rows=[]
    for station in sorted(currents['U'].keys() & currents['V'].keys()):
        u,us,uv=currents['U'][station];v,vs,vv=currents['V'][station]
        if us!=vs or not us or (uv,vv) not in [('EWCT','NSCT'),('HCSP,HCDT','HCSP,HCDT')]:
            errors.append(dict(file=station,error='Incompatible current observation sources'));continue
        a,r=vector(u,v,args.min_speed,args.depth_tolerance)
        if len(a)<args.min_pairs:continue
        if r['n_direction']<args.min_pairs:r['direction_mae']=np.nan
        rows.append(dict(station=station,**position(a.rename(columns={'longitude_u':'longitude','latitude_u':'latitude'})),**r))
    df=pd.DataFrame(rows);df.to_csv(out/f'CURRENT_statistics_{args.month}.csv',index=False);summary.append(('CURRENT',len(df)))
    basin_summary(df,'CURRENT',args,out)
    if not df.empty and not args.no_maps:
        maps(df,[('vector_rmsd','Vector RMSD [m/s]',0,.4,'viridis'),('speed_bias','Speed bias [m/s]',-.2,.2,'RdBu_r'),('speed_rmsd','Speed RMSD [m/s]',0,.4,'viridis'),('direction_mae','Direction MAE [°]',0,180,'viridis'),('complex_corr','Complex correlation magnitude',0,1,'viridis'),('ke_ratio','Kinetic energy ratio',0,2,'RdBu_r')],f'{args.system} {args.month} — Current vectors',out/f'CURRENT_maps_{args.month}')
    pd.DataFrame(errors,columns=['file','error']).to_csv(out/f'statistics_errors_{args.month}.csv',index=False);logging.info('FINISHED: %s; %d errors; output %s',summary,len(errors),out)
    if not any(n for _,n in summary):raise SystemExit('No valid station statistics')

if __name__=='__main__':main()
