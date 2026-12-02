#!/usr/bin/env python3
"""15g: reference-only difficulty adjustment and bootstrap refitting sensitivity.
Uses 15e v2 daily evidence and frozen episodes; imports 15f and 15f.1.
Outputs only experiment_15g_* in existing shared folders.
"""
from pathlib import Path
import argparse, copy, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import experiment_15f_statistical_episode_evaluation as base
import experiment_15f1_evidence_decomposition as f1

COLORS={'Performance concern':'#D55E00','Possible difficulty explanation':'#0072B2','Combined concern':'#8B5CF6','No strong score evidence':'#009E73','Inconclusive':'#999999'}
MODELS=['raw','tercile','linear']

def fit(x,y,kind):
    x=np.asarray(x,float); y=np.asarray(y,float)
    if not base.complete(x) or not base.complete(y): raise ValueError('Nonfinite reference data')
    if kind=='raw': return dict(kind=kind, center=float(np.median(y)))
    if kind=='tercile':
        cuts=np.quantile(x,[1/3,2/3]); ix=np.digitize(x,cuts,right=True)
        if cuts[0]>=cuts[1] or min(np.bincount(ix,minlength=3))<5: raise ValueError('Insufficient tercile data')
        return dict(kind=kind,cuts=cuts,centers=np.array([np.median(y[ix==j]) for j in range(3)]))
    if np.std(x)<=1e-12: raise ValueError('Constant difficulty')
    slope,intercept=np.polyfit(x,y,1)
    return dict(kind=kind,intercept=float(intercept),slope=float(slope))

def predict(model,x):
    x=np.asarray(x,float)
    if model['kind']=='raw': return np.full(x.shape,model['center'])
    if model['kind']=='tercile': return model['centers'][np.digitize(x,model['cuts'],right=True)]
    return model['intercept']+model['slope']*x

def cv_reference(ref):
    # Expanding chronological folds; identical supported test rows for all models.
    n=len(ref); rows=[]
    for fold,(start,end) in enumerate(zip(np.linspace(n//2,n,5,dtype=int)[:-1],np.linspace(n//2,n,5,dtype=int)[1:]),1):
        tr=ref.iloc[:start]; te=ref.iloc[start:end]; x=te.difficulty.to_numpy()
        support=(x>=tr.difficulty.min())&(x<=tr.difficulty.max())
        for metric in ['score','width']:
            for kind in MODELS:
                m=fit(tr.difficulty,tr[metric],kind); pred=predict(m,x)
                for i,(_,r) in enumerate(te.iterrows()):
                    rows.append(dict(fold=fold,date=r.date,metric=metric,model=kind,train_days=start,supported=bool(support[i]),actual=r[metric],prediction=pred[i],error=r[metric]-pred[i]))
    a=pd.DataFrame(rows); s=[]
    for (metric,model),g in a.groupby(['metric','model']):
        z=g[g.supported]; err=z.error.to_numpy()
        s.append(dict(metric=metric,model=model,n_test=len(g),n_supported=len(z),mae=np.mean(abs(err)) if len(err) else np.nan,rmse=np.sqrt(np.mean(err**2)) if len(err) else np.nan,bias=np.mean(err) if len(err) else np.nan))
    return a,pd.DataFrame(s)

def prepare(d,ref,kind,min_regime_days):
    z=d.copy(); x=z.difficulty.to_numpy(); support=z.difficulty.between(ref.difficulty.min(),ref.difficulty.max()).to_numpy()
    if kind=='raw':
        z['score_excess']=z.score; z['width_excess']=z.width
        z['expected_score_reference']=np.nan; z['expected_score']=np.nan; z['expected_width']=np.nan
        z['score_regime_p90']=ref.score.quantile(.9)
        z['p90_exceedance']=(z.score>z.score_regime_p90).astype(float)
    elif kind=='tercile':
        # Preserve original saved score adjustment and P90, including its edge-bin extrapolation.
        z,_r,_fit=f1.width_adjustment(z,ref,min_regime_days)
        if 'width_excess' not in z: raise ValueError('Cannot fit tercile width')
        z['expected_score']=z.score-z.score_excess; z['expected_width']=z.width-z.width_excess
    else:
        for metric,dest in [('score','score_excess'),('width','width_excess')]:
            m=fit(ref.difficulty,ref[metric],kind); pred=predict(m,x)
            z['expected_'+metric]=np.where(support & (pred>=0),pred,np.nan)
            z[dest]=(z[metric]-pred).where(support & (pred>=0))
        z['expected_score_reference']=z['expected_score']
        cutoff=z.loc[ref.index,'score_excess'].quantile(.9)
        z['score_regime_p90']=z['expected_score']+cutoff
        z['p90_exceedance']=np.where(z.score_excess.notna(),(z.score_excess>cutoff).astype(float),np.nan)
    z['difficulty_supported']=support
    return z,z.loc[ref.index].copy()

def refit_sensitivity(d,ref,episodes,windows,block,args):
    # Fit on joint stationary-bootstrap samples. Evaluate each fitted line on
    # original reference and fixed observed episodes. Recalculate matched level/change
    # limits per fit via common reference bootstrap indices; sensitivity, not a posterior.
    rng=np.random.default_rng(np.random.SeedSequence([args.seed,701,block])); n=len(ref)
    ix=base.stationary_indices(rng,args.refits,n,n,block)
    x=ref.difficulty.to_numpy(); y=ref.score.to_numpy(); w=ref.width.to_numpy()
    xx=x[ix]; xc=xx-xx.mean(1,keepdims=True); denom=(xc**2).sum(1)
    coeff=[]; params={}
    for metric,arr in [('score',y),('width',w)]:
        yy=arr[ix]; b=np.divide((xc*(yy-yy.mean(1,keepdims=True))).sum(1),denom,out=np.full(args.refits,np.nan),where=denom>1e-12)
        a=yy.mean(1)-b*xx.mean(1); params[metric]=(a,b)
        coeff.extend(dict(metric=metric,replicate=i,intercept=aa,slope=bb,fit_min=xx[i].min(),fit_max=xx[i].max()) for i,(aa,bb) in enumerate(zip(a,b)))
    cache={}; rows=[]
    def means(k):
        if k not in cache:
            pre,cur=k
            il=base.stationary_indices(np.random.default_rng(np.random.SeedSequence([args.seed,702,cur,block])),args.refit_screen_reps,cur,n,block)
            ic=base.stationary_indices(np.random.default_rng(np.random.SeedSequence([args.seed,703,pre,cur,block])),args.refit_screen_reps,pre+cur,n,block)
            cache[k]=(x[il].mean(1),x[ic[:,pre:]].mean(1)-x[ic[:,:pre]].mean(1),{m:(a[il].mean(1),a[ic[:,pre:]].mean(1)-a[ic[:,:pre]].mean(1)) for m,a in [('score',y),('width',w)]})
        return cache[k]
    for ep in episodes.itertuples(index=False):
        cur=d[d.date.between(ep.start_date,ep.end_date)]
        for window in windows:
            pre=d[(d.date>=ep.start_date-pd.Timedelta(days=window))&(d.date<ep.start_date)]
            if not len(cur) or not len(pre): continue
            xl,xd,ys=means((len(pre),len(cur)))
            for metric,(a,b) in params.items():
                # Conservative per-fit support, including full original reference for threshold calculation.
                # We assess original-domain sensitivity; narrower refit support is separately counted.
                support=cur.difficulty.between(x.min(),x.max()).all() and pre.difficulty.between(x.min(),x.max()).all()
                fit_covers=((xx.min(1)<=min(cur.difficulty.min(),pre.difficulty.min()))&(xx.max(1)>=max(cur.difficulty.max(),pre.difficulty.max())))
                valid=np.isfinite(a)&np.isfinite(b)&fit_covers & support
                valid &= (a+b*x.min()>=0)&(a+b*x.max()>=0)
                obs=cur[metric].mean()-a-b*cur.difficulty.mean()
                change=cur[metric].mean()-pre[metric].mean()-b*(cur.difficulty.mean()-pre.difficulty.mean())
                # Intercept cancels in change. Batched arrays of reference-window statistics.
                yl,yd=ys[metric]; hi=np.full(args.refits,np.nan); dh=hi.copy(); low=hi.copy(); dl=hi.copy()
                for j in range(0,args.refits,64):
                    sl=slice(j,j+64); lv=yl[None,:]-a[sl,None]-b[sl,None]*xl[None,:]; dv=yd[None,:]-b[sl,None]*xd[None,:]
                    low[sl],hi[sl]=np.quantile(lv,[.025,.975],axis=1); dl[sl],dh[sl]=np.quantile(dv,[.025,.975],axis=1)
                flags=(obs>hi)|(change>dh) if metric=='score' else (obs>hi)|(obs<low)|(change>dh)|(change<dl)
                nv=int(valid.sum()); nf=int((flags&valid).sum())
                rows.append(dict(method=ep.method,episode_id=ep.episode_id,assessment_window_days=window,block_length=block,metric=metric,n_refits=args.refits,n_valid=nv,n_flagged=nf,flag_fraction=nf/nv if nv else np.nan,original_support=bool(support),refit_support_count=int(fit_covers.sum()),adjusted_level_p05=np.quantile(obs[valid],.05) if nv else np.nan,adjusted_level_p95=np.quantile(obs[valid],.95) if nv else np.nan))
    return pd.DataFrame(coeff),pd.DataFrame(rows)

def summarize(ev,kind,ref,target,cm,margin):
    z=f1.decompose(ev,ref,target,cm,[margin],None)
    # Incomplete score adjustment must not be interpreted as no concern.
    # Raw is explicitly unadjusted, never labelled difficulty-explained.
    z.loc[~z.screening_complete,'score_difficulty_summary']='Inconclusive'
    if kind=='raw':
        z.loc[z.score_difficulty_summary=='Possible difficulty explanation','score_difficulty_summary']='Inconclusive'
    z['model']=kind
    z['coverage_stability_flag']=z.coverage_historical_change.map({'unusually_high':1,'unusually_low':1,'within_reference_limits':0}).fillna(-1).astype(int)
    return z

def savefig(fig,path):
    fig.tight_layout(); fig.savefig(path,dpi=180,bbox_inches='tight'); plt.close(fig)

def plots(root,ref,d,cv,q,rob,window):
    folder=root/'figures'; prefix='experiment_15g_'
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for ax,metric in zip(axes,['score','width']):
        s=cv[cv.metric==metric].set_index('model').reindex(MODELS); bars=ax.bar(['Constant','Tercile','Linear'],s.rmse,color=['#64748b','#0072B2','#009E73']); ax.bar_label(bars,fmt='%.2f',padding=3); ax.set_ylim(0,max(s.rmse.max()*1.25,1)); ax.set_title(f'{metric} — reference CV RMSE (n={int(s.n_supported.iloc[0])})'); ax.set_ylabel('Loss / width units')
    savefig(fig,folder/(prefix+'reference_cv.png'))
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    grid=np.linspace(ref.difficulty.min(),ref.difficulty.max(),200)
    for ax,metric in zip(axes,['score','width']):
        ax.scatter(ref.difficulty,ref[metric],s=12,alpha=.4,label=f'Reference (n={len(ref)})'); ev=d.loc[~d.index.isin(ref.index)]; out=~ev.difficulty.between(grid[0],grid[-1]); ax.scatter(ev.loc[out,'difficulty'],ev.loc[out,metric],s=15,marker='x',color='#D55E00',label=f'Eval outside support (n={out.sum()})')
        for kind,c in [('tercile','#64748b'),('linear','#009E73')]:
            m=fit(ref.difficulty,ref[metric],kind); label=kind if kind=='tercile' else f"Linear: {m['intercept']:.2f} + {m['slope']:.3f} V"; ax.plot(grid,predict(m,grid),color=c,label=label,lw=2)
        ax.axvline(grid[-1],ls='--',color='#D55E00',alpha=.6); ax.set(xlabel='Realized difficulty',ylabel=metric,title=f'{metric}: fit on reference only'); ax.legend(fontsize=8)
    savefig(fig,folder/(prefix+'difficulty_fit.png'))
    for win,g in q.groupby('assessment_window_days'):
        counts=pd.crosstab(g.model,g.score_difficulty_summary).reindex(index=MODELS,columns=list(COLORS),fill_value=0); ax=counts.plot.bar(stacked=True,color=list(COLORS.values()),figsize=(10,5),rot=0)
        for c in ax.containers: ax.bar_label(c,labels=[str(int(v)) if v else '' for v in c.datavalues],label_type='center',color='white',fontweight='bold')
        for i,v in enumerate(counts.sum(1)): ax.text(i,v+.3,f'Total {v}',ha='center')
        ax.set_ylim(0,max(counts.sum(1))*1.15); ax.set_ylabel('Detector-specific episodes'); ax.set_title(f'15g: descriptive score/difficulty summary — {win}d\nRaw bar uses unadjusted score; not a risk-adjusted diagnosis'); ax.legend(loc='upper left',bbox_to_anchor=(1,1)); savefig(ax.figure,folder/(prefix+f'episode_summary_{win}d.png'))
    for (win,metric),r in rob.groupby(['assessment_window_days','metric']):
        r=r.sort_values(['method','episode_id']); fig,ax=plt.subplots(figsize=(11,max(5,len(r)*.33)))
        for i,row in enumerate(r.itertuples()):
            if np.isfinite(row.flag_fraction):
                ax.barh(i,row.flag_fraction*100,color='#8B5CF6'); ax.text(row.flag_fraction*100+1,i,f'{row.flag_fraction:.0%} ({row.n_flagged}/{row.n_valid}; {row.n_refits} total)',va='center',fontsize=8)
            else: ax.text(1,i,f'N/A ({row.n_valid}/{row.n_refits} valid)',va='center',fontsize=8)
        ax.set_yticks(range(len(r)),r.episode_id); ax.invert_yaxis(); ax.set_xlim(0,145); ax.set_xticks(np.arange(0,101,20)); ax.set_xlabel('Percentage of valid refits flagging level or change'); ax.set_title(f'{win}d — {metric} adjustment sensitivity (not degradation probability)'); savefig(fig,folder/(prefix+f'refit_sensitivity_{metric}_{win}d.png'))
    for win,g in q[q.model=='linear'].groupby('assessment_window_days'):
        g=g.sort_values(['method','episode_id']); cells=np.column_stack([g.coverage_stability_flag,g.coverage_candidate_band.map({'outside_candidate_band':1,'inside_candidate_band':0}).fillna(-1),g.width_adjusted_level.map({'unusually_high':1,'unusually_low':1,'within_reference_limits':0}).fillna(-1),g.adjusted_noninferiority.map({'meaningful_deterioration':1,'noninferior':0,'uncertain':-1,'unavailable':-1}).fillna(-1)]).astype(int)
        fig,ax=plt.subplots(figsize=(8,max(5,len(g)*.32))); ax.imshow(cells,aspect='auto',cmap=ListedColormap(['#999999','#e8eef3','#D55E00']),norm=BoundaryNorm([-1.5,-.5,.5,1.5],3))
        for i,j in np.ndindex(cells.shape): ax.text(j,i,str(cells[i,j]),ha='center',va='center',color='white' if cells[i,j]==1 else '#222222')
        ax.set_yticks(range(len(g)),g.episode_id); ax.set_xticks(range(4),['Coverage change','Calibration band','Adjusted width','Practical deterioration'],rotation=25,ha='right'); ax.set_title(f'{win}d — separate evidence (1 flag, 0 no flag, −1 unavailable/uncertain)'); savefig(fig,folder/(prefix+f'evidence_heatmap_{win}d.png'))

def run(args):
    conf=json.loads(args.config.read_text()); root=base.resolve(args.config.resolve().parent,conf['output_root']); d,ref,e=base.load_inputs(conf,root)
    for m in ['difficulty','width','coverage']:
        if m not in d or not base.complete(d[m]): raise ValueError(f'Complete {m} required')
    windows=base.parse_numbers(args.windows,int); blocks=base.parse_numbers(args.blocks,int)
    if not windows or not blocks or min(windows+blocks)<1 or args.min_ci_days<2 or not np.isfinite(args.margin) or args.reps<1000 or args.refits<100 or args.refit_screen_reps<200 or args.margin<=0 or args.seed<0: raise ValueError('Invalid settings')
    for sub in ['tables','figures','reports']: (root/sub).mkdir(parents=True,exist_ok=True)
    def write(df,name): df.to_csv(root/'tables'/f'experiment_15g_{name}.csv',index=False)
    cv,cvsum=cv_reference(ref); write(cv,'reference_cv_predictions'); write(cvsum,'reference_cv_summary'); print(cvsum.to_string(index=False),flush=True)
    args.alpha=.05; target=float(conf['evidence'].get('coverage_target',.8)); cm=float(conf['evidence'].get('coverage_deviation',.08)); base.reference_distributions=f1.reference_distributions; base.METRICS=list(dict.fromkeys(base.METRICS+['width_excess']))
    all_ev=[]; all_z=[]; daily=[]; fits=[]
    for kind in MODELS:
        z,r=prepare(d,ref,kind,int(conf['evidence'].get('min_regime_days',15))); daily.append(z.assign(model=kind))
        for m in ['score','width']:
            model=fit(ref.difficulty,ref[m],kind); residual=r['score_excess' if m=='score' else 'width_excess']; fits.append(dict(model=kind,metric=m,parameters=json.dumps(model,default=lambda v:v.tolist()),reference_residual_sd=residual.std(),reference_residual_difficulty_corr=residual.corr(r.difficulty),reference_min=ref.difficulty.min(),reference_max=ref.difficulty.max()))
        for win in windows:
            print(f'{kind}: {win}d episode screens',flush=True); c=copy.deepcopy(conf); c['evidence'].update(pre_days=win,post_days=win)
            ev=base.analyze(z,r,e,c,args,blocks); ev.insert(0,'assessment_window_days',win); ev.insert(0,'model',kind); all_ev.append(ev); all_z.append(summarize(ev,kind,r,target,cm,args.margin))
    ev=pd.concat(all_ev,ignore_index=True); z=pd.concat(all_z,ignore_index=True); write(ev,'metric_evidence'); write(z,'episode_evidence_UNVERIFIED'); write(pd.concat(daily,ignore_index=True),'daily_evidence'); write(pd.DataFrame(fits),'reference_fit')
    support_rows=[]
    for ep in e.itertuples(index=False):
        cur=d[d.date.between(ep.start_date,ep.end_date)]
        for win in windows:
            pre=d[(d.date>=ep.start_date-pd.Timedelta(days=win))&(d.date<ep.start_date)]
            valid=lambda a: a.difficulty.between(ref.difficulty.min(),ref.difficulty.max())
            support_rows.append(dict(method=ep.method,episode_id=ep.episode_id,assessment_window_days=win,episode_days=len(cur),episode_supported_days=int(valid(cur).sum()),episode_outside_days=int((~valid(cur)).sum()),pre_days=len(pre),pre_outside_days=int((~valid(pre)).sum()),reference_difficulty_min=ref.difficulty.min(),reference_difficulty_max=ref.difficulty.max()))
    write(pd.DataFrame(support_rows),'episode_support'); primary=min(blocks,key=lambda b:abs(b-6)); q=z[(z.phase=='during')&(z.block_length==primary)].copy(); counts=q.groupby(['assessment_window_days','model','score_difficulty_summary']).size().rename('episodes').reset_index(); write(counts,'primary_summary_counts'); print(counts.to_string(index=False),flush=True)
    print('Stationary bootstrap refitting sensitivity',flush=True); coeff,rob=refit_sensitivity(d,ref,e,windows,primary,args); write(coeff,'refit_coefficients'); write(rob,'refit_sensitivity'); plots(root,ref,d,cvsum,q,rob,max(windows))
    support=d.loc[~d.index.isin(ref.index),'difficulty'].between(ref.difficulty.min(),ref.difficulty.max()); (root/'reports'/'experiment_15g_report.md').write_text(f'''# Experiment 15g — Risk-adjusted monitoring\n\nReference days: {len(ref)}; evaluation rows: {len(support)}; evaluation days outside reference support: {int((~support).sum())}. Frozen detector-specific episodes: {len(e)}. Primary block: {primary}; practical candidate: {args.margin} reference SD.\n\nConstant baseline in chronological CV is a reference median; raw episode scores are unadjusted. Tercile episode score/P90 are the exact saved 15e values (including edge-bin assignment); width uses 15f.1 logic. Continuous adjustment is OLS conditional mean, not a conditional median; CV reports both MAE and RMSE on the same supported rows. No automatic selection or tuning on evaluation labels. Continuous P90 is the global reference residual P90, not conditional quantile regression; persistence comparison is descriptive. Continuous estimates outside reference support or with negative predicted levels are masked. Reference-only model fits; no extrapolation claims.\n\nRefitting uses joint stationary bootstrap of reference days, with {args.refits} fitted lines and {args.refit_screen_reps} common bootstrap window draws per threshold. For each fitted line, recompute level/change limits from original reference rows and compare fixed observed episodes. Exclude fits without support for both compared periods or with negative predictions anywhere on original reference range. This is sensitivity to model fitting, not a calibrated probability or full joint confidence interval; threshold data are reused and no post-selection correction. Refit flags exclude P90 persistence and practical tests. Raw score/difficulty summary is descriptive, not risk adjusted. Practical margins are model-specific candidate SD multiples, not operationally justified. Coverage change is two-sided historical screening, separate from nominal calibration; persistence not newly implemented. No detector reruns, no validated degradation, false alarm rates or ARL estimates. Realized volatility only for retrospective monitoring. Chronos-2 untouched.\n''')
    print('Outputs in shared tables, figures, reports:',root)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--config',type=Path,required=True); p.add_argument('--windows',default='7,14'); p.add_argument('--blocks',default='6'); p.add_argument('--reps',type=int,default=10000); p.add_argument('--refits',type=int,default=1000); p.add_argument('--refit-screen-reps',type=int,default=1000); p.add_argument('--margin',type=float,default=.5); p.add_argument('--seed',type=int,default=42); p.add_argument('--min-ci-days',type=int,default=7); run(p.parse_args())
