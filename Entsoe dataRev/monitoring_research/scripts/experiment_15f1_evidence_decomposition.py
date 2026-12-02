#!/usr/bin/env python3
"""15f.1: exploratory evidence decomposition; requires original 15f script beside this file."""
import argparse, json, copy
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import experiment_15f_statistical_episode_evaluation as base


def reference_distributions(ref, metrics, npre, ngap, nwin, block, reps, seed, target):
    # Separate marginal level simulations from paired change simulations.
    # Same duration + block + reference + seed => identical level limits.
    if not nwin:
        return {}
    ix_level = base.stationary_indices(np.random.default_rng(np.random.SeedSequence(
        [seed, 101, nwin, block])), reps, nwin, len(ref), block)
    ix_change = (base.stationary_indices(np.random.default_rng(np.random.SeedSequence(
        [seed, 100, npre, ngap, nwin, block])), reps, npre+ngap+nwin, len(ref), block)
        if npre else None)
    out = {}
    for m in metrics:
        x = ref[m].to_numpy(float)
        if not base.complete(x):
            continue
        level = x[ix_level].mean(axis=1)
        pre = x[ix_change[:, :npre]].mean(axis=1) if npre else np.full(reps,np.nan)
        cur = x[ix_change[:, npre+ngap:]].mean(axis=1) if npre else np.full(reps,np.nan)
        out[m] = (cur-pre, level)
        if m == 'coverage':
            out['coverage_abs_from_target'] = (abs(cur-target)-abs(pre-target),abs(level-target))
    return out


def width_adjustment(d, ref, min_days):
    """Exploratory difficulty-tercile median width adjustment, fitted on reference only."""
    if not {'width','difficulty'}.issubset(ref.columns):
        return d, ref, pd.DataFrame()
    r = ref[['difficulty','width']].dropna()
    r = r[np.isfinite(r).all(axis=1)]
    if len(r)<3*min_days:
        return d,ref,pd.DataFrame()
    cuts = np.unique(r.difficulty.quantile([1/3,2/3]).to_numpy())
    if len(cuts)!=2:
        return d,ref,pd.DataFrame()
    edges=np.r_[-np.inf,cuts,np.inf]
    bins=pd.cut(r.difficulty,edges,labels=False,include_lowest=True)
    fit=r.groupby(bins).width.agg(['count','median','min','max']).reindex(range(3))
    if fit['count'].isna().any() or (fit['count']<min_days).any():
        return d,ref,fit.reset_index()
    d=d.copy(); idx=pd.cut(d.difficulty,edges,labels=False,include_lowest=True)
    d['width_excess']=d.width-idx.map(fit['median'])
    # Do not silently extrapolate beyond observed reference difficulty support.
    d.loc[~d.difficulty.between(r.difficulty.min(),r.difficulty.max()),'width_excess']=np.nan
    ref=d.loc[ref.index].copy()
    fit['difficulty_low']=edges[:-1]; fit['difficulty_high']=edges[1:]
    return d,ref,fit.reset_index().rename(columns={'difficulty':'regime','index':'regime'})


def finite(*xs): return bool(np.isfinite(xs).all())

def high(r,field): return r is not None and getattr(r,field)=='unusually_high'
def state(r,field):
    return getattr(r,field) if r is not None else 'unavailable'


def decompose(ev, ref, target, covmargin, factors, prior):
    rows=[]
    sd=ref.score_excess.std(ddof=1)
    for (w,method,eid,block,phase),g in ev.groupby(['assessment_window_days','method','episode_id','block_length','phase']):
        by={r.metric:r for r in g.itertuples(index=False)}
        raw,adj,p,diff,cov,dev,width,wx=[by.get(m) for m in ['score','score_excess','p90_exceedance','difficulty','coverage','coverage_abs_from_target','width','width_excess']]
        alevel=high(adj,'level_screen'); achg=high(adj,'change_screen'); persist=high(p,'level_screen')
        concern=alevel or achg or persist
        dup=high(diff,'change_screen'); dlevel=high(diff,'level_screen')
        rawup=high(raw,'change_screen') or high(raw,'level_screen')
        needed=[(adj,'level_screen'),(adj,'change_screen'),(p,'level_screen'),(diff,'change_screen'),(raw,'change_screen'),(raw,'level_screen')]
        full=all(state(r,f)!='unavailable' for r,f in needed)
        # Direction and distance to nominal target, not historical mean.
        direction='unavailable'; band='unavailable'; trend='unavailable'; cal_ci='unavailable'
        signed=before_signed=np.nan
        if cov is not None:
            if finite(cov.mean_window):
                signed=cov.mean_window-target
                direction='overcoverage' if signed>1e-12 else 'undercoverage' if signed< -1e-12 else 'at_target'
                band='outside_candidate_band' if abs(signed)>=covmargin-1e-12 else 'inside_candidate_band'
            if finite(cov.mean_before,cov.mean_window):
                before_signed=cov.mean_before-target
                change=abs(signed)-abs(before_signed)
                trend='toward_target' if change< -1e-12 else 'away_from_target' if change>1e-12 else 'unchanged_distance'
            lo,hi=cov.level_ci90_low,cov.level_ci90_high
            if finite(lo,hi):
                cal_ci=('equivalent' if lo>target-covmargin and hi<target+covmargin else
                        'undercoverage_beyond_margin' if hi<target-covmargin else
                        'overcoverage_beyond_margin' if lo>target+covmargin else 'uncertain')
        # Width is descriptive; its marginal extremeness is not an independent health verdict.
        width_context=state(wx,'level_screen')
        if width_context=='unusually_high':
            width_note='wider_than_difficulty_reference'
        elif width_context=='unusually_low':
            width_note='narrower_than_difficulty_reference'
        elif width_context=='within_reference_limits':
            width_note='within_difficulty_reference'
        else: width_note='context_unavailable'
        for factor in factors:
            margin=factor*sd; lo,hi=adj.change_ci90_low,adj.change_ci90_high
            ni='unavailable'
            if finite(lo,hi,margin) and margin>0:
                ni='noninferior' if hi<margin else 'meaningful_deterioration' if lo>margin else 'uncertain'
            # Primary visual is a descriptive two-axis score/difficulty summary, NOT final alert verdict.
            if concern and dup: color='Combined concern'
            elif concern and state(diff,'change_screen')!='unavailable': color='Performance concern'
            elif full and not concern and dup and rawup: color='Possible difficulty explanation'
            elif full and not concern and not dup and not rawup: color='No strong score evidence'
            else: color='Inconclusive'
            rows.append(dict(assessment_window_days=w,method=method,episode_id=eid,block_length=block,phase=phase,
                margin_ref_sd=factor,adjusted_margin=margin,adjusted_level_high=alevel,adjusted_change_high=achg,
                persistence_high=persist,adjusted_screen_concern=concern,raw_score_concern=rawup,
                difficulty_increase=dup,difficulty_level_high=dlevel,screening_complete=full,
                adjusted_noninferiority=ni,coverage_direction=direction,coverage_signed_deviation=signed,
                coverage_signed_before=before_signed,coverage_candidate_band=band,coverage_target_trend=trend,
                coverage_historical_level=state(cov,'level_screen'),coverage_historical_change=state(cov,'change_screen'),
                coverage_deviation_historical_level=state(dev,'level_screen'),coverage_equivalence=cal_ci,
                width_historical_level=state(width,'level_screen'),width_historical_change=state(width,'change_screen'),
                width_adjusted_level=width_context,width_adjusted_change=state(wx,'change_screen'),width_context_note=width_note,
                score_difficulty_summary=color,ground_truth_status='UNVERIFIED'))
    out=pd.DataFrame(rows)
    if prior is not None:
        out=out.merge(prior,on=['method','episode_id'],how='left',validate='many_to_one')
    return out


def consistency(ev):
    # Verify across all episodes/phases/windows with matching durations and block lengths.
    q=ev.dropna(subset=['reference_level_low','reference_level_high'])
    a=q.groupby(['metric','window_days','block_length']).agg(n=('reference_level_high','size'),
        low_min=('reference_level_low','min'),low_max=('reference_level_low','max'),
        high_min=('reference_level_high','min'),high_max=('reference_level_high','max')).reset_index()
    a['consistent']=np.isclose(a.low_min,a.low_max,rtol=0,atol=1e-12)&np.isclose(a.high_min,a.high_max,rtol=0,atol=1e-12)
    return a


def run(args):
    conf=json.loads(args.config.read_text()); root=base.resolve(args.config.resolve().parent,conf['output_root'])
    d,ref,e=base.load_inputs(conf,root)
    blocks=base.parse_numbers(args.blocks,int); windows=base.parse_numbers(args.windows,int); factors=base.parse_numbers(args.margins,float)
    if not blocks or min(blocks)<1 or not windows or min(windows)<1 or not factors or min(factors)<=0 or not np.isfinite(factors).all() or args.reps<1000 or args.min_ci_days<2 or args.seed<0:
        raise ValueError('Invalid experimental settings')
    target=float(conf['evidence'].get('coverage_target',.8)); cm=float(conf['evidence'].get('coverage_deviation',.08) if args.coverage_margin is None else args.coverage_margin)
    if not 0<cm<min(target,1-target): raise ValueError('Invalid coverage margin')
    args.alpha=.05
    for sub in ['tables','figures','reports']:
        (root/sub).mkdir(parents=True,exist_ok=True)
    old=root/'tables'/'experiment_15f_episode_metric_evidence.csv'
    if old.exists(): consistency(pd.read_csv(old)).to_csv(root/'tables'/'experiment_15f1_old_level_threshold_audit.csv',index=False)
    d,ref,fit=width_adjustment(d,ref,int(conf['evidence'].get('min_regime_days',15)))
    fit.to_csv(root/'tables'/'experiment_15f1_width_reference_fit.csv',index=False)
    if 'width_excess' in d: base.METRICS=list(dict.fromkeys(base.METRICS+['width_excess']))
    base.reference_distributions=reference_distributions
    all_ev=[]
    for w in windows:
        c=copy.deepcopy(conf); c['evidence']['pre_days']=w; c['evidence']['post_days']=w
        ev=base.analyze(d,ref,e,c,args,blocks); ev.insert(0,'assessment_window_days',w); all_ev.append(ev)
    ev=pd.concat(all_ev,ignore_index=True); ev.to_csv(root/'tables'/'experiment_15f1_metric_evidence.csv',index=False)
    audit=consistency(ev); audit.to_csv(root/'tables'/'experiment_15f1_corrected_level_threshold_audit.csv',index=False)
    assert audit.consistent.all(), 'Absolute level limits differ for matched durations'
    prior=e[['method','episode_id','episode_category']].rename(columns={'episode_category':'original_15e_category'}) if 'episode_category' in e else None
    z=decompose(ev,ref,target,cm,factors,prior); z.to_csv(root/'tables'/'experiment_15f1_episode_evidence_UNVERIFIED.csv',index=False)
    b=min(blocks,key=lambda x:abs(x-6)); f=min(factors,key=lambda x:abs(x-.5))
    q=z[(z.phase=='during')&(z.block_length==b)&np.isclose(z.margin_ref_sd,f)].copy()
    cats=['Performance concern','Possible difficulty explanation','Combined concern','No strong score evidence','Inconclusive']
    colors=['#D55E00','#0072B2','#8B5CF6','#009E73','#999999']
    counts=pd.crosstab(q.assessment_window_days,q.score_difficulty_summary).reindex(columns=cats,fill_value=0)
    counts.to_csv(root/'tables'/'experiment_15f1_primary_summary_counts.csv'); print(counts.to_string()); print('Level audit: all matched groups consistent:',len(audit))
    ax=counts.plot.bar(stacked=True,color=colors,figsize=(10,5),rot=0)
    for container in ax.containers:
        ax.bar_label(container, labels=[str(int(v)) if v > 0 else '' for v in container.datavalues], label_type='center', color='white', fontsize=11, fontweight='bold')
    totals=counts.sum(axis=1)
    for i,total in enumerate(totals):
        ax.text(i,total+0.35,f'Total: {int(total)}',ha='center',va='bottom',fontsize=10)
    ax.set_ylim(0,max(1,totals.max())*1.14)
    ax.set_ylabel('Detector-specific episodes'); ax.set_xlabel('Pre/post window (days)')
    ax.set_title('15f.1 — exploratory score/difficulty summary (not final health verdict)')
    ax.legend(loc='upper left',bbox_to_anchor=(1,1))
    ax.figure.tight_layout(); ax.figure.savefig(root/'figures'/'experiment_15f1_score_difficulty_summary.png',dpi=180); plt.close(ax.figure)
    for w,g in q.groupby('assessment_window_days'):
        g=g.sort_values(['method','episode_id']); cols=['adjusted_level_high','adjusted_change_high','persistence_high','difficulty_increase','raw_score_concern']
        mat=g[cols].astype(int).to_numpy(); extra=np.column_stack([
            g.coverage_candidate_band.map({'outside_candidate_band':1,'inside_candidate_band':0}).fillna(-1),
            g.width_adjusted_level.map({'unusually_high':1,'unusually_low':1,'within_reference_limits':0}).fillna(-1),
            g.adjusted_noninferiority.map({'meaningful_deterioration':1,'noninferior':0,'uncertain':-1,'unavailable':-1}).fillna(-1)])
        # Mark unavailable screening cells rather than treating missing as negative evidence.
        lookup=ev[(ev.assessment_window_days==w)&(ev.phase=='during')&(ev.block_length==b)].set_index(['method','episode_id','metric'])
        for i,r in enumerate(g.itertuples()):
            for j,(m,k) in enumerate([('score_excess','level_screen'),('score_excess','change_screen'),('p90_exceedance','level_screen'),('difficulty','change_screen'),('score','level_screen')]):
                if (r.method,r.episode_id,m) not in lookup.index or lookup.loc[(r.method,r.episode_id,m),k]=='unavailable': mat[i,j]=-1
        cells=np.c_[mat,extra].astype(int)
        fig,ax=plt.subplots(figsize=(12,max(5,len(g)*.32)))
        im=ax.imshow(cells,aspect='auto',cmap=ListedColormap(['#999999','#e8eef3','#D55E00']),norm=BoundaryNorm([-1.5,-.5,.5,1.5],3))
        for i,j in np.ndindex(cells.shape):
            value=cells[i,j]
            ax.text(j,i,str(value),ha='center',va='center',fontsize=9,color='white' if value==1 else '#222222',fontweight='medium')
        ax.set_yticks(range(len(g)),g.episode_id)
        ax.set_xticks(range(8),['Adjusted level','Adjusted change','P90 persistence','Difficulty increase','Raw score concern','Coverage outside band','Adjusted width unusual','Practical deterioration'],rotation=35,ha='right')
        ax.set_title(f'{w}d evidence decomposition (1 = flag; 0 = no flag; -1 = uncertain/unavailable)')
        fig.tight_layout(); fig.savefig(root/'figures'/f'experiment_15f1_evidence_heatmap_{w}d.png',dpi=180); plt.close(fig)
    (root/'reports'/'experiment_15f1_report.txt').write_text('Exploratory extension, not a validated classifier. Level simulations depend only on duration/block/seed and common reference rows; change simulations retain original paired-window construction. Old files unchanged. Practical intervals retain 15f residual assumptions and minimum sample safeguard. Width adjustment uses reference difficulty terciles, not a causal or validated sharpness metric; unsupported difficulty days make adjusted width unavailable. Coverage is mean daily fraction, signed versus nominal target; candidate band is not an established acceptance criterion. Historical change, target distance and equivalence remain distinct. Score/difficulty summaries do not adjudicate calibration/width alerts; review independent evidence columns. No selection or multiplicity correction, no independent labels.\n')
    print('Outputs in shared tables, figures and reports:',root)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--config',type=Path,required=True); p.add_argument('--windows',default='7,14'); p.add_argument('--blocks',default='3,6,12'); p.add_argument('--margins',default='0.2,0.5,0.8'); p.add_argument('--reps',type=int,default=10000); p.add_argument('--seed',type=int,default=42); p.add_argument('--min-ci-days',type=int,default=7); p.add_argument('--coverage-margin',type=float,default=None); run(p.parse_args())
