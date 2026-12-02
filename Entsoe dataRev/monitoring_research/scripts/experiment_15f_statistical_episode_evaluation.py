#!/usr/bin/env python3
"""Experiment 15f: exploratory reference bootstrap + practical-margin evaluation.

Reads saved 15e v2 evidence only. Does not fit forecasts or detectors, change episode
boundaries, or infer verified false alarms. See generated report for assumptions.
Requires numpy, pandas, matplotlib. Python 3.9+.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

CATEGORIES = ['Performance concern supported', 'Possibly difficulty-driven',
              'No strong supporting evidence', 'Inconclusive / mixed evidence']
COLORS = ['#D55E00', '#0072B2', '#009E73', '#999999']
METRICS = ['score', 'score_excess', 'difficulty', 'coverage', 'width', 'p90_exceedance']


def stationary_indices(rng, repetitions, length, population, block):
    """Politis–Romano circular resampling; mean geometric block length = block."""
    if population < 1 or length < 1 or block < 1:
        raise ValueError('Positive population, length and block length required')
    ix = np.empty((repetitions, length), dtype=np.int32)
    ix[:, 0] = rng.integers(population, size=repetitions)
    for t in range(1, length):
        restart = rng.random(repetitions) < 1.0 / block
        ix[:, t] = np.where(restart, rng.integers(population, size=repetitions),
                            (ix[:, t-1] + 1) % population)
    return ix


def bounds(x, alpha):
    return tuple(float(v) for v in np.quantile(x, [alpha/2, 1-alpha/2]))


def complete(x):
    return len(x) > 0 and np.isfinite(np.asarray(x, dtype=float)).all()


def direction(value, lo, hi):
    if not np.isfinite([value, lo, hi]).all():
        return 'unavailable'
    if value > hi:
        return 'unusually_high'
    if value < lo:
        return 'unusually_low'
    return 'within_reference_limits'


def resolve(base, path):
    p = Path(path).expanduser()
    return p if p.is_absolute() else (base / p).resolve()


def parse_numbers(raw, typ):
    return sorted(set(typ(s.strip()) for s in raw.split(',') if s.strip()))


def load_inputs(conf, root):
    dp = root / 'tables' / 'experiment_15e_v2_daily_evidence.csv'
    ep = root / 'tables' / 'experiment_15e_v2_episode_evidence_UNVERIFIED.csv'
    for p in (dp, ep):
        if not p.exists():
            raise FileNotFoundError(f'Missing {p}. Run Experiment 15e v2 first.')
    d = pd.read_csv(dp, parse_dates=['date']).sort_values('date').reset_index(drop=True)
    e = pd.read_csv(ep, parse_dates=['start_date', 'end_date'])
    for cols, df, label in [(['date','score','score_excess','score_regime_p90'], d, 'daily'),
                            (['method','episode_id','start_date','end_date'], e, 'episodes')]:
        missing = set(cols) - set(df.columns)
        if missing:
            raise ValueError(f'{label} missing columns: {sorted(missing)}')
    if d.date.isna().any() or d.date.duplicated().any():
        raise ValueError('Daily dates must be valid and unique')
    d['date'] = d.date.dt.normalize()
    if not d.date.equals(pd.Series(pd.date_range(d.date.min(), d.date.max(), freq='D'), name='date')):
        raise ValueError('Daily calendar must be consecutive; do not silently bridge missing days')
    if e[['start_date','end_date']].isna().any().any() or (e.end_date < e.start_date).any():
        raise ValueError('Invalid episode dates')
    if e.duplicated(['method','episode_id']).any():
        raise ValueError('Duplicate detector episode IDs')
    for c in set(METRICS + ['score_regime_p90']) & set(d.columns):
        d[c] = pd.to_numeric(d[c], errors='coerce')
    good = np.isfinite(d.score) & np.isfinite(d.score_regime_p90)
    d['p90_exceedance'] = np.where(good, (d.score > d.score_regime_p90).astype(float), np.nan)
    for c in ['score','score_excess']:
        if not complete(d[c]):
            raise ValueError(f'Required metric {c} contains missing or nonfinite values')
    if 'coverage' in d and ((d.coverage.dropna()<0)|(d.coverage.dropna()>1)).any():
        raise ValueError('Coverage must be a fraction in [0,1], not percent')
    ref_end = pd.Timestamp(conf['reference_end'])
    eval_start = pd.Timestamp(conf['evaluation_start'])
    if eval_start <= ref_end:
        raise ValueError('Reference and evaluation periods overlap')
    ref = d[d.date <= ref_end].copy()
    if len(ref) < 30:
        raise ValueError('At least 30 reference days required for this exploratory analysis')
    if len(e) and ((e.start_date < eval_start)|(e.end_date > d.date.max())).any():
        raise ValueError('Episode outside saved evaluation calendar')
    return d, ref, e


def reference_diagnostics(ref, metrics):
    rows = []
    for metric in metrics:
        x = ref[metric]
        mid = len(x)//2
        row = dict(metric=metric, n_days=len(x), n_finite=int(np.isfinite(x).sum()),
                   mean=x.mean(), std=x.std(ddof=1), first_half_mean=x.iloc[:mid].mean(),
                   second_half_mean=x.iloc[mid:].mean(), first_half_std=x.iloc[:mid].std(),
                   second_half_std=x.iloc[mid:].std())
        for lag in range(1, 15):
            row[f'acf_lag_{lag}'] = x.autocorr(lag) if len(x)>lag else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def reference_distributions(ref, metrics, npre, ngap, nwin, block, reps, seed, target):
    """Matched contiguous pre/gap/window statistics under the fitted reference null.

    Regime baselines/P90s are treated as fixed, conditional on saved 15e fit.
    Reuses common bootstrap indices across metrics to preserve cross-metric structure.
    """
    length = npre + ngap + nwin
    if not npre or not nwin:
        return {}
    rng = np.random.default_rng(np.random.SeedSequence([seed, 100, npre, ngap, nwin, block]))
    ix = stationary_indices(rng, reps, length, len(ref), block)
    results = {}
    for metric in metrics:
        x = ref[metric].to_numpy(float)
        if not complete(x):
            continue
        pre = x[ix[:, :npre]].mean(axis=1)
        cur = x[ix[:, npre+ngap:]].mean(axis=1)
        results[metric] = (cur-pre, cur)
        if metric == 'coverage':
            results['coverage_abs_from_target'] = (np.abs(cur-target)-np.abs(pre-target), np.abs(cur-target))
    return results


def residual_change_ci(pre, cur, block, reps, alpha, indices, min_days):
    """Exploratory basic bootstrap CI, fixed two-segment mean-shift model.

    Pool segment-centered residuals in time order; assume a common stationary weakly
    dependent residual process. Resample jointly across metrics using shared indices.
    Not selection-adjusted and not a formal post-detection test.
    """
    if (indices is None or min(len(pre), len(cur)) < max(min_days, 2*block)
            or not complete(pre) or not complete(cur)):
        return np.nan, np.nan
    pre, cur = np.asarray(pre), np.asarray(cur)
    residual = np.r_[pre-pre.mean(), cur-cur.mean()]
    if np.std(residual) <= np.finfo(float).eps:
        return np.nan, np.nan  # avoid falsely precise intervals from degenerate samples
    diff = residual[indices[:, len(pre):]].mean(axis=1) - residual[indices[:, :len(pre)]].mean(axis=1)
    observed = cur.mean()-pre.mean()
    ql, qu = np.quantile(diff, [alpha, 1-alpha])
    return float(observed-qu), float(observed-ql)


def level_ci(cur, block, reps, alpha, seed, min_days):
    """Basic stationary-bootstrap CI for episode mean daily coverage."""
    if len(cur) < max(min_days, 2*block) or not complete(cur):
        return np.nan, np.nan
    x = np.asarray(cur, float)
    if np.std(x) <= np.finfo(float).eps:
        return np.nan, np.nan
    ix = stationary_indices(np.random.default_rng(seed), reps, len(x), len(x), block)
    noise = (x[ix]-x.mean()).mean(axis=1)
    ql,qu = np.quantile(noise,[alpha,1-alpha])
    return float(x.mean()-qu), float(x.mean()-ql)


def analyze(d, ref, episodes, conf, args, blocks):
    params = conf['evidence']
    pre_days, post_days = int(params['pre_days']), int(params['post_days'])
    target = float(params.get('coverage_target',.8))
    metrics = [m for m in METRICS if m in d]
    cache = {}
    evidence = []
    for block in blocks:
        for ie, e in enumerate(episodes.itertuples(index=False)):
            st, ed = e.start_date, e.end_date
            pre = d[(d.date >= st-pd.Timedelta(days=pre_days)) & (d.date < st)]
            during = d[d.date.between(st, ed)]
            after = d[(d.date > ed) & (d.date <= ed+pd.Timedelta(days=post_days))]
            for phase, cur, gap in [('during',during,0), ('after',after,len(during)),
                                    ('during_plus_after_15e',pd.concat([during,after]),0)]:
                # Third phase reproduces 15e timing, isolating the effect of replacing rules.
                np_, nc = len(pre), len(cur)
                key = (np_, gap, nc, block)
                if key not in cache:
                    cache[key] = reference_distributions(ref, metrics, np_, gap, nc, block,
                                                         args.reps, args.seed, target)
                distributions = cache[key]
                # Inference only for the primary contiguous before/during contrast.
                # Recovery and original combined window are descriptive screens only.
                ci_indices = None
                if phase == 'during' and min(np_, nc) >= max(args.min_ci_days,2*block):
                    ci_indices = stationary_indices(np.random.default_rng(np.random.SeedSequence(
                        [args.seed,200,block,ie])),args.reps,np_+nc,np_+nc,block)
                for metric in metrics + (['coverage_abs_from_target'] if 'coverage' in metrics else []):
                    base_metric = 'coverage' if metric=='coverage_abs_from_target' else metric
                    a,b = pre[base_metric].to_numpy(float),cur[base_metric].to_numpy(float)
                    before = float(a.mean()) if complete(a) else np.nan
                    value = float(b.mean()) if complete(b) else np.nan
                    if metric == 'coverage_abs_from_target':
                        before, value = abs(before-target), abs(value-target)
                    delta = value-before
                    dlo,dhi,llo,lhi = (np.nan,)*4
                    if metric in distributions:
                        ds,ls = distributions[metric]
                        dlo,dhi = bounds(ds,args.alpha)
                        llo,lhi = bounds(ls,args.alpha)
                    cl,ch,vl,vh = (np.nan,)*4
                    if phase=='during' and metric in ['score','score_excess','difficulty']:
                        cl,ch = residual_change_ci(a,b,block,args.reps,args.alpha,ci_indices,args.min_ci_days)
                    if phase=='during' and metric=='coverage':
                        vl,vh = level_ci(b,block,args.reps,args.alpha,
                            np.random.SeedSequence([args.seed,300,block,ie]),args.min_ci_days)
                    evidence.append(dict(method=e.method,episode_id=e.episode_id,start_date=st,end_date=ed,
                        phase=phase,block_length=block,metric=metric,pre_days=np_,window_days=nc,
                        complete_pre=bool(complete(a)),complete_window=bool(complete(b)),
                        mean_before=before,mean_window=value,change=delta,
                        reference_change_low=dlo,reference_change_high=dhi,
                        reference_level_low=llo,reference_level_high=lhi,
                        change_screen=direction(delta,dlo,dhi),level_screen=direction(value,llo,lhi),
                        change_ci90_low=cl,change_ci90_high=ch,level_ci90_low=vl,level_ci90_high=vh))
                # Free potentially large resampling distributions after this use? Cached
                # arrays are only reps-long summaries, not the full index matrices.
    return pd.DataFrame(evidence)


def category(g, margins, coverage_target, coverage_margin, use_ci):
    by = {r.metric:r for r in g.itertuples(index=False)}
    raw, adj, persist = by['score'],by['score_excess'],by['p90_exceedance']
    difficulty = by.get('difficulty')
    cov, covdev = by.get('coverage'), by.get('coverage_abs_from_target')
    width = by.get('width')
    high = 'unusually_high'; unavailable = 'unavailable'
    raw_high = raw.change_screen==high or raw.level_screen==high
    raw_change_high = raw.change_screen==high
    adj_high = adj.change_screen==high or adj.level_screen==high or persist.level_screen==high
    difficulty_up = difficulty is not None and difficulty.change_screen==high
    coverage_unusual = covdev is not None and (covdev.level_screen==high or covdev.mean_window>=coverage_margin)
    width_unusual = width is not None and (width.level_screen in [high,'unusually_low'] or width.change_screen in [high,'unusually_low'])
    # Coverage magnitude is diagnostic, not validated statistical miscalibration.
    needed = [raw,adj,persist] + [r for r in [difficulty,covdev,width] if r is not None]
    enough = all(r.change_screen!=unavailable and r.level_screen!=unavailable for r in needed)
    def ni(r):
        margin = margins.get(r.metric,np.nan)
        if not np.isfinite([r.change_ci90_high,margin]).all() or margin<=0:
            return 'unavailable'
        if r.change_ci90_high < margin:
            return 'noninferior'
        if r.change_ci90_low > margin:
            return 'meaningful_deterioration'
        return 'uncertain'
    raw_ni,adj_ni = ni(raw),ni(adj)
    cov_eq = 'not_configured' if cov is None else 'unavailable'
    if cov is not None and np.isfinite([cov.level_ci90_low,cov.level_ci90_high]).all():
        cov_eq = ('equivalent' if cov.level_ci90_low>coverage_target-coverage_margin and
                  cov.level_ci90_high<coverage_target+coverage_margin else 'not_established')
    if adj_high or (use_ci and adj_ni=='meaningful_deterioration'):
        result,reason = CATEGORIES[0], 'adjusted-score change/level, P90 frequency or practical deterioration concern'
    elif not enough or coverage_unusual or width_unusual:
        result,reason = CATEGORIES[3], 'missing screening evidence or separate coverage/width concern'
    elif use_ci and cov_eq not in ['equivalent','not_configured']:
        result,reason = CATEGORIES[3], 'coverage equivalence not established'
    elif raw_change_high and difficulty_up and not adj_high and (not use_ci or adj_ni=='noninferior'):
        result,reason = CATEGORIES[1], 'unusual raw-loss and difficulty increases; adjusted evidence compatible with difficulty explanation'
    elif not raw_high and not adj_high and (not use_ci or (raw_ni=='noninferior' and adj_ni=='noninferior')):
        result,reason = CATEGORIES[2], 'no unusual score deterioration; practical noninferiority additionally required in C'
    else:
        result,reason = CATEGORIES[3], 'mixed evidence or practical noninferiority not established'
    return dict(episode_category=result,reason=reason,raw_noninferiority=raw_ni,
                adjusted_noninferiority=adj_ni,coverage_equivalence=cov_eq,
                raw_screen_concern=bool(raw_high),adjusted_screen_concern=bool(adj_high),
                difficulty_increase=bool(difficulty_up),coverage_context_concern=bool(coverage_unusual),
                width_context_concern=bool(width_unusual),screening_complete=bool(enough))


def classify_all(evidence, episodes, ref, conf, args, margins):
    rows = []
    sd = {m:float(ref[m].std(ddof=1)) for m in ['score','score_excess']}
    target = float(conf['evidence'].get('coverage_target',.8))
    cov_margin = args.coverage_margin if args.coverage_margin is not None else float(conf['evidence'].get('coverage_deviation',.08))
    if not 0 < cov_margin < min(target,1-target):
        raise ValueError('Coverage margin must be positive and fit within [0,1] about target')
    for (method,eid,block,phase),g in evidence.groupby(['method','episode_id','block_length','phase'],sort=False):
        if phase=='after':
            continue
        key = dict(method=method,episode_id=eid,block_length=block,phase=phase)
        for approach, factors in [('B_reference_screen',[np.nan]),('C_screen_plus_practical_test',margins if phase=='during' else [])]:
            for factor in factors:
                ms={m:factor*s for m,s in sd.items()} if np.isfinite(factor) else {}
                row=category(g,ms,target,cov_margin,approach.startswith('C'))
                rows.append(dict(**key,approach=approach,margin_ref_sd=factor,
                                 score_margin=ms.get('score',np.nan),adjusted_margin=ms.get('score_excess',np.nan),
                                 coverage_margin=cov_margin,**row,ground_truth_status='UNVERIFIED'))
    for e in episodes.itertuples(index=False):
        old = getattr(e,'episode_category','')
        rows.append(dict(method=e.method,episode_id=e.episode_id,block_length=0,
            phase='during_plus_after_15e',approach='A_original_15e',margin_ref_sd=np.nan,
            episode_category=old if old in CATEGORIES else 'Original category unavailable',
            reason='Read unchanged from saved 15e episode CSV',ground_truth_status='UNVERIFIED'))
    return pd.DataFrame(rows)


def summarize(c):
    index=['approach','phase','block_length','margin_ref_sd','method']
    return (c.groupby(index+['episode_category'],dropna=False).size().rename('episodes')
              .reset_index())


def stacked(ax, table, title):
    table=table.reindex(columns=CATEGORIES,fill_value=0)
    bottom=np.zeros(len(table))
    for c,color in zip(CATEGORIES,COLORS):
        y=table[c].to_numpy()
        ax.bar(np.arange(len(table)),y,bottom=bottom,color=color,label=c,width=.72)
        for i,v in enumerate(y):
            if v: ax.text(i,bottom[i]+v/2,str(int(v)),ha='center',va='center',fontsize=8,color='black' if color=='#999999' else 'white')
        bottom+=y
    ax.set_xticks(np.arange(len(table)),table.index,rotation=25,ha='right')
    ax.set_title(title,fontsize=10)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True));ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    ax.set_ylabel('Episode count')


def figures(evidence, classifications, diag, episodes, root, block, margin, alpha, window):
    figdir=root/'figures';figdir.mkdir(parents=True,exist_ok=True)
    # Three approaches plus matched-window B: separate effects of timing and rules.
    a=classifications[classifications.approach=='A_original_15e']
    b=classifications[(classifications.approach=='B_reference_screen')&(classifications.block_length==block)]
    c=classifications[(classifications.approach=='C_screen_plus_practical_test')&(classifications.block_length==block)&np.isclose(classifications.margin_ref_sd,margin)]
    methods=sorted(episodes.method.unique())
    fig,axs=plt.subplots(1,4,figsize=(17,5.3),sharey=True)
    panels=[(a,'A: original 15e'),(b[b.phase=='during_plus_after_15e'],'B: combined episode + follow-up'),
            (b[b.phase=='during'],'B: episode only'),(c,f'C: episode only, margin {margin:g} SD')]
    for ax,(sub,title) in zip(axs,panels):
        stacked(ax,pd.crosstab(sub.method,sub.episode_category).reindex(methods,fill_value=0),title)
    handles,labels=axs[-1].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.045))
    fig.suptitle(f'15f — Exploratory episode evaluation (mean bootstrap block {block} days)')
    fig.text(.5,.015,'Not verified event labels or false-positive rates. C uses illustrative practical margins.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.18,1,.93));fig.savefig(figdir/f'experiment_15f_approach_comparison_{window}d.png',dpi=180);plt.close(fig)
    # Duration-matched persistence screen, one point per episode.
    p=evidence[(evidence.phase=='during')&(evidence.block_length==block)&(evidence.metric=='p90_exceedance')].copy()
    fig,ax=plt.subplots(figsize=(10,5.5))
    threshold=p.groupby('window_days').reference_level_high.first().sort_index()
    ax.plot(threshold.index,100*threshold.values,'o--',color='black',label=f'Bootstrap upper P{100*(1-alpha/2):g} at observed durations')
    for m,g in p.groupby('method'):
        ax.scatter(g.window_days,100*g.mean_window,label=m,alpha=.8)
    ax.axhline(50,color='0.5',ls=':',label='Original 50% rule (different assessment timing)')
    ax.set(xlabel='Episode duration (calendar days)',ylabel='Days above reference-regime P90 (%)',title='15f — Persistence compared with duration-matched reference limits')
    ax.grid(alpha=.2);ax.legend(fontsize=8);fig.tight_layout();fig.savefig(figdir/f'experiment_15f_persistence_limits_{window}d.png',dpi=180);plt.close(fig)
    # Observed adjusted-score changes and actual-window approximate CIs.
    q=evidence[(evidence.phase=='during')&(evidence.block_length==block)&(evidence.metric=='score_excess')].copy()
    q=q.merge(c[['method','episode_id','adjusted_margin','episode_category']],on=['method','episode_id'],how='left',validate='one_to_one')
    q=q.sort_values(['method','start_date']).reset_index(drop=True)
    fig,ax=plt.subplots(figsize=(11,max(5,.32*len(q)+2)))
    for i,r in q.iterrows():
        valid=np.isfinite([r.change_ci90_low,r.change_ci90_high]).all()
        if valid:
            ax.hlines(i,r.change_ci90_low,r.change_ci90_high,color='#0072B2',lw=2)
        ax.scatter(r.change,i,marker='o' if valid else 'x',color='#0072B2' if valid else '#777777',zorder=3)
    ms=q.adjusted_margin.dropna()
    if len(ms): ax.axvline(ms.iloc[0],color='#D55E00',ls='--',label='Illustrative upper practical margin')
    ax.axvline(0,color='0.5',ls=':',label='No change')
    ax.set_yticks(range(len(q)),[f'{r.episode_id} ({r.window_days}d)' for r in q.itertuples()]);ax.invert_yaxis()
    ax.set_xlabel('Adjusted forecast-loss change: during minus before (original units)')
    ax.set_title('15f — Observed changes and approximate 90% confidence intervals')
    ax.legend(fontsize=8);ax.grid(axis='x',alpha=.2)
    fig.text(.5,.015,'× = insufficient/degenerate data for interval. Intervals are exploratory and not selection-adjusted.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.045,1,1));fig.savefig(figdir/f'experiment_15f_adjusted_change_intervals_{window}d.png',dpi=180);plt.close(fig)
    # Sensitivity of C counts to candidate block lengths and margins.
    cs=classifications[classifications.approach=='C_screen_plus_practical_test']
    s=pd.crosstab([cs.block_length,cs.margin_ref_sd],cs.episode_category).reindex(columns=CATEGORIES,fill_value=0)
    s.index=[f'{int(b)}d / {m:g} SD' for b,m in s.index]
    fig,ax=plt.subplots(figsize=(12,6));stacked(ax,s,'15f — Practical-margin and expected block-length sensitivity')
    ax.set_xlabel('Mean bootstrap block / illustrative margin');ax.legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.22),ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.1,1,1));fig.savefig(figdir/f'experiment_15f_sensitivity_{window}d.png',dpi=180);plt.close(fig)
    # Basic ACF diagnostic, not a proof of stationarity.
    fig,ax=plt.subplots(figsize=(10,5.5))
    for r in diag.itertuples(index=False):
        ax.plot(range(1,15),[getattr(r,f'acf_lag_{k}') for k in range(1,15)],marker='.',label=r.metric)
    ax.axhline(0,color='0.5',ls=':');ax.set(xlabel='Lag (days)',ylabel='Sample autocorrelation',title='15f — Reference indicator temporal dependence (diagnostic)')
    ax.legend(fontsize=8);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(figdir/f'experiment_15f_reference_acf_{window}d.png',dpi=180);plt.close(fig)


def run_single(args, window):
    conf=json.loads(args.config.read_text())
    input_root=resolve(args.config.resolve().parent,conf['output_root'])
    root=input_root
    conf=copy.deepcopy(conf)
    conf['evidence']['pre_days']=window
    conf['evidence']['post_days']=window
    for sub in ['tables','figures','reports']:(root/sub).mkdir(parents=True,exist_ok=True)
    blocks=parse_numbers(args.blocks,int);margins=parse_numbers(args.margins,float)
    if not blocks or min(blocks)<1 or not margins or min(margins)<=0 or not np.isfinite(margins).all():
        raise ValueError('Positive block lengths and finite positive candidate margins required')
    if args.reps<1000 or not 0<args.alpha<.5 or args.min_ci_days<2 or args.seed<0:
        raise ValueError('Require >=1000 replications, 0<alpha<0.5, min_ci_days>=2, nonnegative seed')
    if args.alpha != .05:
        raise ValueError('This first implementation fixes alpha=.05 because output names specify 90% CIs')
    primary_block=min(blocks,key=lambda b:abs(b-6));primary_margin=min(margins,key=lambda m:abs(m-.5))
    d,ref,e=load_inputs(conf,input_root)
    if e.empty:
        raise ValueError('No episodes to evaluate')
    diag=reference_diagnostics(ref,[m for m in METRICS if m in ref])
    evidence=analyze(d,ref,e,conf,args,blocks)
    c=classify_all(evidence,e,ref,conf,args,margins)
    evidence.insert(0,"assessment_window_days",window)
    c.insert(0,"assessment_window_days",window)
    counts=summarize(c)
    counts.insert(0,"assessment_window_days",window)
    diag.to_csv(root/'tables'/f'experiment_15f_reference_diagnostics_{window}d.csv',index=False)
    evidence.to_csv(root/'tables'/f'experiment_15f_episode_metric_evidence_{window}d.csv',index=False)
    c.to_csv(root/'tables'/f'experiment_15f_episode_classifications_UNVERIFIED_{window}d.csv',index=False)
    counts.to_csv(root/'tables'/f'experiment_15f_classification_counts_{window}d.csv',index=False)
    figures(evidence,c,diag,e,root,primary_block,primary_margin,args.alpha,window)
    report=f'''# Experiment 15f — exploratory statistical episode evaluation

Configured pre/post window: {window} days. A remains the original saved 15e baseline, regardless of window. B combined windows reproduce original timing only when the configured window matches 15e.

Reference days: {len(ref)}; original detector-specific episodes: {len(e)}. Saved 15e inputs and original outputs are unchanged.
Bootstrap replications: {args.reps}; expected block lengths: {blocks}; standardized candidate margins: {margins}; seed: {args.seed}.
Primary visualization: {primary_block} days / {primary_margin} reference SD (illustrative, not optimized).

A uses the saved 15e categories. B applies duration-matched central 95% reference fluctuation limits, including a P97.5 upper screen for P90 frequency, to both original combined windows and episode-only windows. After-episode windows are screened separately against pre-episode levels; missing follow-up is not fabricated. C adds approximate 90% confidence intervals and one-sided noninferiority for score/adjusted score, plus two-sided coverage equivalence where available. Categories are exploratory rules, not rules specified by the source papers. Orange is a historical performance concern or practical adjusted-score deterioration, not proven model degradation. Blue is a possible difficulty explanation, not causality. Green means no strong score evidence under the rules, not a verified false detection. Coverage/width concerns are contextual and can block blue/green. No benchmark-specific inference or full trigger-specific adjudication is implemented here.

Reference bootstrap samples use jointly resampled daily rows and fixed 15e reference-regime medians/P90s. Reference limits estimate ordinary window variability, NOT confidence intervals for observed episode changes. The fitted baseline may not be healthy or stationary; ACF and split summaries are diagnostics only. Reference estimation uncertainty and detector selection are not accounted for. Multiple correlated metrics/episodes and exploratory OR rules are not calibrated for familywise error. The reference screening thresholds are not p-values or validated error rates. Durations can vary and after-windows can be truncated at the dataset end.

For C, contiguous pre/during residuals centered separately by period are pooled and resampled in time order. The approximate basic CI assumes a two-segment mean-shift model with a common stationary weakly dependent residual process. Fixed episode boundaries and fitted adjustment are treated as given. No interval is produced if either segment has fewer than max({args.min_ci_days}, 2 x expected block length) days or residuals are degenerate. Coverage uses an episode-level mean of daily fractions with an analogous within-episode bootstrap; this is not target-count-weighted and not a sequential calibration test. The existing coverage margin is retained as a candidate unless explicitly overridden. CI90 denotes central 90% bounds, with the upper endpoint used as the one-sided 95% noninferiority bound. Candidate score margins are multiples of reference daily SD, not universally meaningful effect sizes. A 12-day block can make inference unavailable with a 14-day pre-window, by design. No CI for post or combined window: these are descriptive comparisons only.

The 25 historical episodes are detector-selected, overlapping and not independent. Neither these approximate intervals nor screening rules are formal post-selection tests. Validate the entire pipeline using independent normal/event windows, held-out data or controlled scenarios before claiming inferential error control, false-positive rates or generalization. Do not select settings by maximizing blue/orange categories.

Sources: Politis & Romano (1994), The stationary bootstrap; Lakens (2017), Equivalence tests: A practical primer. The application-specific bootstrap CI, classifications and practical margins are proposed extensions, not directly validated by either paper.
'''
    (root/'reports'/f'experiment_15f_report_{window}d.md').write_text(report)
    print(f'15f {window}d complete: {len(ref)} reference days, {len(e)} original detector-specific episodes')
    print('Primary display: block',primary_block,'candidate margin',primary_margin,'reference SD')
    for approach,phase in [('A_original_15e','during_plus_after_15e'),('B_reference_screen','during_plus_after_15e'),('B_reference_screen','during'),('C_screen_plus_practical_test','during')]:
        sub=c[(c.approach==approach)&(c.phase==phase)]
        if approach.startswith('B'):sub=sub[sub.block_length==primary_block]
        if approach.startswith('C'):sub=sub[(sub.block_length==primary_block)&np.isclose(sub.margin_ref_sd,primary_margin)]
        print('\n',approach,phase,sep=' ')
        print(pd.crosstab(sub.method,sub.episode_category).reindex(index=sorted(e.method.unique()),columns=CATEGORIES,fill_value=0).to_string())
    print('\nOutput:',root,'\nAll 15f outputs are exploratory; original 15e files preserved.')


    return evidence,c,counts,diag


def run(args):
    windows=parse_numbers(args.windows,int)
    if not windows or min(windows)<1:
        raise ValueError('Positive assessment windows required')
    conf=json.loads(args.config.read_text())
    root=resolve(args.config.resolve().parent,conf['output_root'])
    (root/"figures").mkdir(parents=True,exist_ok=True)
    results=[run_single(args,w) for w in windows]
    evidence=pd.concat([r[0] for r in results],ignore_index=True)
    c=pd.concat([r[1] for r in results],ignore_index=True)
    counts=pd.concat([r[2] for r in results],ignore_index=True)
    # Original A is repeated for display only, not a new experiment at each window.
    for name,df in [('episode_metric_evidence',evidence),('episode_classifications_UNVERIFIED',c),('classification_counts',counts),('reference_diagnostics',results[0][3])]:
        df.to_csv(root/'tables'/f'experiment_15f_{name}.csv',index=False)
    block=min(parse_numbers(args.blocks,int),key=lambda b:abs(b-6))
    margin=min(parse_numbers(args.margins,float),key=lambda m:abs(m-.5))
    q=c[(c.phase=='during') & (c.block_length==block) & ((c.approach=='B_reference_screen') | ((c.approach=='C_screen_plus_practical_test') & np.isclose(c.margin_ref_sd,margin)))].copy()
    comparison=q.pivot(index=['method','episode_id','approach'],columns='assessment_window_days',values='episode_category')
    comparison.columns=[f'category_{w}d' for w in comparison.columns]
    if 7 in windows and 14 in windows:
        comparison['category_changed_7_vs_14']=comparison['category_7d']!=comparison['category_14d']
    comparison.to_csv(root/'tables'/'experiment_15f_window_comparison.csv')
    table=pd.crosstab([q.approach,q.assessment_window_days],q.episode_category).reindex(columns=CATEGORIES,fill_value=0)
    table.index=[f'{a[0]} / {w}d' for a,w in table.index]
    fig,ax=plt.subplots(figsize=(10,6));stacked(ax,table,'15f — Assessment-window comparison (episode only)')
    ax.legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.22),ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.12,1,1));fig.savefig(root/'figures'/'experiment_15f_window_comparison.png',dpi=180);plt.close(fig)
    ci=evidence[(evidence.phase=='during') & (evidence.metric=='score_excess')].copy()
    ci['ci_available']=np.isfinite(ci.change_ci90_low)&np.isfinite(ci.change_ci90_high)
    availability=ci.groupby(['assessment_window_days','block_length']).ci_available.agg(['sum','count']).rename(columns={'sum':'available','count':'total'})
    availability.to_csv(root/'tables'/'experiment_15f_ci_availability.csv')
    print('\nWindow comparison (primary block and margin):\n',table.to_string())
    print('\nAdjusted-score CI availability:\n',availability.to_string())
    print('Outputs in shared tables, figures and reports:',root)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True,help='Existing Experiment 15e v2 JSON')
    p.add_argument('--windows',default='7,14',help='Pre/post assessment windows in days; episode duration unchanged')
    p.add_argument('--reps',type=int,default=10000)
    p.add_argument('--blocks',default='3,6,12',help='Mean stationary-bootstrap block lengths in days')
    p.add_argument('--margins',default='0.2,0.5,0.8',help='Exploratory score margins as multiples of reference daily SD')
    p.add_argument('--coverage-margin',type=float,default=None,help='Fraction (e.g. .08); defaults to 15e coverage deviation')
    p.add_argument('--min-ci-days',type=int,default=7)
    p.add_argument('--alpha',type=float,default=.05)
    p.add_argument('--seed',type=int,default=42)
    run(p.parse_args())
