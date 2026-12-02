#!/usr/bin/env python3
"""Experiment 15e: configurable forecast-alert evidence and optional verified-label evaluation.

Dependencies: pandas, numpy, matplotlib.
Does not train forecasts, alter inputs, infer 'false alarms' from poor correlation,
or use detector-derived evidence as independent ground truth.
Run: python3 monitoring_research/scripts/experiment_15e_configurable_alert_evaluation.py \
  --config monitoring_research/config/experiment_15e_lear.json
"""
from __future__ import annotations
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def cfg_path(base, raw):
    if not raw:
        return None
    p = Path(raw).expanduser()
    return p if p.is_absolute() else (base / p).resolve()


def ensure_fields(frame, required, source):
    missing = [k for k in required if k not in frame.columns]
    if missing:
        raise ValueError(f'{source}: missing columns {missing}. Found {list(frame.columns)}')


def read_daily(path, conf):
    raw = pd.read_csv(path)
    cols = conf['columns']
    ensure_fields(raw, [cols['date'], cols['score']], 'daily input')
    keep = {cols[k]:k for k in ['date','score','difficulty','coverage','width','benchmark_score'] if cols.get(k) and cols[k] in raw}
    # refuse silently missing explicitly configured benchmark or difficulty
    for k in ['difficulty','coverage','width','benchmark_score']:
        if cols.get(k) and cols[k] not in raw:
            if k == 'benchmark_score' and conf.get('benchmark_file'):
                continue
            raise ValueError(f'Configured {k} column {cols[k]!r} not found in daily input')
    d = raw[list(keep)].rename(columns=keep).copy()
    d['date'] = pd.to_datetime(d['date']).dt.normalize()
    if d.date.duplicated().any():
        raise ValueError('Daily input must have one row per date; aggregate upstream first.')
    d = d.sort_values('date').reset_index(drop=True)
    for c in d.columns.difference(['date']):
        d[c]=pd.to_numeric(d[c], errors='coerce')
    if d.score.isna().any():
        raise ValueError('Daily score contains nonnumeric or missing values.')
    if conf.get('benchmark_file'):
        path2 = cfg_path(conf['_base'],conf['benchmark_file'])
        b = pd.read_csv(path2)
        bs = conf.get('benchmark_columns', {'date':'date','score':'benchmark_score'})
        ensure_fields(b,[bs['date'],bs['score']],'benchmark input')
        b=b[[bs['date'],bs['score']]].rename(columns={bs['date']:'date',bs['score']:'benchmark_score'})
        b['date']=pd.to_datetime(b.date).dt.normalize()
        b['benchmark_score']=pd.to_numeric(b.benchmark_score,errors='coerce')
        if b.date.duplicated().any():
            raise ValueError('Benchmark must have one row per date.')
        if 'benchmark_score' in d:
            d=d.drop(columns='benchmark_score')
        d=d.merge(b,on='date',how='left',validate='one_to_one')
    return d


def read_alerts(path, conf, daily_dates):
    """Return RAW detector alert days and independently derived cooldown notifications.

    Do not infer raw alerts from notification==1: notification is a suppressed subset.
    Require complete date coverage after joining to the daily calendar, including
    no-alert days, so detector counts are comparable and missing dates cannot hide
    a problem. Each source row is a detector/day with raw_alert and optional signals.
    """
    original=pd.read_csv(path)
    c=conf['alert_columns']
    ensure_fields(original,[c['date'],c['method'],c['raw_alert']], 'raw alert input')
    rename={c['date']:'date',c['method']:'method',c['raw_alert']:'raw_alert'}
    for name in ['notification','signals']:
        if c.get(name) and c[name] in original.columns:
            rename[c[name]]=f'source_{name}'
    a=original.rename(columns=rename).copy()
    a['date']=pd.to_datetime(a.date).dt.normalize()
    a['method']=a.method.astype(str).str.strip()
    if a.method.eq('').any() or a.date.isna().any():
        raise ValueError('Alert rows contain empty method or date')
    a['raw_alert']=pd.to_numeric(a.raw_alert,errors='raise').astype(int)
    if not a.raw_alert.isin([0,1]).all():
        raise ValueError('raw_alert must contain only 0/1 values')
    # 15d saves a row on each raw alert day OR notification day. Collapse
    # multiple per-day/signal rows, retaining the union and trigger names.
    def signals_union(x):
        tokens={z.strip() for v in x.dropna().astype(str) for z in v.split(';') if z.strip()}
        return ';'.join(sorted(tokens))
    if 'source_signals' not in a: a['source_signals']=''
    if 'source_notification' not in a: a['source_notification']=0
    a['source_notification']=pd.to_numeric(a.source_notification,errors='coerce').fillna(0).astype(int)
    a=a.groupby(['method','date'],as_index=False).agg(raw_alert=('raw_alert','max'),
              source_notification=('source_notification','max'),
              source_signals=('source_signals',signals_union))
    methods=sorted(a.method.unique())
    if not methods: raise ValueError('No detector methods found in alert input')
    dates=pd.DatetimeIndex(pd.to_datetime(daily_dates).unique()).sort_values()
    begin=pd.Timestamp(conf['evaluation_start'])
    dates=dates[dates>=begin]
    if len(dates)==0: raise ValueError('No evaluation dates in daily data')
    # Sparse 15d alert log: missing records mean zero alert for that method-day.
    # Verify saved alert dates are within the source evaluation calendar.
    extra=a[(a.date>=begin)&(~a.date.isin(dates))]
    if len(extra): raise ValueError(f'{len(extra)} raw-alert dates absent from configured daily evaluation data')
    calendar=pd.MultiIndex.from_product([methods,dates],names=['method','date']).to_frame(index=False)
    a=calendar.merge(a,on=['method','date'],how='left',validate='one_to_one')
    a['raw_alert']=a.raw_alert.fillna(0).astype(int)
    a['source_notification']=a.source_notification.fillna(0).astype(int)
    a['source_signals']=a.source_signals.fillna('')
    cooldown=int(conf.get('notification_cooldown_days',7))
    if cooldown<0: raise ValueError('notification_cooldown_days must be >= 0')
    a['notification']=0
    # For fair pre/post recalibration comparison, start the operational policy
    # at the beginning of each evaluation period for every method.
    for method,g in a.groupby('method',sort=False):
        last=None
        for idx,row in g.iterrows():
            if not row.raw_alert: continue
            if last is None or (row.date-last).days>cooldown:
                a.at[idx,'notification']=1
                last=row.date
    return a.sort_values(['method','date']).reset_index(drop=True)


def episodes(raw_calendar, gap, notes):
    """Group raw alert days, not cooldown-filtered notifications."""
    if gap<0: raise ValueError('episode_gap_days must be >= 0')
    rows=[]
    for method,g in raw_calendar.groupby('method',sort=True):
        days=list(g.loc[g.raw_alert==1,'date'].sort_values())
        if not days:continue
        clusters=[[days[0]]]
        for day in days[1:]:
            if (day-clusters[-1][-1]).days<=gap+1:clusters[-1].append(day)
            else:clusters.append([day])
        for i,dd in enumerate(clusters,1):
            st,ed=dd[0],dd[-1]
            n=notes[(notes.method==method)&notes.date.between(st,ed)]
            rows.append({'method':method,'episode_id':f'{method.replace(" ","_")}_{i:03}',
                         'start_date':st,'end_date':ed,'raw_alert_days':len(dd),
                         'span_calendar_days':(ed-st).days+1,
                         'notifications':len(n),
                         'trigger_signals':';'.join(sorted({part.strip() for val in g.loc[(g.date>=st)&(g.date<=ed)&g.raw_alert.eq(1),'source_signals'] for part in str(val).split(';') if part.strip()})),
                         'notification_dates':';'.join(n.date.dt.strftime('%Y-%m-%d'))})
    return pd.DataFrame(rows,columns=['method','episode_id','start_date','end_date',
                       'raw_alert_days','span_calendar_days','notifications','trigger_signals','notification_dates'])


def safe_mean(s):
    return float(s.mean()) if s.notna().any() else np.nan


def reference_fit(d, conf):
    reference_end=pd.Timestamp(conf['reference_end'])
    ref=d[d.date<=reference_end].copy()
    if len(ref)<20:
        raise ValueError('Need >=20 reference days for descriptive comparisons.')
    params=conf['evidence']
    if 'difficulty' in d:
        good=ref[['difficulty','score']].dropna()
        if len(good)<20:
            raise ValueError('Not enough reference days for difficulty adjustment.')
        # Rank-based bins estimated exclusively from reference rows; inspect sparse bins.
        try:
            edges=np.unique(np.quantile(good.difficulty,[0,1/3,2/3,1]))
            if len(edges)<4:
                raise ValueError('Reference difficulty has too few distinct values to form 3 regimes.')
            # widen extrema to avoid rejecting rare held-out extremes
            edges[0]=-np.inf;edges[-1]=np.inf
            d['difficulty_regime']=pd.cut(d.difficulty,edges,labels=['low','medium','high'],include_lowest=True).astype(str)
            ref=d[d.date<=reference_end]
            vals={str(z):ref.loc[ref.difficulty_regime==z,'score'].to_numpy(float) for z in ['low','medium','high']}
            if min(len(z) for z in vals.values())<params['min_regime_days']:
                raise ValueError('Difficulty regimes have too little data; reduce min_regime_days or gather more baseline data.')
            d['expected_score_reference']=d.difficulty_regime.map({k:float(np.nanmedian(v)) for k,v in vals.items()}).astype(float)
            d['score_excess']=d.score-d.expected_score_reference
            q={k:float(np.nanquantile(v,.9)) for k,v in vals.items()}
            d['score_regime_p90']=d.difficulty_regime.map(q).astype(float)
        except ValueError:
            raise
    else:
        d['difficulty_regime']='not_provided'
        d['expected_score_reference']=float(ref.score.median())
        d['score_excess']=d.score-d.expected_score_reference
        d['score_regime_p90']=float(ref.score.quantile(.9))
    if 'benchmark_score' in d:
        # both must be same proper score, direction lower is better; invalid zeros excluded
        den=d.benchmark_score.replace(0,np.nan)
        d['relative_skill_daily']=1-d.score/den
    return d


def evaluate_episode(e,d,conf):
    params=conf['evidence']
    st,ed=e.start_date,e.end_date
    pre=d[(d.date>=st-pd.Timedelta(days=params['pre_days']))&(d.date<st)]
    current=d[(d.date>=st)&(d.date<=ed+pd.Timedelta(days=params['post_days']))]
    out=e.to_dict()
    out['pre_days_available']=len(pre);out['assessment_days']=len(current)
    out['mean_score_before']=safe_mean(pre.score)
    observed_to_end=d[(d.date>=st)&(d.date<=ed)]
    out['mean_score_during_episode']=safe_mean(observed_to_end.score)
    out['mean_excess_during_episode']=safe_mean(observed_to_end.score_excess)
    out['note_on_timing']='episode metrics are retrospective; during_after includes post_days outcomes'
    out['mean_score_during_after']=safe_mean(current.score)
    out['mean_excess_before']=safe_mean(pre.score_excess)
    out['mean_excess_during_after']=safe_mean(current.score_excess)
    out['frac_days_above_regime_p90']=safe_mean((current.score>current.score_regime_p90).astype(float)) if len(current) else np.nan
    out['mean_difficulty_before']=safe_mean(pre.difficulty) if 'difficulty' in d else np.nan
    out['mean_difficulty_during_after']=safe_mean(current.difficulty) if 'difficulty' in d else np.nan
    out['coverage_during_after']=safe_mean(current.coverage) if 'coverage' in d else np.nan
    out['width_during_after']=safe_mean(current.width) if 'width' in d else np.nan
    out['coverage_abs_deviation']=abs(out['coverage_during_after']-params['coverage_target']) if 'coverage' in d else np.nan
    out['mean_skill_before']=safe_mean(pre.relative_skill_daily) if 'relative_skill_daily' in d else np.nan
    out['mean_skill_during_after']=safe_mean(current.relative_skill_daily) if 'relative_skill_daily' in d else np.nan
    out['skill_change']=out['mean_skill_during_after']-out['mean_skill_before']
    flags=[]
    if len(current)>=params['min_assessment_days']:
        if out['frac_days_above_regime_p90']>=params['persistent_high_fraction']:
            flags.append('unusually_high_score_for_reference_regime')
        if pd.notna(out['coverage_abs_deviation']) and out['coverage_abs_deviation']>=params['coverage_deviation']:
            flags.append('coverage_deviation_requires_uncertainty_check')
        if pd.notna(out['skill_change']) and len(pre)>=params['min_assessment_days'] and out['skill_change']<=-params['skill_loss']:
            flags.append('relative_skill_decline_descriptive')
    out['evidence_flags']=';'.join(flags)
    out['evidence_status']='contextual_concern' if flags else 'no_strong_evidence_or_insufficient_data'
    out['ground_truth_status']='UNVERIFIED'
    return out


def read_labels(path, conf, daily):
    # Independent labels MUST come from external adjudication or documented event process.
    if not path:
        return None
    labels=pd.read_csv(path)
    ensure_fields(labels,['start_date','end_date','label'],'ground-truth file')
    if labels.empty:
        return labels
    labels['start_date']=pd.to_datetime(labels.start_date).dt.normalize()
    labels['end_date']=pd.to_datetime(labels.end_date).dt.normalize()
    if not labels.label.isin(['event','verified_normal']).all():
        raise ValueError('Labels must be "event" or "verified_normal"; do not use ambiguous labels.')
    if (labels.end_date<labels.start_date).any():
        raise ValueError('Label end_date precedes start_date')
    if not {'source','definition','reviewer'} <= set(labels.columns):
        raise ValueError('Verified-label CSV must have source, definition, reviewer columns for auditability.')
    if labels[['source','definition','reviewer']].isna().any().any() or (labels[['source','definition','reviewer']].astype(str).apply(lambda x:x.str.strip())=='').any().any():
        raise ValueError('Every label requires nonempty source, definition, and reviewer.')
    for _,a in labels.iterrows():
        other=labels[(labels.label!=a.label)&(labels.start_date<=a.end_date)&(labels.end_date>=a.start_date)]
        if len(other):
            raise ValueError('Event and verified normal label windows overlap.')
    return labels.sort_values(['start_date','end_date']).reset_index(drop=True)


def verify_labels(notes,labels,conf):
    # Match at the notification level; one event is detected once per detector.
    # Alerts outside annotated windows are UNKNOWN, never automatically false positives.
    grace=int(conf['label_matching']['max_detection_delay_days'])
    methods=sorted(notes.method.unique())
    if not methods:
        return pd.DataFrame(),pd.DataFrame()
    ev=labels[labels.label=='event'];normal=labels[labels.label=='verified_normal']
    labeled=[];summary=[]
    for method in methods:
        alerts=notes[notes.method==method].sort_values('date')
        matched_dates=set()
        detected_events=0; delays=[]
        for index,event in ev.iterrows():
            valid=alerts[(alerts.date>=event.start_date)&(alerts.date<=event.end_date+pd.Timedelta(days=grace))]
            if len(valid):
                detected_events+=1
                first=valid.iloc[0].date
                delays.append((first-event.start_date).days)
                matched_dates.update(valid.date.tolist())
            labeled.append({'method':method,'label_window':'event','start_date':event.start_date,
                            'end_date':event.end_date,'detected':int(len(valid)>0),
                            'detection_delay_days':(first-event.start_date).days if len(valid) else np.nan})
        false_dates=[];unknown_dates=[]
        for alert in alerts.itertuples():
            if alert.date in matched_dates:
                continue
            is_normal=any(r.start_date<=alert.date<=r.end_date for r in normal.itertuples())
            if is_normal: false_dates.append(alert.date)
            else: unknown_dates.append(alert.date)
        normal_days=set()
        for r in normal.itertuples():
            normal_days.update(pd.date_range(r.start_date,r.end_date,freq='D'))
        # Report false notifications per 30 verified-normal days; not event-based precision unless whole window labeled.
        n_normal=len(normal_days)
        summary.append({'method':method,'verified_event_count':len(ev),'detected_events':detected_events,
                        'event_recall':detected_events/len(ev) if len(ev) else np.nan,
                        'median_detection_delay_days':float(np.median(delays)) if delays else np.nan,
                        'verified_normal_days':n_normal,'notifications_in_verified_normal':len(false_dates),
                        'false_notifications_per_30_verified_normal_days':30*len(false_dates)/n_normal if n_normal else np.nan,
                        'alerts_outside_labeled_windows_unknown':len(unknown_dates),
                        'alert_precision':'NOT_ESTIMATED_WITH_PARTIAL_LABELS'})
    return pd.DataFrame(labeled),pd.DataFrame(summary)


def create_figures(d,episode_df,notes,out,conf):
    fig,ax=plt.subplots(figsize=(12,5))
    if 'difficulty' in d:
        for name,g in d.groupby('difficulty_regime',sort=False):
            ax.scatter(g.difficulty,g.score,s=10,alpha=.40,label=f'{name} difficulty')
        ax.set_xlabel(conf.get('difficulty_label','Difficulty indicator'))
        ax.legend(fontsize=8)
    else:
        ax.plot(d.date,d.score,lw=1)
        ax.set_xlabel('Date')
    ax.set_ylabel(conf.get('score_label','Forecast loss (lower is better)'))
    ax.set_title('15e — Original historical performance and difficulty (diagnostic, not labels)')
    fig.tight_layout();fig.savefig(out/'experiment_15e_v2_difficulty_vs_score.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,5))
    ax.plot(d.date,d.score_excess,label='Score minus reference-regime median',lw=1)
    ax.axhline(0,color='0.5',linestyle='--',lw=1)
    for m,g in notes.groupby('method'):
        ax.scatter(g.date,np.interp(g.date.astype('int64'),d.date.astype('int64'),d.score_excess),s=15,label=m)
    ax.set(xlabel='Date',ylabel='Score excess (original units)',title='15e — Historical notifications vs reference-regime-adjusted performance')
    ax.legend(ncol=3,fontsize=8);fig.tight_layout();fig.savefig(out/'experiment_15e_v2_adjusted_score_notifications.png',dpi=160);plt.close(fig)



# Mutually exclusive descriptive categories, not verified event labels.
EVIDENCE_CATEGORIES = [
    'Performance concern supported',
    'Possibly difficulty-driven',
    'No strong supporting evidence',
    'Inconclusive / mixed evidence',
]


def classify_episode_for_plot(row, conf):
    """Use existing evidence rules; avoid a fixed score-unit cutoff across domains."""
    def finite(key):
        return pd.notna(row.get(key)) and np.isfinite(row.get(key))

    flags = set(str(row.get('evidence_flags', '')).split(';')) - {''}
    minimum = conf['evidence']['min_assessment_days']
    if row.get('assessment_days', 0) < minimum:
        return EVIDENCE_CATEGORIES[3]
    if flags & {'unusually_high_score_for_reference_regime',
                'relative_skill_decline_descriptive'}:
        return EVIDENCE_CATEGORIES[0]
    # Coverage alone requires uncertainty/width assessment, not a causal conclusion.
    if flags:
        return EVIDENCE_CATEGORIES[3]
    if row.get('pre_days_available', 0) < minimum:
        return EVIDENCE_CATEGORIES[3]
    required = ['mean_score_before', 'mean_score_during_after',
                'mean_excess_before', 'mean_excess_during_after',
                'frac_days_above_regime_p90']
    if not all(finite(key) for key in required):
        return EVIDENCE_CATEGORIES[3]
    if conf['columns'].get('coverage') and not finite('coverage_abs_deviation'):
        return EVIDENCE_CATEGORIES[3]
    if (conf['columns'].get('benchmark_score') or conf.get('benchmark_file')) and not finite('skill_change'):
        return EVIDENCE_CATEGORIES[3]
    has_difficulty = finite('mean_difficulty_before') and finite('mean_difficulty_during_after')
    if conf['columns'].get('difficulty') and not has_difficulty:
        return EVIDENCE_CATEGORIES[3]
    raw_change = row['mean_score_during_after'] - row['mean_score_before']
    excess_change = row['mean_excess_during_after'] - row['mean_excess_before']
    if (has_difficulty and raw_change > 0 and excess_change <= 0
            and row['mean_difficulty_during_after'] > row['mean_difficulty_before']):
        return EVIDENCE_CATEGORIES[1]
    if excess_change <= 0 and raw_change <= 0:
        return EVIDENCE_CATEGORIES[2]
    return EVIDENCE_CATEGORIES[3]


def create_detector_evidence_comparison_figure(scored, methods, out_root):
    """One stacked count bar per detector, including detectors with zero episodes."""
    summary = pd.crosstab(scored['method'], scored['episode_category']).reindex(
        index=sorted(methods), columns=EVIDENCE_CATEGORIES, fill_value=0)
    summary.index.name = 'method'
    summary['total_episodes'] = summary.sum(axis=1)
    summary.to_csv(out_root/'tables'/'experiment_15e_v2_detector_evidence_comparison.csv')
    fig, ax = plt.subplots(figsize=(12, 7))
    colors = ['#D55E00', '#0072B2', '#009E73', '#999999']
    x = np.arange(len(summary))
    bottom = np.zeros(len(summary))
    for category, color in zip(EVIDENCE_CATEGORIES, colors):
        values = summary[category].to_numpy()
        ax.bar(x, values, bottom=bottom, color=color, label=category, width=.65)
        for i, value in enumerate(values):
            if value:
                ax.text(i, bottom[i]+value/2, str(int(value)), ha='center', va='center',
                        color='white' if color != '#999999' else 'black', fontweight='bold')
        bottom += values
    for i, total in enumerate(bottom):
        ax.text(i, total+.12, f'{int(total)}', ha='center', va='bottom', fontweight='bold')
    ax.set_xticks(x, summary.index, rotation=0)
    ax.set_ylabel('Number of alert episodes')
    ax.set_title('Experiment 15e v2: detector evidence comparison')
    ax.set_ylim(0, max(1, float(bottom.max()) if len(bottom) else 0)*1.2 + .5)
    from matplotlib.ticker import MaxNLocator
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis='y', alpha=.22); ax.set_axisbelow(True)
    ax.legend(loc='upper center', bbox_to_anchor=(.5,-.12), ncol=2, frameon=False)
    fig.text(.5,.02,'Retrospective descriptive evidence only; categories are not verified true/false alarms.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.07,1,1))
    fig.savefig(out_root/'figures'/'experiment_15e_v2_detector_evidence_comparison.png',dpi=160,bbox_inches='tight')
    plt.close(fig)
    return summary


def run(config_file):
    base=config_file.resolve().parent
    conf=json.loads(config_file.read_text()); conf['_base']=base
    daily_path=cfg_path(base,conf['daily_file']); alerts_path=cfg_path(base,conf['alerts_file'])
    out_root=cfg_path(base,conf['output_root'])
    for sub in ['tables','figures','reports']:
        (out_root/sub).mkdir(parents=True,exist_ok=True)
    if not daily_path.exists() or not alerts_path.exists():
        raise FileNotFoundError(f'Expected real historical inputs: {daily_path} and {alerts_path}; run 15d first, or configure your own domain data.')
    d=reference_fit(read_daily(daily_path,conf),conf)
    all_alert_days=read_alerts(alerts_path,conf,d.date)
    notes=all_alert_days.loc[all_alert_days.notification.eq(1),['date','method']].copy()
    ep=episodes(all_alert_days,int(conf['episode_gap_days']),notes)
    scored=pd.DataFrame([evaluate_episode(row,d,conf) for _,row in ep.iterrows()]) if len(ep) else ep.copy()
    scored['episode_category'] = (scored.apply(lambda row: classify_episode_for_plot(row, conf), axis=1)
                                  if len(scored) else pd.Series(dtype=str))
    labels=read_labels(cfg_path(base,conf.get('verified_labels_file')),conf,d)
    if labels is not None and len(labels):
        match,scores=verify_labels(notes,labels,conf)
        match.to_csv(out_root/'tables'/'experiment_15e_v2_verified_event_matches.csv',index=False)
        scores.to_csv(out_root/'tables'/'experiment_15e_v2_verified_label_scores.csv',index=False)
    d.to_csv(out_root/'tables'/'experiment_15e_v2_daily_evidence.csv',index=False)
    scored.to_csv(out_root/'tables'/'experiment_15e_v2_episode_evidence_UNVERIFIED.csv',index=False)
    all_alert_days.to_csv(out_root/'tables'/'experiment_15e_v2_raw_alert_calendar.csv',index=False)
    notes.to_csv(out_root/'tables'/'experiment_15e_v2_notifications.csv',index=False)
    counts=all_alert_days.groupby('method',as_index=False).agg(raw_alert_days=('raw_alert','sum'),notifications=('notification','sum'))
    epi_counts=ep.groupby('method').size().rename('episodes').reset_index()
    counts=counts.merge(epi_counts,on='method',how='left').fillna({'episodes':0})
    counts['episodes']=counts.episodes.astype(int)
    counts.to_csv(out_root/'tables'/'experiment_15e_v2_method_summary.csv',index=False)
    create_figures(d,scored,notes,out_root/'figures',conf)
    evidence_summary = create_detector_evidence_comparison_figure(scored, counts.method, out_root)
    print('\nDescriptive episode evidence (not verified labels):')
    print(evidence_summary.to_string())
    print('By detector (raw days / episodes / notifications):')
    print(counts.to_string(index=False))
    digest={str(z):hashlib.sha256(z.read_bytes()).hexdigest() for z in [daily_path,alerts_path]}
    report=f'''# Experiment 15e — Configurable forecast alert attribution and evaluation\n\n## Data and scope (REVISED v2 — raw alerts first)\n\nConfigured domain: **{conf.get('domain','unspecified')}**. Historical inputs were used in chronological order; original source files were not modified.\n\nThis implementation does NOT generate detector alerts. It groups SAVED RAW alert days into episodes independently of the configurable notification cooldown. Previous 15e outputs are preserved; revised output names include `_v2`.\n\nDaily observations: **{len(d)}**. RAW alert days (method-days): **{int(all_alert_days.raw_alert.sum())}**. Episode groups: **{len(ep)}**. Post-cooldown notifications: **{len(notes)}**. Methods: **{', '.join(sorted(notes.method.unique()))}**.\n\nReference ends: **{conf['reference_end']}**. Evaluation starts: **{conf['evaluation_start']}**.\n\n## Evidence\n\nHigher score means worse performance: **{conf.get('score_label','loss')}**. Reference-only terciles define difficulty regimes, and each evaluation day is compared with the reference median and 90th-percentile score for its regime. This is DESCRIPTIVE: it does not prove market difficulty caused changes.\n\nBenchmark-relative skill is only calculated if **a compatible score for a probabilistic benchmark** is provided; a separate point MAE forecast is not interchangeable with CRPS.\n\nPI80 coverage deviation is contextual evidence, not a stand-alone significance test: interval width and the number of forecast targets should be considered.\n\n## Ground truth\n\n{'An external verified-label file was supplied; see verified event-match and label score tables. The metrics are conditional on annotation coverage, event definition, and matching delay.' if labels is not None and len(labels) else '**NO INDEPENDENT VERIFIED LABELS SUPPLIED. TRUE/FALSE ALARM COUNTS AND DETECTOR RANKINGS ARE NOT CALCULATED.** The episode table is contextual evidence only.'}\n\nIf annotating events, supply `start_date,end_date,label,source,definition,reviewer`, with label `event` or `verified_normal`. Independently establish labels without using the detector alerts as the definition; annotate both event periods and verified normal periods.\n\n## Outputs\n\n- `tables/experiment_15e_v2_raw_alert_calendar.csv`: every evaluation date per detector with raw_alert, independently reapplied cooldown notification and saved 15d notification for comparison.\n- `tables/experiment_15e_v2_method_summary.csv`: raw alert days, episodes, notifications per method.\n- `tables/experiment_15e_v2_daily_evidence.csv`: domain-neutral adjusted daily loss.\n- `tables/experiment_15e_v2_episode_evidence_UNVERIFIED.csv`: contextual evidence by method/episode.\n- `figures/experiment_15e_*.png`: diagnostic plots.\n- `tables/experiment_15e_v2_verified_*.csv`: only if external labels supplied.\n\n## Important safeguards\n\n- Reference regime boundaries are set using reference data only.\n- Do not use the same evaluation outcomes to retune thresholds and claim independent test performance.\n- Realized difficulty (e.g. actual daily price volatility) is for **retrospective** assessment. Forecast-time alerting must use predictors known at issue time.\n- No new classifier is fitted; evidence thresholds are user-configurable descriptive rules, not validated causal explanations.\n- The stacked detector evidence comparison uses existing P90/coverage/skill flags and matched pre versus during/after score and difficulty changes. Performance concern is supported by a P90 or skill flag; coverage-only concern is inconclusive. Possible difficulty-driven episodes require rising difficulty and raw loss but non-increasing adjusted loss. No strong supporting evidence requires no flags and non-increasing raw and adjusted loss. Other or insufficient evidence is inconclusive. These categories do not establish false positives or detector rankings.\n- Outputs: `tables/experiment_15e_v2_detector_evidence_comparison.csv` and `figures/experiment_15e_v2_detector_evidence_comparison.png`.\n- A reference-based threshold does not certify that the reference period was free of degradation.\n'''
    (out_root/'reports'/'experiment_15e_v2_report.md').write_text(report)
    meta={'source_sha256':digest,'domain':conf.get('domain'),'reference_end':conf['reference_end'],
          'evaluation_start':conf['evaluation_start'],'n_notifications':len(notes),'n_episodes':len(ep),'n_raw_alert_method_days':int(all_alert_days.raw_alert.sum()),'notification_cooldown_days':int(conf.get('notification_cooldown_days',7)),
          'external_verified_labels':bool(labels is not None and len(labels)),
          'benchmark_supplied':bool('benchmark_score' in d and d.benchmark_score.notna().any())}
    (out_root/'tables'/'experiment_15e_v2_metadata.json').write_text(json.dumps(meta,indent=2))
    print('Experiment 15e revised v2 completed. Original data untouched.')
    print('Domain:',conf.get('domain'),'Daily rows:',len(d),'Raw method-days:',int(all_alert_days.raw_alert.sum()),'Episodes:',len(ep),'Notifications:',len(notes))
    print('Independent verified labels:',meta['external_verified_labels'],'Probabilistic benchmark:',meta['benchmark_supplied'])
    print('Output:',out_root)
    return meta

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    run(parser.parse_args().config)
