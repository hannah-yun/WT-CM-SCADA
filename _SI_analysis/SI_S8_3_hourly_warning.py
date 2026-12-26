"""
Measure hourly alarm rates in the 24 hours before each reported failure.
This script is intended to analyze SI Section S8.3.

Reconstruct alarms retrospectively from saved anomaly scores using the
published evaluation indices and anomaly-ratio quantile thresholds (h = 20).
For each hour leading up to the report, compute the fraction of the six
observations with scores at or above the threshold.

Save hourly rates for each seed and their mean and standard deviation across
seeds 42–46 for all four KL and MDL methods. Plot the mean hourly rates for
KL-Base and KL-Emb in hourly.pdf.

Run `python SI_S8_3_hourly_warning.py --cases gearbox` from this directory.
Omit --cases to analyze all four cases. Use --out to specify a new directory.
"""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root=Path(__file__).resolve().parent
events={'generator':('T06_test_generator_30var','2016-10-27 16:26'),
        'gearbox':('T01_test_gearbox_30var','2016-07-18 02:10'),
        'trans2017':('T01_test_transformer_30var_2017','2017-08-11 13:14'),
        'transformer':('T01_test_transformer_30var','2017-08-11 13:14')}
methods={'kl_baseline':'KL-Base','kl_embedding':'KL-Emb','smdl_baseline':'MDL-Base','smdl_embedding':'MDL-Emb'}
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--results',type=Path,default=root.parent)
parser.add_argument('--data',type=Path,default=root/'data')
parser.add_argument('--out',type=Path,default=root/'hourly_warning_h20')
parser.add_argument('--cases',nargs='+',choices=list(events),default=list(events),
                    help='Cases to analyze (default: all four).')
a=parser.parse_args()
events={case:events[case] for case in dict.fromkeys(a.cases)}
titles={'generator':'Generator (T06) *','gearbox':'Gearbox (T01)',
        'trans2017':'Transformer (6-months)',
        'transformer':'Transformer (18-months)'}
rows=[]
for case,(filename,stamp) in events.items():
    labels=pd.read_csv(a.data/(filename+'.csv'))
    event=pd.Timestamp(stamp)
    for seed in range(42,47):
        folder=Path(case)/f'seed{seed}'/'h20'
        metrics=pd.read_csv(a.results/'rwils_results_quantile_0804'/folder/'metrics_anomaly_ratio.csv',float_precision='round_trip')
        scores=pd.read_csv(a.results/'rwils_results_0803'/folder/'distance_median_all.csv')
        assert set(metrics.distance_metric)==set(methods) and len(metrics)==4
        for r in metrics.itertuples():
            assert (r.dataset,r.seed,r.h,r.threshold_mode)==(case,seed,20,'anomaly_ratio')
            start=r.eval_start
            x=scores[r.distance_metric].to_numpy()[start-r.window_size:][:r.samples]
            d=labels.iloc[start:start+r.samples]
            assert len(x)==len(d)==r.samples and np.isfinite(x).all()
            # Recompute quantile from source scores to avoid CSV float rounding at ties.
            threshold=np.quantile(x,1-r.threshold_anomaly_ratio)
            assert np.isclose(threshold,r.threshold,atol=1e-12,rtol=0)
            alarm=x>=threshold
            y=d.health.to_numpy()
            counts=tuple(np.bincount(2*y.astype(int)+alarm,minlength=4))
            assert counts==(r.tn,r.fp,r.fn,r.tp),(case,seed,r.distance_metric,counts,r.tn,r.fp,r.fn,r.tp)
            ts=pd.to_datetime(d.Timestamp_clean,format='mixed')
            assert ts.is_unique and ts.is_monotonic_increasing
            for k in range(24,0,-1):
                left=event-pd.Timedelta(hours=k)
                mask=((ts>=left)&(ts<left+pd.Timedelta(hours=1))).to_numpy()
                n=int(mask.sum())
                assert n==6 and not y[mask].any()
                rows.append(dict(case=case,seed=seed,method=methods[r.distance_metric],reported=event,
                    hours_before=k,interval_start=left,interval_end_exclusive=left+pd.Timedelta(hours=1),
                    observations=n,alarms=alarm[mask].sum(),proportion=alarm[mask].mean(),
                    threshold=threshold,unused_tail_rows=len(labels)-start-r.samples))
df=pd.DataFrame(rows)
avg=df.groupby(['case','method','hours_before'],sort=False).proportion.agg(['mean','std']).reset_index()
out=a.out
out.mkdir(exist_ok=False,parents=True)
df.to_csv(out/'hourly_per_seed.csv',index=False)
avg.to_csv(out/'hourly_mean.csv',index=False)
fig,panels=plt.subplots(len(events),1,figsize=(10,2*len(events)),sharex=True,
                        layout='constrained',squeeze=False)
axes=panels[:,0]
for ax,case in zip(axes,events):
    ax.set_title(titles[case],loc='left',fontsize=10)
    for method,color,marker in [('KL-Base','#1565ae','o'),('KL-Emb','#cb5216','x')]:
        z=avg[(avg.case==case)&(avg.method==method)]
        ax.plot(24.5-z.hours_before,z['mean'],marker=marker,color=color,label=method,ms=5,lw=1.4)
    ax.set(xlim=(0,24),ylim=(-.07,1.07),yticks=[0,.5,1])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(alpha=.22)
    ax.spines[['top','right']].set_visible(False)
if set(events) <= {'trans2017','transformer'}:
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=2,loc='outside lower center',fontsize=8,frameon=False)
else:
    axes[0].legend(ncol=2,loc='upper right',fontsize=8)
axes[-1].set_xticks(range(25),range(24,-1,-1))
axes[-1].set_xlabel('Hours before failure report (1-hour interval)',fontsize=11)
fig.supylabel('Hourly alarm rate (%)',fontsize=11)
#fig.suptitle('Anomaly-ratio thresholds  |  h = 20',fontsize=10)
fig.savefig(out/'hourly.pdf')
print(df.groupby(['case','method']).alarms.sum())
