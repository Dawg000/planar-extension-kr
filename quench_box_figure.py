import sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, csv
from coarsening_kr import frame_scales
from fields_kr import load_frames, field_frames
from viz_sweep import load_sweep, case_params, style_plot
from viz_common import INK, INK2, MUTED, SERIES, SURFACE
U=sys.argv[1]
def run(folder,c=0):
    cfg,rows,_=load_sweep(folder); p=case_params(cfg,rows[c]); fr=load_frames(folder,c)
    f=field_frames(fr,p,'txx'); s=fr['strain']
    return p,s,np.array([frame_scales(f[j],fr['lattice'][j],p.Lbox) for j in range(len(s))])
fig,(a1,a2,a3)=plt.subplots(1,3,figsize=(14,4.6),dpi=150,gridspec_kw=dict(width_ratios=(1.5,1.5,1)))
fig.patch.set_facecolor(SURFACE)
for a in (a1,a2,a3): style_plot(a)
Q=[('coarsen_quench_D4','D → D/4, non-log, N 256'),('coarsen_quench_D0','D → 0, non-log, N 256 (blew up)'),
   ('coarsen_quench_D0_log_N128','D → 0, log, N 128'),('coarsen_quench_D0_log_N256','D → 0, log, N 256')]
out=[]
for i,(d,lab) in enumerate(Q):
    p,s,sc=run(f'{U}/{d}')
    a1.plot(s,sc[:,1],color=SERIES[i],lw=1.4,label=lab); a2.plot(s,sc[:,0],color=SERIES[i],lw=1.4)
    out+=[dict(run=d,strain=x,L_mean=y,l_grad=z) for x,y,z in zip(s,sc[:,0],sc[:,1])]
for a in (a1,a2):
    a.axvline(14.43,color=MUTED,ls=':',lw=1); a.set_yscale('log'); a.set_xlabel('Hencky strain ε',color=INK2,fontsize=9)
for N,ls in ((128,'--'),(256,'-.')):
    a1.axhline(1/N,color=MUTED,ls=ls,lw=1); a1.text(0.5,1/N*1.08,f'dx at N = {N}',color=INK2,fontsize=7.5)
a1.set_ylabel('length (cell side = 1)',color=INK2,fontsize=9)
a1.set_title('Gradient length l_grad (edge sharpness)',color=INK,fontsize=10,loc='left')
a2.set_title('Structure size L_mean',color=INK,fontsize=10,loc='left')
a1.text(14.6,0.075,'switch',color=INK2,fontsize=7.5)
a2.legend(*a1.get_legend_handles_labels(),frameon=False,fontsize=7.5,labelcolor=INK2,loc='lower left')
Lb=[];Lm=[];lg=[]
for d in ['coarsen_box0.5','z50_jdp_params_D_sweep:12','coarsen_box2']:
    folder,_,c=d.partition(':'); p,s,sc=run(f'{U}/{folder}',int(c) if c else 0); w=s>=5
    Lb.append(p.Lbox); Lm.append(sc[w,0].mean()); lg.append(sc[w,1].mean())
Lb=np.array(Lb)
a3.plot(Lb,Lm,'o-',color=SERIES[0],label='L_mean'); a3.plot(Lb,lg,'s-',color=SERIES[1],label='l_grad')
a3.plot(Lb,0.36*Lb,':',color=MUTED,lw=1.2,label='∝ Lbox (box-set)'); a3.plot(Lb,0.357*Lb**0.5,'--',color=MUTED,lw=1,label='∝ Lbox^½')
a3.set_xscale('log',base=2); a3.set_yscale('log'); a3.set_xticks(Lb); a3.set_xticklabels([f'{x:g}' for x in Lb])
a3.set_xlabel('box size Lbox (dx fixed at 1/128)',color=INK2,fontsize=9)
a3.set_title('Saturated scales vs box (D = 0.0075)',color=INK,fontsize=10,loc='left')
a3.legend(frameon=False,fontsize=7.5,labelcolor=INK2,loc='center right')
fig.text(0.01,0.005,'Z = 50, ε̇ = 10, δτ_xx. Left/middle: D = 0.0075 until the switch at strain 14.4 (dotted). Right: means over strain ≥ 5.',fontsize=6.5,color=MUTED)
fig.tight_layout(rect=(0,0.02,1,1)); fig.savefig('quench_box.png',facecolor=SURFACE)
with open('quench_box.csv','w',newline='') as fh:
    w=csv.DictWriter(fh,list(out[0])); w.writeheader(); w.writerows(out)
