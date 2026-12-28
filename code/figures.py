"""Figures from the result tables.  Usage: OUTDIR=results FIGDIR=fig_final python figures.py"""
import os, pathlib
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
R = pathlib.Path(os.environ.get("OUTDIR","results")); F = pathlib.Path(os.environ.get("FIGDIR","fig_final")); F.mkdir(exist_ok=True)
plt.rcParams.update({"font.family":"Arial","font.size":8,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
YC={2019:"#0072B2",2021:"#E69F00",2023:"#009E73",2025:"#CC79A7"}; MK={2019:"o",2021:"s",2023:"^",2025:"D"}
W=[2021,2023,2025]
NAME={"life":"Life satisfaction","econ":"Economic-life satisfaction","belong":"Sense of belonging","happy":"Happiness",
      "local":"District life satisfaction","worry":"Worry"}
def letter(ax,t,dx=-0.14): ax.text(dx,1.05,t,transform=ax.transAxes,fontsize=16,fontweight="bold")
def save(fig,name):
    fig.savefig(F/f"{name}.png",dpi=600,bbox_inches="tight"); fig.savefig(F/f"{name}.pdf",bbox_inches="tight"); plt.close(fig)

u=pd.read_csv(R/"gap_uptake.csv"); g=pd.read_csv(R/"gap_income.csv")
fig,ax=plt.subplots(1,3,figsize=(7.4,3.0),gridspec_kw={"width_ratios":[1.2,1,1]})
a=ax[0]
for y in W:
    s=u[(u["sample"]=="household heads")&(u.year==y)].sort_values("income")
    a.plot(range(4),s.adopt,color=YC[y],marker=MK[y],ms=5,lw=1.4,label=str(y))
a.set_xticks(range(4),["<2","2–<4","4–<6","≥6"]); a.set_xlabel("Monthly household income (million KRW)"); a.set_ylim(0,70)
a.set_ylabel("Household heads using e-eum (%)"); a.legend(frameon=False,fontsize=7); letter(a,"A",-0.22)
for a,m,L,yl in [(ax[1],"top minus bottom","B","Top minus bottom category\n(percentage points)"),(ax[2],"slope index","C","Slope index of inequality\n(percentage points)")]:
    for model,filled,off in [("unadjusted",True,-0.1),("adjusted",False,0.1)]:
        s=g[(g["sample"]=="household heads")&(g.measure==m)&(g.model==model)]
        for i,y in enumerate(W):
            r=s[s.quantity.astype(str)==str(y)].iloc[0]
            a.errorbar(i+off,r.estimate,yerr=[[r.estimate-r.lo],[r.hi-r.estimate]],fmt=MK[y],color=YC[y],mfc=YC[y] if filled else "white",capsize=3,ms=5)
    a.axhline(0,color="grey",lw=.7,ls="--"); a.set_xticks(range(3),W); a.set_xlabel("Survey year"); a.set_ylabel(yl); a.set_ylim(-10,48); letter(a,L,-0.3)
h=[plt.Line2D([],[],marker="o",ls="",color="black",mfc="black"),plt.Line2D([],[],marker="o",ls="",color="black",mfc="white")]
ax[2].legend(h,["Unadjusted","Adjusted"],frameon=False,fontsize=7,loc="upper right")
fig.tight_layout(w_pad=1.6); save(fig,"Figure_1")

d=pd.read_csv(R/"gap_district_uptake.csv")
order=["Seo","Yeonsu","Michuhol","Namdong","Bupyeong","Gyeyang","Jung","Dong","Ganghwa","Ongjin"]
fig,a=plt.subplots(figsize=(6.8,3.4))
for k,y in enumerate(W):
    s=d[d.year==y].set_index("district").loc[order]
    a.plot(np.arange(10)+(k-1)*0.18,s.adopt,MK[y],color=YC[y],ms=6,label=str(y))
a.axvline(2.5,color="grey",lw=.8,ls=":"); a.set_xticks(range(10),order,rotation=30,ha="right"); a.set_ylim(0,70)
a.set_ylabel("Residents aged ≥13 using e-eum (%)"); a.legend(frameon=False,fontsize=7,ncol=3,loc="upper right")
fig.tight_layout(); save(fig,"Figure_2")

m=pd.read_csv(R/"associations.csv").set_index("outcome"); c=pd.read_csv(R/"crossfit_aipw.csv").set_index("outcome")
outs=["life","econ","belong","happy","local","worry"]
fig,a=plt.subplots(figsize=(6.6,4.4))
specs=[("Unadjusted","#999999","x","unadjusted"),("Adjusted regression","#0072B2","o","ols"),("Inverse probability weighting","#E69F00","s","ipw"),
       ("Overlap weighting","#D55E00","D","overlap"),("Cross-fitted doubly robust","#009E73","^","aipw")]
for k,(lab,col,mk,key) in enumerate(specs):
    for i,o in enumerate(outs):
        yy=i+(k-2)*0.15; kw=dict(color=col,label=lab if i==0 else None)
        if key=="unadjusted": a.plot(m.loc[o,"unadjusted"],yy,mk,ms=5,**kw); continue
        if key=="aipw":
            G=20 if o=="local" else 40; q=stats.t.ppf(.975,G-1); est=c.loc[o,"estimate"]; lo,hi=est-q*c.loc[o,"se"],est+q*c.loc[o,"se"]
        else: est,lo,hi=m.loc[o,key],m.loc[o,key+"_lo"],m.loc[o,key+"_hi"]
        a.errorbar(est,yy,xerr=[[est-lo],[hi-est]],fmt=mk,ms=4,lw=1,capsize=0,**kw)
a.axvline(0,color="grey",lw=.7,ls="--"); a.set_yticks(range(len(outs)),[NAME[o] for o in outs]); a.invert_yaxis()
a.set_xlabel("Difference between users and non-users (within-wave SD units)")
a.legend(frameon=False,fontsize=7,loc="upper center",bbox_to_anchor=(0.4,-0.13),ncol=3)
fig.tight_layout(); save(fig,"Figure_S1")

b=pd.read_csv(R/"by_wave.csv"); Y4=[2019,2021,2023,2025]
fig,ax=plt.subplots(2,3,figsize=(7.2,4.6),sharex=True,sharey=True)
for a,o,L in zip(ax.ravel(),outs,"ABCDEF"):
    for _,r in b[b.outcome==o].iterrows():
        y=int(r.year); a.errorbar(Y4.index(y),r.estimate,yerr=[[r.estimate-r.lo],[r.hi-r.estimate]],fmt=MK[y],color=YC[y],capsize=3,ms=5)
    a.axhline(0,color="grey",lw=.7,ls="--"); a.set_title(NAME[o],fontsize=8); a.set_xticks(range(4),Y4); a.set_xlim(-.5,3.5); letter(a,L,-0.12)
for a in ax[:,0]: a.set_ylabel("Difference (SD units)")
for a in ax[1]: a.set_xlabel("Survey year")
fig.tight_layout(); save(fig,"Figure_S2")
