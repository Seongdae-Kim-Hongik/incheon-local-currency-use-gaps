"""Who uses Incheon e-eum, and how does use relate to residents' subjective well-being? 2019-2025.
Repeated cross-sections of the Incheon Social Survey (Statistics Korea MDIS).
Usage: INCHEON_SURVEY=/path/to/merged.parquet OUTDIR=results python analysis.py
The microdata are not redistributed; obtain them from https://mdis.kostat.go.kr
"""
import os, pathlib, warnings
import numpy as np, pandas as pd, patsy, statsmodels.api as sm, statsmodels.formula.api as smf
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold
from scipy import stats
warnings.filterwarnings("ignore")
RAW = pd.read_parquet(os.environ["INCHEON_SURVEY"])
OUT = pathlib.Path(os.environ.get("OUTDIR", "results")); OUT.mkdir(exist_ok=True)

DIST25 = {10:"Jung",20:"Dong",40:"Yeonsu",50:"Namdong",60:"Bupyeong",70:"Gyeyang",80:"Seo",90:"Michuhol",310:"Ganghwa",320:"Ongjin"}
DISTKR = {"중구":"Jung","동구":"Dong","연수구":"Yeonsu","남동구":"Namdong","부평구":"Bupyeong","계양구":"Gyeyang","서구":"Seo","미추홀구":"Michuhol","강화군":"Ganghwa","옹진군":"Ongjin"}
TOPUP = {"Seo","Yeonsu","Michuhol"}
ZONE = {"Yeonsu":"New town","Seo":"New town","Jung":"Old core","Dong":"Old core","Michuhol":"Old core",
        "Bupyeong":"Inner urban","Gyeyang":"Inner urban","Namdong":"Inner urban","Ganghwa":"Rural/island","Ongjin":"Rural/island"}

def age_group(a): return pd.cut(a.astype(float), [0,19,29,39,49,59,200], labels=False) + 1
def edu_group(e): return e.map(lambda v: np.nan if pd.isna(v) else (1 if v<=3 else 2 if v==4 else 3 if v<=6 else 4))
# income codes: 2019 = 1-million-KRW steps; 2021-2025 = <0.5, 0.5-<1, 1-<2, 2-<3, ... million KRW
def income_tier(x, cuts):  # 0 = not asked (2021: only household heads report income)
    return x.map(lambda v: 0 if pd.isna(v) else 1 if v<=cuts[0] else 2 if v<=cuts[1] else 3 if v<=cuts[2] else 4)

def wave(year, **cols):
    s = RAW[RAW["연도"]==year]
    d = {k: (f(s) if callable(f) else f) for k, f in cols.items()}
    out = pd.DataFrame(d, index=s.index); out["year"] = year
    return out

num = lambda c: (lambda s: s[c].astype(float))
rev = lambda k, c: (lambda s: k - s[c].astype(float))   # 2019 items are coded from high to low

E = "[소득과_소비]_인천사랑상품권(인천e음)"
F25 = "귀하는_지난_1년_동안(202481__2025731)_인천시에서_발행하는_지역화폐인_인천사랑상품권(인천e음)_사용_경험"
Q = "27_삶에_대한_만족감과_정서_"
w19 = wave(2019, district=lambda s: s["시군구명"].map(DISTKR), sex=num("SQ5_성별"),
    age=lambda s: age_group(s["SQ6_연령(만)"]), edu=lambda s: edu_group(s["SQ7_학력_정규교육"]),
    income=lambda s: income_tier(s["36_월평균_총_가구소득(세금납부전)"], (2,4,6)), wt=num("가중치-전체"),
    user=lambda s: (s["45_인천e음_인지도_및_사용여부"]==1).astype(int), freq=np.nan, sat=np.nan,
    life=rev(10, Q+"1)_요즘_나의_삶에_대해_전반적으로_만족하고_있다"), happy=rev(10, Q+"3)_요즘_나는_행복하다"),
    worry=rev(10, Q+"4)_요즘_나는_근심_또는_걱정이_많다"), econ=rev(6,"38_경제생활_만족도"), belong=rev(6,"17_지역사회_소속감"),
    local=np.nan, stay=np.nan, sat_reason=np.nan, dis_reason=np.nan)
w21 = wave(2021, district=lambda s: s["시군구명"].map(DISTKR), sex=num("성별"), age=num("연령별"),
    edu=lambda s: edu_group(s["학력_정규교육"]), income=lambda s: income_tier(s["가구월평균소득"], (3,5,7)), wt=num("WT2_전체가중치"),
    user=lambda s: s["인천e음_사용빈도"].isin([1,2,3,4,5]).astype(int), freq=num("인천e음_사용빈도"), sat=num("인천e음_만족도"),
    life=num("최근삶의만족도"), happy=num("어제의행복도"), worry=num("어제의걱정정도"), econ=num("경제생활만족도"), belong=num("지역사회소속감"),
    local=np.nan, stay=np.nan, sat_reason=np.nan, dis_reason=np.nan)
w23 = wave(2023, district=lambda s: s["시군구"].map(DISTKR), sex=num("[가구정보]_성별"),
    age=lambda s: age_group(s["[가구정보]_나이"]), edu=lambda s: edu_group(s["[가구정보]_학력_정규교육"]),
    income=lambda s: income_tier(s["[소득과_소비]_가구_월평균_소득"], (3,5,7)), wt=num("가구원가중치"),
    user=lambda s: s[E+"_이용_빈도"].isin([1,2,3,4,5]).astype(int), freq=num(E+"_이용_빈도"), sat=num(E+"_만족도"),
    life=num("[주관적_웰빙]_삶에_대한_만족감_1)_최근_자신의_삶에_대한_만족"), happy=num("[주관적_웰빙]_삶에_대한_만족감_3)_정서_경험(행복)"),
    worry=num("[주관적_웰빙]_삶에_대한_만족감_4)_정서_경험(걱정)"), econ=num("[소득과_소비]_경제생활_만족도"), belong=num("[사회통합]_지역사회_소속감"),
    local=num("[주관적_웰빙]_삶에_대한_만족감_2)_지역_전반적_생활_만족도"), stay=np.nan,
    sat_reason=num(E+"_만족_이유"), dis_reason=num(E+"_불만족_이유"))
w25 = wave(2025, district=lambda s: s["군구코드"].map(DIST25), sex=num("성별"), age=lambda s: age_group(s["나이"]),
    edu=lambda s: edu_group(s["학력_정규교육"]),
    income=lambda s: income_tier(s["지난_1년_동안(202481__2025731)_귀_댁의_세금_납부(공제)전의_월평균_총_가구소득은_얼마입니까"], (3,5,7)),
    wt=num("가구원_가중치"), user=lambda s: (s[F25+"_여부"]==1).astype(int), freq=num(F25+"_월평균횟수"), sat=num("인천사랑상품권(인천e음)_만족도"),
    life=num("삶에_대한_만족감_전반적으로_고려하였을_때_최근_자신의_삶에_대해서_얼마나_만족하십니까"),
    happy=num("삶에_대한_만족감_귀하는_어제_얼마나_행복하셨습니까"), worry=num("삶에_대한_만족감_귀하는_어제_얼마나_걱정을_하셨습니까"),
    econ=num("귀하의_현재_소득_및_소비_상태를_고려할_때_전반적인_경제생활_수준에_대해_얼마나_만족하십니까"),
    belong=num("귀하는_현재_거주지역(군구)에_대해_얼마나_소속감(정주의식_자부심)을_느끼십니까"),
    local=num("삶에_대한_만족감_현재_자신이_살고_있는_지역(군구)의_전반적인_생활에_얼마나_만족하십니까"),
    stay=num("귀하는_향후_10년_이후에도_현재_거주지역(군구)에_계속_거주하고_싶으십니까"),
    sat_reason=num("인천사랑상품권(인천e음)_만족_이유"), dis_reason=num("인천사랑상품권(인천e음)_불만족_이유"))
df = pd.concat([w19,w21,w23,w25], ignore_index=True)
assert df[["district","sex","age","edu","wt"]].notna().all().all(), df[["district","sex","age","edu","wt"]].isna().sum()
df["w"] = df.wt / df.groupby("year").wt.transform("mean")
df["topup"] = df.district.isin(TOPUP).astype(int); df["zone"] = df.district.map(ZONE)
df["dy"] = df.district + "_" + df.year.astype(str)
COV = "C(sex)+C(age)+C(edu)+C(income)"
OUTCOMES = ["life","econ","belong","happy","local","stay","worry"]
# Item wording, response scales and the definition of "use" differ between waves, so outcomes are
# standardised within each wave (weighted mean 0, SD 1) and levels are not compared across waves.
OUTCOMES_ALL = ["life","econ","belong","happy","local","stay","worry"]
for o in OUTCOMES_ALL:
    for y in [2019,2021,2023,2025]:
        m = (df.year==y) & df[o].notna()
        if m.any():
            mu = np.average(df.loc[m,o], weights=df.loc[m,"w"]); sd = np.sqrt(np.average((df.loc[m,o]-mu)**2, weights=df.loc[m,"w"]))
            df.loc[m,o] = (df.loc[m,o]-mu)/sd
log = []
def say(*a): line = " ".join(str(x) for x in a); print(line); log.append(line)
say("N", len(df), df.year.value_counts().sort_index().to_dict(), "users", int(df.user.sum()))
say("missing outcomes", {o: int(df[o].isna().sum()) for o in OUTCOMES})

def wm(x, w):
    m = x.notna(); return np.average(x[m], weights=w[m]) if m.any() else np.nan
def save(rows, name):
    t = pd.DataFrame(rows); t.to_csv(OUT/name, index=False); say("\n##", name); say(t.round(3).to_string(index=False)); return t

# wild cluster restricted bootstrap (Webb weights) for one coefficient of a weighted linear model
def wcb(y, X, j, groups, w, B=9999, seed=1):
    y, X, w = np.asarray(y,float), np.asarray(X,float), np.asarray(w,float)
    g, idx = np.unique(np.asarray(groups), return_inverse=True); G=len(g); k=X.shape[1]
    H = np.array([(X[idx==i]*w[idx==i,None]).T @ X[idx==i] for i in range(G)])
    Xy = np.array([(X[idx==i]*w[idx==i,None]).T @ y[idx==i] for i in range(G)])
    A = np.linalg.pinv(H.sum(0)); b = A @ Xy.sum(0)
    br = b - A[:,j] * b[j] / A[j,j]                       # estimate under H0: b_j = 0
    def tstat(beta, scores):
        v = (G/(G-1)) * np.sum((scores @ A[:,j])**2); return beta / np.sqrt(v)
    t0 = tstat(b[j], Xy - H @ b)
    a = Xy - H @ br
    webb = np.array([-1.5**.5,-1,-.5**.5,.5**.5,1,1.5**.5])
    V = np.random.default_rng(seed).choice(webb, size=(B,G))
    tb = np.empty(B)
    for r in range(B):
        sa = a * V[r,:,None]; d = A @ sa.sum(0)
        tb[r] = tstat(d[j], sa - H @ d)
    return float(np.mean(np.abs(tb) >= abs(t0)))

def fit(formula, data, w, groups):
    return smf.wls(formula, data=data, weights=w).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(groups)[0]}, use_t=True)


# 1 use of the currency within each wave
rows=[]
for dim in ["all","sex","age","edu","income","district"]:
    for y in [2019,2021,2023,2025]:
        d = df[df.year==y]
        for lv,g in ([("all",d)] if dim=="all" else d.groupby(dim)):
            rows.append(dict(dim=dim, level=lv, year=y, n=len(g), users=int(g.user.sum()), adopt=100*wm(g.user,g.w)))
save(rows, "use_by_group.csv")
rows=[]
for y in [2019,2021,2023,2025]:
    d = df[df.year==y]
    m = smf.glm("user ~ C(sex)+C(age,Treatment(4))+C(edu,Treatment(2))+C(income,Treatment(2))+C(district)", data=d,
                family=sm.families.Binomial(), freq_weights=d.w).fit(cov_type="HC1")
    ci = m.conf_int()
    say("use model", y, "converged", m.converged, "max SE", round(m.bse.max(),3), "min SE", round(m.bse.min(),4))
    rows += [dict(year=y, term=t, OR=np.exp(m.params[t]), lo=np.exp(ci.loc[t,0]), hi=np.exp(ci.loc[t,1]), p=m.pvalues[t]) for t in m.params.index if "district" not in t and t!="Intercept"]
save(rows, "use_or.csv")

# 2 districts that issued their own card (Seo, Yeonsu, Michuhol) against the other seven, wave by wave
rows=[]
for label, d0 in [("all districts", df), ("without Ganghwa and Ongjin", df[~df.district.isin(["Ganghwa","Ongjin"])])]:
    for y in [2019,2021,2023,2025]:
        s = d0[d0.year==y]
        yv, X = patsy.dmatrices(f"user ~ topup + {COV}", s, return_type="dataframe"); j = list(X.columns).index("topup")
        r = fit(f"user ~ topup + {COV}", s, s.w, s.district); c = r.conf_int().loc["topup"]
        rows.append(dict(sample=label, year=y, pp=100*r.params["topup"], lo=100*c[0], hi=100*c[1], p_cluster=r.pvalues["topup"],
                         p_wild=wcb(yv.iloc[:,0]*100, X, j, s.district, s.w), districts=s.district.nunique()))
save(rows, "district_gap.csv")
# 3 associations between use and well-being
def weights(d, formula_fe, survey_weighted_ps=False):
    kw = dict(freq_weights=d.w) if survey_weighted_ps else {}
    r = smf.glm(f"user ~ {COV} + {formula_fe}", data=d, family=sm.families.Binomial(), **kw).fit()
    ps = r.predict(d)
    return d.w*np.where(d.user==1, 1-ps, ps), d.w*np.where(d.user==1, 1/ps.clip(.02,.98), 1/(1-ps.clip(.02,.98))), r, ps

def interaction_p(d, o, dim, weights_):
    # the main effect of `dim` is already absorbed by the covariates or the district-by-year fixed effects,
    # so only the use-by-level terms are added and tested jointly
    d = d.copy(); levels = sorted(d[dim].dropna().unique())[1:]; names = [f"ux{i}" for i in range(len(levels))]
    for n, lv in zip(names, levels): d[n] = d.user * (d[dim]==lv)
    q = smf.wls(f"{o} ~ user + {' + '.join(names)} + {COV} + C(dy)", data=d, weights=weights_.loc[d.index]).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.dy)[0]}, use_t=True)
    R = np.zeros((len(names), len(q.params)))
    for i, n in enumerate(names): R[i, list(q.params.index).index(n)] = 1
    return float(q.wald_test(R, use_f=True, scalar=True).pvalue)

def estimate(d, o, boot=False, **kw):
    s = d[d[o].notna()].copy()
    fe = "C(dy)" if s.year.nunique()>1 else "C(district)"
    cl = s.dy if s.year.nunique()>1 else s.district
    ow, ip, r, ps = weights(s, fe, **kw)
    f = f"{o} ~ user + {COV} + {fe}"
    res = dict(outcome=o, n=len(s), unadjusted=fit(f"{o} ~ user", s, s.w, cl).params["user"])
    for nm, wv in [("ols",s.w),("ipw",ip),("overlap",ow)]:
        q = fit(f, s, wv, cl); c = q.conf_int().loc["user"]
        res.update({nm:q.params["user"], nm+"_lo":c[0], nm+"_hi":c[1], nm+"_p":q.pvalues["user"]})
    if boot:
        yv, X = patsy.dmatrices(f, s, return_type="dataframe")
        res["overlap_p_wild"] = wcb(yv.iloc[:,0], X, list(X.columns).index("user"), s.district, ow)
        res["ps_converged"] = r.converged; res["ps_min"] = ps.min(); res["ps_max"] = ps.max()
    return res
main = pd.DataFrame([estimate(df, o, boot=True) for o in OUTCOMES])
pos = main.outcome.isin(["life","econ","belong","happy","local"])
for col in ["overlap_p","overlap_p_wild"]:
    p = main.loc[pos, col].sort_values(); adj = np.maximum.accumulate(p.values*np.arange(len(p),0,-1)).clip(max=1)
    main.loc[p.index, col+"_holm"] = adj
save(main, "associations.csv")

# balance
ow, ip, r, ps = weights(df, "C(dy)")
say("main propensity model converged", r.converged, "ps range", round(ps.min(),3), round(ps.max(),3))
cov = {"Female":df.sex==2, **{f"Age group {i}":df.age==i for i in range(1,7)}, **{f"Education level {i}":df.edu==i for i in range(1,5)},
       **{f"Income category {i}":df.income==i for i in range(0,5)}, "Own-card district":df.topup==1, "Rural/island":df.zone=="Rural/island"}
def smd(x,w):
    x=x.astype(float); a=np.average(x[df.user==1],weights=w[df.user==1]); b=np.average(x[df.user==0],weights=w[df.user==0])
    va=np.average((x[df.user==1]-a)**2,weights=w[df.user==1]); vb=np.average((x[df.user==0]-b)**2,weights=w[df.user==0])
    return abs(a-b)/np.sqrt((va+vb)/2)
save([dict(covariate=k, unweighted=smd(v,df.w), ipw=smd(v,ip), overlap=smd(v,ow)) for k,v in cov.items()], "balance.csv")

# 4 wave-specific estimates and test of heterogeneity between waves
rows=[]; tests=[]
for o in OUTCOMES:
    d = df[df[o].notna()]
    for y,g in d.groupby("year"):
        e = estimate(g, o); rows.append(dict(outcome=o, year=y, n=e["n"], estimate=e["overlap"], lo=e["overlap_lo"], hi=e["overlap_hi"], p=e["overlap_p"]))
    if d.year.nunique()>1:
        tests.append(dict(dimension="wave", outcome=o, interaction_p=interaction_p(d, o, "year", ow)))
save(rows, "by_wave.csv")

# 5 sensitivity
rows=[]
for label, d, kw in [("excluding 2019", df[df.year!=2019], {}), ("excluding 2021", df[df.year!=2021], {}), ("2023 and 2025 only", df[df.year>=2023], {}),
    ("excluding Ganghwa and Ongjin", df[~df.district.isin(["Ganghwa","Ongjin"])], {}), ("survey-weighted propensity model", df, {"survey_weighted_ps":True})]:
    for o in ["life","econ","belong","happy","local","worry"]:
        e = estimate(d, o, **kw); rows.append(dict(analysis=label, outcome=o, n=e["n"], estimate=e["overlap"], lo=e["overlap_lo"], hi=e["overlap_hi"], p=e["overlap_p"]))
save(rows, "sensitivity.csv")
# cross-fitted AIPW (gradient boosting)
rows=[]
for o in ["life","econ","belong","happy","local","worry"]:
    s = df[df[o].notna()]; X = np.column_stack([s.year, pd.factorize(s.district)[0], s.sex, s.age, s.edu, s.income]).astype(float)
    D, Y, W = s.user.values, s[o].values.astype(float), s.w.values/s.w.mean()
    e, m1, m0 = np.zeros(len(s)), np.zeros(len(s)), np.zeros(len(s))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(X, D):
        args = dict(max_iter=120, max_depth=5, learning_rate=.06, random_state=42)
        e[te] = HistGradientBoostingClassifier(**args).fit(X[tr], D[tr], sample_weight=W[tr]).predict_proba(X[te])[:,1].clip(.02,.98)
        for val, arr in [(1,m1),(0,m0)]:
            i = tr[D[tr]==val]; arr[te] = HistGradientBoostingRegressor(**args).fit(X[i], Y[i], sample_weight=W[i]).predict(X[te])
    psi = m1-m0 + D*(Y-m1)/e - (1-D)*(Y-m0)/(1-e); est = np.average(psi, weights=W)
    cl = pd.factorize(s.dy)[0]; G = cl.max()+1; sg = np.bincount(cl, weights=W*(psi-est))
    se = np.sqrt(G/(G-1)*(sg**2).sum())/W.sum()
    rows.append(dict(outcome=o, n=len(s), estimate=est, se=se, p=2*stats.t.sf(abs(est/se), G-1)))
save(rows, "crossfit_aipw.csv")

# 7 subgroups with interaction tests
# (tests continues from above)
df["agec"] = pd.cut(df.age, [0,3,5,6], labels=["13-39","40-59","60+"]).astype(str)
rows=[]
for dim in ["income","agec","zone"]:
    d = df[df.income>0] if dim=="income" else df
    fe = "C(dy)"
    base = COV.replace("+C(income)","") if dim=="income" else COV
    for o in ["life","econ","belong"]:
        tests.append(dict(dimension=dim, outcome=o, interaction_p=interaction_p(d, o, dim, d.w)))
        for lv, g in d.groupby(dim):
            z = smf.wls(f"{o} ~ user + {base} + {fe}", data=g, weights=ow.loc[g.index])
            z = z.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(g.dy)[0]}, use_t=True)
            c=z.conf_int().loc["user"]
            rows.append(dict(dimension=dim, level=lv, outcome=o, n=len(g), estimate=z.params["user"], lo=c[0], hi=c[1], p=z.pvalues["user"]))
save(rows, "subgroups.csv"); save(tests, "interaction_tests.csv")

# 8 stated reasons (questionnaire options 1-5), 2023 and 2025
rows=[]
for y in [2023,2025]:
    for kind in ["sat_reason","dis_reason"]:
        g = df[(df.year==y)&df[kind].notna()]
        for code in range(1,6):
            rows.append(dict(year=y, kind=kind, code=code, n=int((g[kind]==code).sum()), share_wt=100*wm((g[kind]==code).astype(float), g.w)))
save(rows, "reasons.csv")
(OUT/"log.txt").write_text("\n".join(log))
