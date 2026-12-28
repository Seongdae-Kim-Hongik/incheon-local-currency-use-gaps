"""Income and district gaps in past-year use of Incheon e-eum, 2021-2025 (the three waves with a comparable item).
Usage: INCHEON_SURVEY=/path/to/merged.parquet OUTDIR=results python gaps.py"""
import os, pathlib, warnings
import numpy as np, pandas as pd, patsy, statsmodels.formula.api as smf
warnings.filterwarnings("ignore")
exec(open(pathlib.Path(__file__).with_name("analysis.py"), encoding="utf-8").read().split("# Item wording")[0])
exec("def wcb" + open(pathlib.Path(__file__).with_name("analysis.py"), encoding="utf-8").read().split("def wcb")[1].split("\ndef fit(")[0])

# head of household and household weight (2021 income is recorded for heads only)
R = RAW
head = pd.Series(False, index=R.index); hw = pd.Series(np.nan, index=R.index)
for y, h, w in [(2021, R["가구월평균소득"].notna(), "WT1_가구주가중치"), (2023, R["가구주원_구분"]==1, "가구주가중치"), (2025, R["가구원_구분"]==1, "가구_가중치")]:
    m = (R["연도"]==y) & h; head[m] = True; hw[m] = R.loc[m, w]
order = np.concatenate([R.index[R["연도"]==y] for y in [2019,2021,2023,2025]])
df["head"] = head.loc[order].values; df["hw"] = hw.loc[order].values
df = df[df.year>=2021].copy(); df["user100"] = 100.0*df.user
H = df[df["head"]].copy()
assert H.hw.notna().all() and (H.income>0).all()
H["w"] = H.hw/H.groupby("year").hw.transform("mean")
A = df[(df.year>=2023) & (df.income>0)].copy()          # every respondent aged 13+, household income of the household

def ridit(d):   # weighted relative income rank (0-1) within wave; robust to the upward shift of nominal brackets
    out = pd.Series(np.nan, index=d.index)
    for y, g in d.groupby("year"):
        s = g.groupby("income").w.sum(); s = s/s.sum(); mid = s.cumsum() - s/2
        out[g.index] = g.income.map(mid)
    return out
H["rank"] = ridit(H); A["rank"] = ridit(A)

def contrast(d, formula, term, B=9999):
    """coefficient of `term`; CR1 by district with t(G-1), wild cluster bootstrap P, and HC1 (respondent-level) interval"""
    y, X = patsy.dmatrices(formula, d, return_type="dataframe"); j = list(X.columns).index(term)
    cr = smf.wls(formula, data=d, weights=d.w).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.district)[0]}, use_t=True)
    hc = smf.wls(formula, data=d, weights=d.w).fit(cov_type="HC1")
    ci, ch = cr.conf_int().loc[term], hc.conf_int().loc[term]
    return dict(estimate=cr.params[term], lo=ci[0], hi=ci[1], p_cluster=cr.pvalues[term], p_wild=wcb(y.iloc[:,0], X, j, d.district, d.w, B=B),
                hc_lo=ch[0], hc_hi=ch[1], hc_p=hc.pvalues[term], n=len(d))

# uptake by income category and wave
rows=[]
for sample, d in [("household heads", H), ("all respondents", A)]:
    for (y, k), g in d.groupby(["year","income"]):
        rows.append(dict(sample=sample, year=y, income=int(k), n=len(g), users=int(g.user.sum()), adopt=np.average(g.user100, weights=g.w),
                         share=100*g.w.sum()/d[d.year==y].w.sum()))
pd.DataFrame(rows).to_csv(OUT/"gap_uptake.csv", index=False)

rows=[]
ADJ = " + C(sex) + C(age) + C(edu)"
for sample, d, waves in [("household heads", H, [2021,2023,2025]), ("all respondents", A, [2023,2025])]:
    d = d.copy(); d["high"] = (d.income==4).astype(int); d["low"] = (d.income==1).astype(int)
    for measure in ["top minus bottom", "slope index"]:
        base = d[d.income.isin([1,4])] if measure=="top minus bottom" else d
        x = "high" if measure=="top minus bottom" else "rank"
        for adj, cov in [("unadjusted", ""), ("adjusted", ADJ)]:
            for y in waves:
                rows.append(dict(sample=sample, measure=measure, model=adj, quantity=str(y), **contrast(base[base.year==y], f"user100 ~ {x}{cov}", x)))
            for a, b in ([(2021,2025),(2021,2023),(2023,2025)] if 2021 in waves else [(2023,2025)]):
                s = base[base.year.isin([a,b])].copy(); s["later"] = (s.year==b).astype(int); s["xl"] = s[x]*s.later
                rhs = "later" if not cov else "C(year)*(C(sex) + C(age) + C(edu))"   # adjusted: covariate effects may differ by wave
                rows.append(dict(sample=sample, measure=measure, model=adj, quantity=f"change {a}-{b}", **contrast(s, f"user100 ~ {x} + xl + {rhs}", "xl")))
# change within the bottom and top income categories
for k, lab in [(1,"bottom category"),(4,"top category")]:
    s = H[(H.income==k)&(H.year.isin([2021,2025]))].copy(); s["later"] = (s.year==2025).astype(int)
    rows.append(dict(sample="household heads", measure=lab, model="unadjusted", quantity="change 2021-2025", **contrast(s, "user100 ~ later", "later")))
pd.DataFrame(rows).to_csv(OUT/"gap_income.csv", index=False)

# district gaps (all respondents aged 13+)
rows=[]
for y in [2021,2023,2025]:
    d = df[df.year==y]; a = d.groupby("district").apply(lambda g: np.average(g.user100, weights=g.w))
    for k, v in a.items(): rows.append(dict(year=y, district=k, adopt=v, n=int((d.district==k).sum()), sd=a.std(ddof=0), range=a.max()-a.min()))
pd.DataFrame(rows).to_csv(OUT/"gap_district_uptake.csv", index=False)
rows=[]
df["rural"] = (df.zone=="Rural/island").astype(int)
for x, lab in [("topup","own-card districts minus others"),("rural","rural/island minus others")]:
    for y in [2021,2023,2025]:
        rows.append(dict(measure=lab, quantity=str(y), **contrast(df[df.year==y], f"user100 ~ {x} + C(sex) + C(age) + C(edu)", x)))
    for a, b in [(2021,2025),(2021,2023),(2023,2025)]:
        s = df[df.year.isin([a,b])].copy(); s["later"] = (s.year==b).astype(int); s["xl"] = s[x]*s.later
        rows.append(dict(measure=lab, quantity=f"change {a}-{b}", **contrast(s, f"user100 ~ {x} + xl + C(year)*(C(sex) + C(age) + C(edu))", "xl")))
pd.DataFrame(rows).to_csv(OUT/"gap_district.csv", index=False)
pd.set_option("display.width", 250)
for f in ["gap_uptake","gap_income","gap_district","gap_district_uptake"]:
    print("\n##", f); print(pd.read_csv(OUT/f"{f}.csv").round(3).to_string(index=False))
