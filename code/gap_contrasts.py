"""Change in the income gap for every contrast between income categories (Supplementary Table S10).
Usage: INCHEON_SURVEY=/path/to/merged.parquet OUTDIR=results python gap_contrasts.py gaps.py results"""
import sys,io,contextlib,pathlib,pandas as pd
src=pathlib.Path(sys.argv[1])
code=src.read_text(encoding="utf-8").split("# uptake by income category")[0]
ns={"__file__":str(src)}
with contextlib.redirect_stdout(io.StringIO()): exec(code,ns)
H,A,contrast=ns["H"],ns["A"],ns["contrast"]; ADJ=" + C(sex) + C(age) + C(edu)"
sets=[("6+ vs <2",[4],[1]),("6+ vs <4",[4],[1,2]),("6+ vs <6",[4],[1,2,3]),("4+ vs <2",[3,4],[1]),("4+ vs <4",[3,4],[1,2]),("2+ vs <2",[2,3,4],[1]),("4-6 vs <2",[3],[1]),("2-4 vs <2",[2],[1]),("6+ vs 2-4",[4],[2])]
rows=[]
for sname,d0,a in [("heads",H,2021),("all",A,2023)]:
    for lab,hi,lo in sets:
        d=d0[d0.income.isin(hi+lo)&d0.year.isin([a,2025])].copy()
        d["x"]=d.income.isin(hi).astype(int); d["later"]=(d.year==2025).astype(int); d["xl"]=d.x*d.later
        for adj in ["unadj","adj"]:
            rhs="later" if adj=="unadj" else "C(year)*(C(sex) + C(age) + C(edu))"
            r=contrast(d,f"user100 ~ x + xl + {rhs}","xl")
            g=[contrast(d[d.year==y],"user100 ~ x"+(ADJ if adj=="adj" else ""),"x",B=99)["estimate"] for y in [a,2025]]
            rows.append(dict(sample=sname,years=f"{a}-2025",contrast=lab,model=adj,gap_first=g[0],gap_2025=g[1],change=r["estimate"],lo=r["lo"],hi=r["hi"],p_wild=r["p_wild"]))
o=pd.DataFrame(rows); o.to_csv(pathlib.Path(sys.argv[2])/"gap_alt_contrasts.csv",index=False)
pd.set_option("display.width",200); print(o.round(3).to_string(index=False))
