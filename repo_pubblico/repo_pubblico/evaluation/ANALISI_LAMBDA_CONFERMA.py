import os, numpy as np, pandas as pd
from scipy.stats import rankdata
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
ROOT = os.path.expanduser("~/tesi/cv")
D = [dict(np.load(f"{ROOT}/fold{k}/out_lam2/lam2score_fold{k}.npz")) for k in range(5)]
GRID = [float(x) for x in D[0]["grid"]]
cat = lambda key: np.concatenate([d[key] for d in D])
FOLD, DIS, TOT, GRP, DEG = cat("fold"), cat("dis"), cat("tot"), cat("grp"), cat("deg")
print("righe:", len(DIS), "| malattie:", len(np.unique(DIS)), "| griglia lambda:", GRID)
edges = np.quantile(np.log1p(DEG), np.linspace(0, 1, 6))
band = np.clip(np.searchsorted(edges[1:-1], np.log1p(DEG), side="right"), 0, 4)
GR = {"Low56": GRP == 0, "tot<=10": TOT <= 10, "High56": GRP == 1, "Tutte": np.ones(len(DIS), bool)}
for b in range(5): GR[f"B{b}"] = band == b
LOWD, HIGHD = ["Low56", "tot<=10", "B0"], ["High56", "B3", "B4"]
RR = {(f, l): cat(f"{f}_l{l}_rr") for f in ("E1", "E3") for l in GRID}
PO = {(f, l): cat(f"{f}_l{l}_pos") for f in ("E1", "E3") for l in GRID}
NE = {(f, l): cat(f"{f}_l{l}_neg") for f in ("E1", "E3") for l in GRID}
def auroc(p, n_):
    r = rankdata(np.concatenate([p, n_])); n1, n0 = len(p), len(n_)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
def obj(metric, f, l, rows):
    if metric == "MRR": return 0.5 * (RR[(f, l)][rows & GR["Low56"]].mean() + RR[(f, l)][rows & GR["High56"]].mean())
    return 0.5 * sum(auroc(PO[(f, l)][rows & GR[g]], NE[(f, l)][rows & GR[g]]) for g in ("Low56", "High56"))
CH = {m: {f: [max(GRID, key=lambda l: (round(obj(m, f, l, FOLD != k), 10), -l)) for k in range(5)] for f in ("E1", "E3")} for m in ("MRR", "AUROC")}
print("\n=== A. lambda scelto per fold (selezione annidata sugli altri 4 fold) ===")
for m in ("MRR", "AUROC"):
    for f in ("E1", "E3"): print(f"  obiettivo {m:5s} {f}: {CH[m][f]}")
def per_row(metric, f, kind):
    """valori per riga (MRR) oppure coppie pos/neg (AUROC) con lambda: 'N'=0, 'F'=0.25, 'G'=annidato"""
    lam = np.empty(len(DIS))
    for k in range(5): lam[FOLD == k] = {"N": 0.0, "F": 0.25}.get(kind, CH[metric][f][k] if kind == "G" else 0.0)
    return lam
def series(metric, f, kind):
    lam = per_row(metric, f, kind)
    if metric == "MRR":
        out = np.empty(len(DIS))
        for l in GRID: out[lam == l] = RR[(f, l)][lam == l]
        return out
    p, n_ = np.empty(len(DIS)), np.empty(len(DIS))
    for l in GRID: p[lam == l] = PO[(f, l)][lam == l]; n_[lam == l] = NE[(f, l)][lam == l]
    return p, n_
S = {(m, f, t): series(m, f, t) for m in ("MRR", "AUROC") for f in ("E1", "E3") for t in ("N", "F", "G")}
def val(metric, key, m):
    s = S[(metric,) + key]
    return float(s[m].mean()) if metric == "MRR" else auroc(s[0][m], s[1][m])
print("\n=== B. TABELLA (lambda annidato; N = sola rete, F = 0,25, G = annidato) ===")
rows = []
for g, m in GR.items():
    for metric in ("MRR", "AUROC"):
        r = dict(def_=g, metrica=metric, righe=int(m.sum()))
        for f in ("E1", "E3"):
            for t in ("N", "F", "G"): r[f"{f}_{t}"] = val(metric, (f, t), m)
        rows.append(r)
TAB = pd.DataFrame(rows); print(TAB.round(4).to_string(index=False)); TAB.to_csv(f"{ROOT}/lam2_analysis_summary.csv", index=False)
rng = np.random.default_rng(2148)
uniq = np.unique(DIS); inv = np.searchsorted(uniq, DIS); ND = len(uniq)
NB = 1000; W = rng.multinomial(ND, np.ones(ND) / ND, size=NB).astype(float)
def boot_mrr(d, m):
    Sx = np.bincount(inv[m], weights=d[m], minlength=ND); N = np.bincount(inv[m], minlength=ND).astype(float)
    den = W @ N; ok = den > 0; return (W @ Sx)[ok] / den[ok]
rows_of = [np.where(inv == i)[0] for i in range(ND)]
rngA = np.random.default_rng(2149)
picks = [np.concatenate([rows_of[int(i)] for i in rngA.choice(ND, ND, replace=True)]) for _ in range(300)]
LO, HI = 100 * 0.05 / 3 / 2, 100 * (1 - 0.05 / 3 / 2)
MARGIN = {"MRR": 0.02, "AUROC": 0.01}
def diff_stats(metric, A, B, g, prim):
    m = GR[g]
    if metric == "MRR":
        d = S[(metric,) + A] - S[(metric,) + B]; obs = d[m].mean(); bs = boot_mrr(d, m)
        nf = sum(d[m & (FOLD == k)].mean() > 0 for k in range(5))
    else:
        (pa, na), (pb, nb) = S[(metric,) + A], S[(metric,) + B]
        obs = auroc(pa[m], na[m]) - auroc(pb[m], nb[m]); bs = []
        for ix in picks:
            s = ix[m[ix]]; bs.append(auroc(pa[s], na[s]) - auroc(pb[s], nb[s]) if len(s) > 10 else np.nan)
        bs = np.array(bs); bs = bs[~np.isnan(bs)]
        nf = sum((auroc(pa[m & (FOLD == k)], na[m & (FOLD == k)]) - auroc(pb[m & (FOLD == k)], nb[m & (FOLD == k)])) > 0 for k in range(5))
    lo, hi = np.percentile(bs, [LO, HI] if prim else [2.5, 97.5]); return obs, lo, hi, nf
def compare(metric, name, A, B, defs, prim=True, noninf=False):
    print(f"\n--- [{metric}] {name} ---"); ok = 0
    for g in defs:
        obs, lo, hi, nf = diff_stats(metric, A, B, g, prim)
        s = (lo > -MARGIN[metric]) if noninf else (obs > 0 and lo > 0 and nf >= 4); ok += int(s)
        print(f"  {g:8s} (righe {int(GR[g].sum()):5d}) {obs:+.4f} [{lo:+.4f},{hi:+.4f}] fold>0: {nf}/5 -> {'SI' if s else 'no'}")
    return ok
R = {}
print("\n=== C. REGOLA (IC 98,33%, Bonferroni su 3 confronti per metrica) ===")
for metric in ("MRR", "AUROC"):
    R[(metric, "C1")] = compare(metric, "C1  E3 annidato - E1 annidato, su Low (3 definizioni)", ("E3", "G"), ("E1", "G"), LOWD)
    R[(metric, "C2")] = compare(metric, "C2  E3 annidato - E3 fisso 0,25, su High", ("E3", "G"), ("E3", "F"), HIGHD)
    R[(metric, "C3")] = compare(metric, f"C3  non inferiorita' E3 annidato - E1 annidato, High56 (margine -{MARGIN[metric]})", ("E3", "G"), ("E1", "G"), ["High56"], noninf=True)
print("\n=== D. DESCRITTIVI (IC 95%) ===")
for metric in ("MRR", "AUROC"):
    compare(metric, "E3 annidato - E3 fisso 0,25, su Low", ("E3", "G"), ("E3", "F"), LOWD, prim=False)
    compare(metric, "E1 annidato - E1 fisso 0,25, su Low", ("E1", "G"), ("E1", "F"), LOWD, prim=False)
    compare(metric, "E3 annidato - E1 annidato, su High", ("E3", "G"), ("E1", "G"), HIGHD, prim=False)
    compare(metric, "E3 sola rete - E1 sola rete, su Low", ("E3", "N"), ("E1", "N"), LOWD, prim=False)
print("\n>>> RIASSUNTO REGOLA")
for metric in ("MRR", "AUROC"):
    for p, t, need in (("C1", "E3-E1 su Low", 2), ("C2", "E3 annidato - fisso su High", 2), ("C3", "non inferiorita' su High56", 1)):
        print(f"  [{metric}] {p} ({t}): {'SODDISFATTO' if R[(metric, p)] >= need else 'NON soddisfatto'} ({R[(metric, p)]} definizioni)")
for p in ("C1", "C2", "C3"):
    a, b = R[("MRR", p)] >= (1 if p == "C3" else 2), R[("AUROC", p)] >= (1 if p == "C3" else 2)
    print(f"  {p}: " + ("CONFERMATO su entrambe le metriche" if a and b else "confermato solo su MRR" if a else "confermato solo su AUROC" if b else "NON confermato"))
print("Lettura prefissata: la conclusione si scrive solo per cio' che e' confermato su ENTRAMBE le metriche; se solo su una, si riporta con la dicitura 'confermato solo su MRR/AUROC'.")
