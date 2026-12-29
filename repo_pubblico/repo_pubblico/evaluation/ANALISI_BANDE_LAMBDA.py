import os, numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
ROOT = os.path.expanduser("~/tesi/cv")
GRID = [0.0, 0.1, 0.25, 0.5, 1.0]
COMBOS = [(a, b) for a in GRID for b in GRID]
D = []
for k in range(5):
    a = dict(np.load(f"{ROOT}/fold{k}/out/cvscore_fold{k}.npz"))
    b = dict(np.load(f"{ROOT}/fold{k}/out_lam/lamscore_fold{k}.npz"))
    assert (a["dis"] == b["dis"]).all() and (a["drug"] == b["drug"]).all(), f"fold {k}: righe non allineate"
    a.update({kk: v for kk, v in b.items() if kk.endswith("_rr") or kk == "thr"}); D.append(a)
cat = lambda key: np.concatenate([d[key] for d in D])
FOLD, DIS, TOT, GRP, DEG = cat("fold"), cat("dis"), cat("tot"), cat("grp"), cat("deg")
print("righe:", len(DIS), "| malattie:", len(np.unique(DIS)), "| soglia T per fold:", [float(d["thr"][0]) for d in D])
edges = np.quantile(np.log1p(DEG), np.linspace(0, 1, 6))
band = np.clip(np.searchsorted(edges[1:-1], np.log1p(DEG), side="right"), 0, 4)
GR = {"Low56": GRP == 0, "tot<=10": TOT <= 10, "High56": GRP == 1, "Tutte": np.ones(len(DIS), bool)}
for b in range(5): GR[f"B{b}"] = band == b
def RR(fam, a, b): return cat(f"{fam}_a{a}_b{b}_rr")
RRS = {fam: {c: RR(fam, *c) for c in COMBOS} for fam in ("E1", "E3")}
def objective(fam, combo, rows): r = RRS[fam][combo]; return 0.5 * (r[rows & GR["Low56"]].mean() + r[rows & GR["High56"]].mean())
def select(fam, f, symmetric):
    rows = FOLD != f; cands = [c for c in COMBOS if (c[0] == c[1] or not symmetric)]
    best = max(cands, key=lambda c: (round(objective(fam, c, rows), 10), -(c[0] + c[1]), -c[0])); return best
CH = {fam: {"bande": [select(fam, f, False) for f in range(5)], "G": [select(fam, f, True) for f in range(5)]} for fam in ("E1", "E3")}
def nested_rr(fam, kind):
    out = np.empty(len(DIS))
    for f in range(5):
        out[FOLD == f] = RRS[fam][CH[fam][kind][f]][FOLD == f]
    return out
METH = {}
for fam in ("E1", "E3"):
    METH[(fam, "N")] = RRS[fam][(0.0, 0.0)]; METH[(fam, "F")] = RRS[fam][(0.25, 0.25)]
    METH[(fam, "G")] = nested_rr(fam, "G"); METH[(fam, "bande")] = nested_rr(fam, "bande")
print("\n=== A. (a*, b*) scelti per fold (a = candidate con grado <= T, b = sopra T) ===")
for fam in ("E1", "E3"):
    print(f"  {fam} bande:", CH[fam]["bande"]); print(f"  {fam} globale (a=b):", [c[0] for c in CH[fam]["G"]])
print("\n=== B. TABELLA MRR (selezione annidata) ===")
rows_ = []
for g, m in GR.items():
    r = dict(def_=g, righe=int(m.sum()))
    for fam in ("E1", "E3"):
        for t in ("N", "F", "G", "bande"): r[f"{fam}_{t}"] = METH[(fam, t)][m].mean()
    rows_.append(r)
TAB = pd.DataFrame(rows_); print(TAB.round(4).to_string(index=False)); TAB.to_csv(f"{ROOT}/lam_analysis_summary.csv", index=False)
rng = np.random.default_rng(2146); NB = 1000
uniq = np.unique(DIS); inv = np.searchsorted(uniq, DIS); ND = len(uniq)
W = rng.multinomial(ND, np.ones(ND) / ND, size=NB).astype(float)
def boot(d, m):
    S = np.bincount(inv[m], weights=d[m], minlength=ND); N = np.bincount(inv[m], minlength=ND).astype(float)
    den = W @ N; ok = den > 0; return (W @ S)[ok] / den[ok]
LO, HI = 100 * 0.05 / 3 / 2, 100 * (1 - 0.05 / 3 / 2)
LOWD, HIGHD = ["Low56", "tot<=10", "B0"], ["High56", "B3", "B4"]
def compare(name, A, B, defs, prim):
    print(f"\n--- {name} ---"); ok = 0
    for g in defs:
        m = GR[g]; d = A - B; obs = d[m].mean(); bs = boot(d, m)
        lo, hi = np.percentile(bs, [LO, HI] if prim else [2.5, 97.5]); nf = sum(d[m & (FOLD == k)].mean() > 0 for k in range(5))
        s = obs > 0 and lo > 0 and nf >= 4; ok += int(s)
        print(f"  {g:8s} (righe {int(m.sum()):5d}) {obs:+.4f} [{lo:+.4f},{hi:+.4f}] fold>0: {nf}/5 -> {'SI' if s else 'no'}")
    return ok
print("\n=== C. REGOLA (E3; IC 98,33%) ===")
R = {}
R["P1"] = compare("P1  E3 bande - E3 fisso 0,25, su Low", METH[("E3", "bande")], METH[("E3", "F")], LOWD, True)
R["P2"] = compare("P2  E3 bande - E3 fisso 0,25, su High", METH[("E3", "bande")], METH[("E3", "F")], HIGHD, True)
R["P3"] = compare("P3  E3 bande - E3 globale annidato, su Low (controllo pulito)", METH[("E3", "bande")], METH[("E3", "G")], LOWD, True)
print("\n=== D. DESCRITTIVI (IC 95%) ===")
compare("E3 bande - E3 globale, su High", METH[("E3", "bande")], METH[("E3", "G")], HIGHD, False)
compare("E1 bande - E1 fisso 0,25, su Low", METH[("E1", "bande")], METH[("E1", "F")], LOWD, False)
compare("E1 bande - E1 fisso 0,25, su High", METH[("E1", "bande")], METH[("E1", "F")], HIGHD, False)
compare("E1 bande - E1 globale, su Low", METH[("E1", "bande")], METH[("E1", "G")], LOWD, False)
compare("E3 bande - E1 bande, su Low", METH[("E3", "bande")], METH[("E1", "bande")], LOWD, False)
compare("E3 bande - E1 bande, su High", METH[("E3", "bande")], METH[("E1", "bande")], HIGHD, False)
print("\n>>> RIASSUNTO REGOLA")
for p, t in (("P1", "bande-F su Low"), ("P2", "bande-F su High"), ("P3", "bande-G su Low")):
    print(f"  {p} ({t}): {'SODDISFATTO' if R[p] >= 2 else 'NON soddisfatto'} ({R[p]}/3 definizioni)")
print("Lettura prefissata: P3 soddisfatto -> il grado aiuta davvero le Low. P3 no ma P1/P2 si' -> solo lambda meglio calibrato. Nessuno -> quarta chiusura negativa della famiglia.")
