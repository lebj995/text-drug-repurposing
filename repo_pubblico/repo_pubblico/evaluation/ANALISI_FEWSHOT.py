# Uso (cartella ~/tesi, ambiente tesi):  python ANALISI_FEWSHOT.py 2>&1 | tee ~/tesi/fewshot.txt
# Per ogni k (farmaci noti mostrati per malattia) e ogni definizione di "poche connessioni": MRR con k farmaci noti contro k=0 SULLE STESSE RIGHE,
# per E1 (senza testo) ed E3 (con testo), e E3-E1 a ogni k. IC 95% per malattia (bootstrap su malattie). Descrittivo, nessuna soglia.
import os, numpy as np, pandas as pd
ROOT = os.path.expanduser(os.environ.get("TESI_CV", "~/tesi/cv")); NB = 1000
F = [dict(np.load(f"{ROOT}/fold{k}/out_fewshot/fewshot_fold{k}.npz")) for k in range(5)]
KS = [int(k) for k in F[0]["ks"]]; LAMS = [float(l) for l in F[0]["lams"]]
KS = [k for k in KS if any(f"k{k}_rows" in f for f in F)]
rng = np.random.default_rng(163)
def stack(k, key): return np.concatenate([f[f"k{k}_{key}"] for f in F if f"k{k}_{key}" in f])
def stack_rr(K, k, lam): return np.concatenate([f[f"{K}_k{k}_l{lam}_rr"] for f in F if f"{K}_k{k}_l{lam}_rr" in f])
def rr0_for(K, lam, k):   # rr a k=0 sulle stesse righe valutate a k
    out = []
    for f in F:
        if f"k{k}_rows" not in f: continue
        out.append(f[f"{K}_k0_l{lam}_rr"][f[f"k{k}_rows"]])
    return np.concatenate(out)
def fold_of(k): return np.concatenate([np.full(len(f[f"k{k}_rows"]), i) for i, f in enumerate(F) if f"k{k}_rows" in f])
print("Fold letti:", len(F), "| k:", KS, "| lambda:", LAMS)
print("Righe valutate per k (malattie con almeno k+1 farmaci noti; le coppie mostrate sono escluse):")
for k in KS: print(f"  k={k}: {len(stack(k, 'dis'))} coppie, {len(np.unique(stack(k, 'dis')))} malattie")
def defs(k):
    deg, tot, grp = stack(k, "deg"), stack(k, "tot"), stack(k, "grp")
    return {"Low56": grp == 0, "tot<=10": tot <= 10, "deg<=10": deg <= 10, "deg<=4": deg <= 4, "High56": grp == 1, "Tutte": np.ones(len(deg), bool)}
def ci(d, dis, m):
    u, inv = np.unique(dis, return_inverse=True); ND = len(u)
    W = rng.multinomial(ND, np.ones(ND) / ND, size=NB).astype(float)
    S = np.bincount(inv[m], weights=d[m], minlength=ND); N = np.bincount(inv[m], minlength=ND).astype(float)
    den = W @ N; ok = den > 0; b = (W @ S)[ok] / den[ok]
    return d[m].mean(), np.quantile(b, 0.025), np.quantile(b, 0.975)
def fmt(t): return f"{t[0]:+.3f}[{t[1]:+.3f},{t[2]:+.3f}]"
rows = []
for lam in LAMS:
    print(f"\n######## lambda {lam} ({'sola rete' if lam == 0 else 'rete + kNN'}) ########")
    print("Ogni riga: MRR con k=0 -> MRR con k farmaci noti (stesse righe), poi il guadagno [IC95 per malattia]; E1 = senza testo, E3 = con testo, E3-E1 = effetto del testo a quel k")
    for g in ("Low56", "tot<=10", "deg<=10", "deg<=4", "High56", "Tutte"):
        print(f"\n--- {g} ---")
        print("   k |  malattie  coppie | E1: k=0 -> k      guadagno E1            | E3: k=0 -> k      guadagno E3            | E3-E1 a k")
        for k in KS:
            m = defs(k)[g]; dis = stack(k, "dis")
            if m.sum() < 20 or len(np.unique(dis[m])) < 10: print(f"  {k:2d} | troppo poche righe ({int(m.sum())})"); continue
            r = {K: (rr0_for(K, lam, k), stack_rr(K, k, lam)) for K in ("E1", "E3")}
            gE1 = ci(r["E1"][1] - r["E1"][0], dis, m); gE3 = ci(r["E3"][1] - r["E3"][0], dis, m)
            tx = ci(r["E3"][1] - r["E1"][1], dis, m)
            fo = fold_of(k); tpos = sum(((r["E3"][1] - r["E1"][1])[m & (fo == i)].mean() > 0) for i in range(5) if (m & (fo == i)).any()); tn = len({i for i in range(5) if (m & (fo == i)).any()})
            print(f"  {k:2d} | {len(np.unique(dis[m])):8d} {int(m.sum()):7d} | {r['E1'][0][m].mean():.3f} -> {r['E1'][1][m].mean():.3f}  {fmt(gE1)} | {r['E3'][0][m].mean():.3f} -> {r['E3'][1][m].mean():.3f}  {fmt(gE3)} | {fmt(tx)} {tpos}/{tn}")
            rows.append(dict(lam=lam, definizione=g, k=k, malattie=len(np.unique(dis[m])), righe=int(m.sum()), E1_k0=r["E1"][0][m].mean(), E1_k=r["E1"][1][m].mean(), E3_k0=r["E3"][0][m].mean(), E3_k=r["E3"][1][m].mean(),
                             gain_E1=gE1[0], gain_E1_lo=gE1[1], gain_E1_hi=gE1[2], gain_E3=gE3[0], gain_E3_lo=gE3[1], gain_E3_hi=gE3[2], testo=tx[0], testo_lo=tx[1], testo_hi=tx[2]))
pd.DataFrame(rows).to_csv(os.path.expanduser("~/tesi/fewshot_long.csv"), index=False)
print("\nScritto ~/tesi/fewshot_long.csv")
