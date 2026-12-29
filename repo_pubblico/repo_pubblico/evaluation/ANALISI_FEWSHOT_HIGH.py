# Solo CPU, nessun addestramento e nessuna GPU: i punteggi per riga sono gia' salvati in
# ~/tesi/cv/fold*/out_fewshot/fewshot_fold*.npz (rr di E1 ed E3 per ogni k e per lambda 0 e 0,25, con il deg per riga),
# quindi deg>10 e' soltanto una maschera sugli array esistenti.
# Uso (cartella ~/tesi, ambiente tesi):  python ANALISI_FEWSHOT_HIGH.py 2>&1 | tee ~/tesi/fewshot_high.txt
#
# PERCHE' UN FILE A PARTE. ANALISI_FEWSHOT.py (riga 25) definisce i gruppi Low56 / tot<=10 / deg<=10 / deg<=4 /
# High56 / Tutte: manca il solo deg>10, che e' l'High della definizione principale della tesi (Low = grado
# STRUTTURALE <= 10 archi orientati, High = il resto). Qui si aggiunge quel gruppo senza toccare lo script
# originale, cosi' i numeri gia' in tesi restano quelli di prima.
#
# Convenzioni IDENTICHE a ANALISI_FEWSHOT.py: il confronto con k=0 e' SULLE STESSE RIGHE valutate a quel k
# (il sottoinsieme si restringe al crescere di k, perche' servono almeno k+1 farmaci noti e le coppie mostrate
# sono escluse dalla valutazione); IC 95% bootstrap per MALATTIA, 1.000 ripetizioni; MRR con la sola rete
# (lambda 0) e con il kNN (lambda 0,25).
#
# NOTA SUL BOOTSTRAP: in ANALISI_FEWSHOT.py i pesi del bootstrap sono estratti dentro ci(), quindi dipendono
# dall'ORDINE delle chiamate. Qui il generatore viene riseminato per ogni cella, cosi' il risultato non dipende
# da quali gruppi si stampano: le stime puntuali coincidono con quelle gia' salvate, gli estremi degli
# intervalli del gruppo "Tutte" possono differire nell'ultima cifra. Il controllo a fine file lo verifica.
import os, numpy as np, pandas as pd

ROOT = os.path.expanduser(os.environ.get("TESI_CV", "~/tesi/cv"))
OUT = os.path.expanduser(os.environ.get("TESI_OUT", "~/tesi"))
NB = 1000
F = [dict(np.load(f"{ROOT}/fold{k}/out_fewshot/fewshot_fold{k}.npz")) for k in range(5)]
KS = [int(k) for k in F[0]["ks"]]
LAMS = [f"{float(l)}" for l in F[0]["lams"]]


def stack(k, key): return np.concatenate([f[f"k{k}_{key}"] for f in F if f"k{k}_{key}" in f])
def stack_rr(K, k, lam): return np.concatenate([f[f"{K}_k{k}_l{lam}_rr"] for f in F if f"{K}_k{k}_l{lam}_rr" in f])


def rr0_for(K, lam, k):
    """rr a k=0 sulle STESSE righe valutate a k"""
    return np.concatenate([f[f"{K}_k0_l{lam}_rr"][f[f"k{k}_rows"]] for f in F if f"k{k}_rows" in f])


def fold_of(k):
    return np.concatenate([np.full(len(f[f"k{k}_rows"]), i) for i, f in enumerate(F) if f"k{k}_rows" in f])


def gruppi(k):
    deg = stack(k, "deg")
    return {"deg>10": deg > 10, "Tutte": np.ones(len(deg), bool)}


def ci(d, dis, m):
    """media e IC 95% bootstrap per malattia; generatore riseminato per rendere la cella indipendente dall'ordine"""
    u, inv = np.unique(dis, return_inverse=True); ND = len(u)
    W = np.random.default_rng(163).multinomial(ND, np.ones(ND) / ND, size=NB).astype(float)
    S = np.bincount(inv[m], weights=d[m], minlength=ND); N = np.bincount(inv[m], minlength=ND).astype(float)
    den = W @ N; ok = den > 0; b = (W @ S)[ok] / den[ok]
    return d[m].mean(), np.quantile(b, 0.025), np.quantile(b, 0.975)


def nfold(d, m, fo):
    pos = sum((d[m & (fo == i)].mean() > 0) for i in range(5) if (m & (fo == i)).any())
    tot = len({i for i in range(5) if (m & (fo == i)).any()})
    return f"{pos}/{tot}"


def fmt(t): return f"{t[0]:+.3f}[{t[1]:+.3f},{t[2]:+.3f}]"


print("few-shot: archi indication di k farmaci noti rimessi nel grafo SOLO al test; checkpoint zero-shot E1 ed E3 (seed 5-6, 5 fold).")
print("Nessun addestramento, nessuna GPU: ricalcolo dai punteggi per riga gia' salvati.")
print(f"fold letti: {len(F)} | k: {KS} | lambda: {LAMS}")
print("righe valutate per k (malattie con almeno k+1 farmaci noti; le coppie mostrate sono escluse dalla valutazione):")
for k in KS:
    print(f"  k={k}: {len(stack(k, 'dis'))} coppie, {len(np.unique(stack(k, 'dis')))} malattie")

RIGHE = []
for lam in LAMS:
    eti = "sola rete" if float(lam) == 0 else f"rete + kNN (lambda {lam})"
    print("\n" + "#" * 134)
    print(f"lambda {lam} -- {eti}")
    print("#" * 134)
    for g in ("deg>10", "Tutte"):
        print(f"\n--- {g} ---")
        print("   k | malattie  coppie |  E1: k=0 -> k    guadagno E1 [IC95]       fold |  E3: k=0 -> k    guadagno E3 [IC95]       fold |  E3-E1 a k [IC95]            fold")
        for k in KS:
            m = gruppi(k)[g]; dis = stack(k, "dis"); fo = fold_of(k)
            if m.sum() < 20 or len(np.unique(dis[m])) < 10:
                print(f"  {k:2d} | troppo poche righe ({int(m.sum())})"); continue
            r = {K: (rr0_for(K, lam, k), stack_rr(K, k, lam)) for K in ("E1", "E3")}
            d1, d3 = r["E1"][1] - r["E1"][0], r["E3"][1] - r["E3"][0]
            dt = r["E3"][1] - r["E1"][1]
            g1, g3, gt = ci(d1, dis, m), ci(d3, dis, m), ci(dt, dis, m)
            print(f"  {k:2d} | {len(np.unique(dis[m])):8d} {int(m.sum()):7d} |"
                  f"  {r['E1'][0][m].mean():.3f} -> {r['E1'][1][m].mean():.3f}  {fmt(g1)}  {nfold(d1, m, fo):>5} |"
                  f"  {r['E3'][0][m].mean():.3f} -> {r['E3'][1][m].mean():.3f}  {fmt(g3)}  {nfold(d3, m, fo):>5} |"
                  f"  {fmt(gt)}  {nfold(dt, m, fo):>5}")
            RIGHE.append(dict(lam=float(lam), definizione=g, k=k,
                              malattie=len(np.unique(dis[m])), righe=int(m.sum()),
                              E1_k0=r["E1"][0][m].mean(), E1_k=r["E1"][1][m].mean(),
                              E3_k0=r["E3"][0][m].mean(), E3_k=r["E3"][1][m].mean(),
                              gain_E1=g1[0], gain_E1_lo=g1[1], gain_E1_hi=g1[2], gain_E1_fold=nfold(d1, m, fo),
                              gain_E3=g3[0], gain_E3_lo=g3[1], gain_E3_hi=g3[2], gain_E3_fold=nfold(d3, m, fo),
                              testo=gt[0], testo_lo=gt[1], testo_hi=gt[2], testo_fold=nfold(dt, m, fo)))

D = pd.DataFrame(RIGHE)
D.to_csv(f"{OUT}/fewshot_high.csv", index=False)

# ---- controllo: le stime puntuali del gruppo "Tutte" devono coincidere con quelle gia' salvate in fewshot_long.csv ----
print("\n" + "=" * 134)
print("CONTROLLO: il gruppo 'Tutte' esisteva gia' in fewshot_long.csv -- le stime puntuali devono coincidere")
print("=" * 134)
vecchio = f"{OUT}/fewshot_long.csv"
if not os.path.exists(vecchio):
    print("  fewshot_long.csv assente: controllo non eseguibile")
else:
    V = pd.read_csv(vecchio)
    col = ["E1_k0", "E1_k", "E3_k0", "E3_k", "gain_E1", "gain_E3", "testo", "malattie", "righe"]
    peggio, n = 0.0, 0
    for _, r in D[D.definizione == "Tutte"].iterrows():
        w = V[(V.definizione == "Tutte") & (V.k == r.k) & (np.isclose(V.lam, r.lam))]
        if w.empty:
            print(f"  lambda {r.lam} k={r.k}: assente nel file vecchio"); continue
        w = w.iloc[0]
        d = max(abs(float(r[c]) - float(w[c])) for c in col)
        peggio = max(peggio, d); n += 1
        print(f"  lambda {r.lam} k={int(r.k)}: max scarto sulle stime puntuali {d:.2e}")
    # la soglia e' 1e-6 e non 1e-9 perche' fewshot_long.csv salva i float in forma decimale troncata:
    # il giro di scrittura-rilettura introduce da solo scarti dell'ordine di 1e-8, che non sono differenze di calcolo.
    print(f"\n  {n} celle confrontate | peggior scarto {peggio:.2e} (precisione di scrittura del CSV ~1e-8) | "
          + ("RIPRODOTTO" if peggio < 1e-6 else "DISCORDANTE -- verificare"))
print(f"\nScritto: {OUT}/fewshot_high.csv")
