# Solo CPU, nessun addestramento e nessuna GPU: legge i punteggi per riga gia' salvati in
# ~/tesi/cv/fold*/out_fewshot/fewshot_fold*.npz (rr di E1 ed E3 per ogni k e per lambda 0 e 0,25, con deg per riga).
# Uso (cartella ~/tesi, ambiente tesi):  python ANALISI_FEWSHOT_TUTTO.py 2>&1 | tee ~/tesi/fewshot_tutto.txt
#
# Unifica ANALISI_FEWSHOT.py (Low56, tot<=10, deg<=10, deg<=4, High56, Tutte) e ANALISI_FEWSHOT_HIGH.py (deg>10).
# Non sovrascrive niente: scrive fewshot_tutto.csv e verifica di riprodurre fewshot_long.csv e fewshot_high.csv.
#
# ---------------------------------------------------------------------------------------------------------------
# DUE CONVENZIONI DI BOOTSTRAP, E PERCHE' VANNO TENUTE ENTRAMBE
# ---------------------------------------------------------------------------------------------------------------
# I due script di partenza estraggono i pesi del bootstrap in modo diverso, e la differenza NON e' innocua:
#   - ANALISI_FEWSHOT.py crea UN SOLO generatore (seed 163) e ne pesca dentro ci() a ogni chiamata. I pesi di una
#     cella dipendono quindi da quante chiamate l'hanno preceduta, cioe' dall'ordine dei cicli: lambda esterno,
#     poi i sei gruppi nel loro ordine, poi k, e per ogni cella tre estrazioni (guadagno E1, guadagno E3, E3-E1).
#     Aggiungere un gruppo in mezzo a quei cicli sposterebbe i pesi di tutte le celle successive e cambierebbe gli
#     estremi degli intervalli gia' pubblicati in tesi.
#   - ANALISI_FEWSHOT_HIGH.py risemina il generatore dentro ci(), cioe' a OGNI CHIAMATA: il risultato non dipende
#     dall'ordine, e le tre quantita' di una stessa cella (guadagno E1, guadagno E3, E3-E1) sono valutate sullo
#     STESSO ricampionamento di malattie, il che le rende confrontabili fra loro.
# Per riprodurre ESATTAMENTE entrambi i file, qui si conservano tutte e due:
#   modo "sequenziale"    -> i sei gruppi storici, con lo stesso identico ordine di consumo dell'originale;
#   modo "per-chiamata"   -> deg>10, generatore riseminato a ogni singola stima.
# I gruppi del primo modo pescano da `rng_seq` e NESSUN altro calcolo tocca quel generatore, altrimenti la
# riproduzione salterebbe. Le STIME PUNTUALI (MRR e guadagni) sono deterministiche e non dipendono da nulla di
# tutto questo: cambiano solo gli estremi degli intervalli, e solo nell'ultima cifra.
# Per un lavoro nuovo il modo giusto e' "per-cella"; il "sequenziale" esiste solo per non muovere i numeri in tesi.
# ---------------------------------------------------------------------------------------------------------------
#
# Convenzioni di merito, comuni: il confronto con k=0 e' SULLE STESSE RIGHE valutate a quel k (il sottoinsieme si
# restringe al crescere di k: servono almeno k+1 farmaci noti e le coppie mostrate sono escluse dalla valutazione);
# IC 95% bootstrap per MALATTIA, 1.000 ripetizioni; MRR con la sola rete (lambda 0) e con il kNN (lambda 0,25).
import os, numpy as np, pandas as pd

ROOT = os.path.expanduser(os.environ.get("TESI_CV", "~/tesi/cv"))
OUT = os.path.expanduser(os.environ.get("TESI_OUT", "~/tesi"))
NB = 1000
SEED = 163

F = [dict(np.load(f"{ROOT}/fold{k}/out_fewshot/fewshot_fold{k}.npz")) for k in range(5)]
KS = [int(k) for k in F[0]["ks"]]
LAMS = [float(l) for l in F[0]["lams"]]

# ordine STORICO dei gruppi: non va cambiato, il modo sequenziale ci si appoggia
GRUPPI_SEQ = ("Low56", "tot<=10", "deg<=10", "deg<=4", "High56", "Tutte")
GRUPPI_CELLA = ("deg>10",)

rng_seq = np.random.default_rng(SEED)   # riservato ai gruppi storici, in quell'ordine


def stack(k, key): return np.concatenate([f[f"k{k}_{key}"] for f in F if f"k{k}_{key}" in f])
def stack_rr(K, k, lam): return np.concatenate([f[f"{K}_k{k}_l{lam}_rr"] for f in F if f"{K}_k{k}_l{lam}_rr" in f])


def rr0_for(K, lam, k):
    """rr a k=0 sulle STESSE righe valutate a k"""
    return np.concatenate([f[f"{K}_k0_l{lam}_rr"][f[f"k{k}_rows"]] for f in F if f"k{k}_rows" in f])


def fold_of(k):
    return np.concatenate([np.full(len(f[f"k{k}_rows"]), i) for i, f in enumerate(F) if f"k{k}_rows" in f])


def defs(k):
    deg, tot, grp = stack(k, "deg"), stack(k, "tot"), stack(k, "grp")
    return {"Low56": grp == 0, "tot<=10": tot <= 10, "deg<=10": deg <= 10, "deg<=4": deg <= 4,
            "High56": grp == 1, "Tutte": np.ones(len(deg), bool), "deg>10": deg > 10}


def ci(d, dis, m, gen=None):
    """media e IC 95% bootstrap per malattia. ND conta TUTTE le malattie di quel k, non solo quelle del gruppo:
    e' cosi' nell'originale e va mantenuto, perche' fissa la dimensione dell'estrazione."""
    u, inv = np.unique(dis, return_inverse=True); ND = len(u)
    if gen is None: gen = np.random.default_rng(SEED)   # modo per-chiamata: stessi pesi per le tre stime della cella
    W = gen.multinomial(ND, np.ones(ND) / ND, size=NB).astype(float)
    S = np.bincount(inv[m], weights=d[m], minlength=ND); N = np.bincount(inv[m], minlength=ND).astype(float)
    den = W @ N; ok = den > 0; b = (W @ S)[ok] / den[ok]
    return d[m].mean(), np.quantile(b, 0.025), np.quantile(b, 0.975)


def nfold(d, m, fo):
    pos = sum((d[m & (fo == i)].mean() > 0) for i in range(5) if (m & (fo == i)).any())
    tot = len({i for i in range(5) if (m & (fo == i)).any()})
    return f"{pos}/{tot}"


def fmt(t): return f"{t[0]:+.3f}[{t[1]:+.3f},{t[2]:+.3f}]"


print("FEW-SHOT: archi indication di k farmaci noti rimessi nel grafo SOLO al momento del test,")
print("valutando i checkpoint zero-shot di E1 ed E3 (seed 5-6, 5 fold). Nessun addestramento, nessuna GPU.")
print(f"fold letti: {len(F)} | k: {KS} | lambda: {LAMS}")
print("righe valutate per k (malattie con almeno k+1 farmaci noti; le coppie mostrate sono escluse):")
for k in KS:
    print(f"  k={k}: {len(stack(k, 'dis'))} coppie, {len(np.unique(stack(k, 'dis')))} malattie")
print("\nbootstrap: 'sequenziale' per i sei gruppi storici (riproduce fewshot_long.csv), 'per-chiamata' per deg>10")
print("(riproduce fewshot_high.csv). Differenza solo sugli estremi degli intervalli; le stime puntuali coincidono.")

RIGHE = []
INTESTA = ("   k | malattie  coppie |  E1: k=0 -> k    guadagno E1 [IC95]       fold |"
           "  E3: k=0 -> k    guadagno E3 [IC95]       fold |  E3-E1 a k [IC95]            fold")


def cella(lam, g, k, gen):
    m = defs(k)[g]; dis = stack(k, "dis"); fo = fold_of(k)
    if m.sum() < 20 or len(np.unique(dis[m])) < 10:
        print(f"  {k:2d} | troppo poche righe ({int(m.sum())})"); return
    r = {K: (rr0_for(K, lam, k), stack_rr(K, k, lam)) for K in ("E1", "E3")}
    d1, d3 = r["E1"][1] - r["E1"][0], r["E3"][1] - r["E3"][0]
    dt = r["E3"][1] - r["E1"][1]
    # ORDINE DELLE ESTRAZIONI: guadagno E1, guadagno E3, E3-E1. Non invertirlo nel modo sequenziale.
    g1 = ci(d1, dis, m, gen); g3 = ci(d3, dis, m, gen); gt = ci(dt, dis, m, gen)
    print(f"  {k:2d} | {len(np.unique(dis[m])):8d} {int(m.sum()):7d} |"
          f"  {r['E1'][0][m].mean():.3f} -> {r['E1'][1][m].mean():.3f}  {fmt(g1)}  {nfold(d1, m, fo):>5} |"
          f"  {r['E3'][0][m].mean():.3f} -> {r['E3'][1][m].mean():.3f}  {fmt(g3)}  {nfold(d3, m, fo):>5} |"
          f"  {fmt(gt)}  {nfold(dt, m, fo):>5}")
    RIGHE.append(dict(lam=lam, definizione=g, k=k,
                      malattie=len(np.unique(dis[m])), righe=int(m.sum()),
                      E1_k0=r["E1"][0][m].mean(), E1_k=r["E1"][1][m].mean(),
                      E3_k0=r["E3"][0][m].mean(), E3_k=r["E3"][1][m].mean(),
                      gain_E1=g1[0], gain_E1_lo=g1[1], gain_E1_hi=g1[2], gain_E1_fold=nfold(d1, m, fo),
                      gain_E3=g3[0], gain_E3_lo=g3[1], gain_E3_hi=g3[2], gain_E3_fold=nfold(d3, m, fo),
                      testo=gt[0], testo_lo=gt[1], testo_hi=gt[2], testo_fold=nfold(dt, m, fo),
                      bootstrap="sequenziale" if g in GRUPPI_SEQ else "per-chiamata"))


# --- primo passaggio: i sei gruppi storici, nell'ordine e con il generatore condiviso ---
for lam in LAMS:
    print("\n" + "#" * 134)
    print(f"lambda {lam} -- {'sola rete' if lam == 0 else 'rete + kNN'}")
    print("#" * 134)
    for g in GRUPPI_SEQ:
        print(f"\n--- {g} ---"); print(INTESTA)
        for k in KS:
            cella(lam, g, k, rng_seq)

# --- secondo passaggio: deg>10, generatore riseminato a ogni cella ---
for lam in LAMS:
    print("\n" + "#" * 134)
    print(f"lambda {lam} -- {'sola rete' if lam == 0 else 'rete + kNN'} -- DEFINIZIONE PRINCIPALE")
    print("#" * 134)
    for g in GRUPPI_CELLA:
        print(f"\n--- {g} ---"); print(INTESTA)
        for k in KS:
            cella(lam, g, k, None)

D = pd.DataFrame(RIGHE)
D.to_csv(f"{OUT}/fewshot_tutto.csv", index=False)

# ---------------------------------------------------------------------------------------------------------------
# VERIFICA: riproduzione ESATTA dei due file esistenti, su TUTTE le colonne numeriche, estremi degli IC compresi.
# La soglia e' 1e-6 perche' i CSV salvano i float in forma decimale troncata: il solo giro di scrittura-rilettura
# introduce scarti dell'ordine di 1e-8, che non sono differenze di calcolo.
# ---------------------------------------------------------------------------------------------------------------
COL = ["malattie", "righe", "E1_k0", "E1_k", "E3_k0", "E3_k",
       "gain_E1", "gain_E1_lo", "gain_E1_hi", "gain_E3", "gain_E3_lo", "gain_E3_hi",
       "testo", "testo_lo", "testo_hi"]
SOGLIA = 1e-6
print("\n" + "=" * 134)
print("VERIFICA DI RIPRODUZIONE (tutte le colonne numeriche, estremi degli intervalli compresi)")
print("=" * 134)
esiti = []
for nome, gruppi in ((f"{OUT}/fewshot_long.csv", GRUPPI_SEQ), (f"{OUT}/fewshot_high.csv", GRUPPI_CELLA)):
    if not os.path.exists(nome):
        print(f"  [ASSENTE] {nome}"); esiti.append(False); continue
    V = pd.read_csv(nome)
    V = V[V.definizione.isin(gruppi)]          # fewshot_high.csv contiene anche "Tutte", gia' verificato sull'altro file
    peggio, dove, n, mancanti = 0.0, "", 0, 0
    for _, r in D[D.definizione.isin(gruppi)].iterrows():
        w = V[(V.definizione == r.definizione) & (V.k == r.k) & (np.isclose(V.lam, r.lam))]
        if w.empty: mancanti += 1; continue
        w = w.iloc[0]
        for c in COL:
            if c not in V.columns: continue
            d = abs(float(r[c]) - float(w[c]))
            if d > peggio: peggio, dove = d, f"{r.definizione} lambda {r.lam} k={int(r.k)} colonna {c}"
        n += 1
    ok = (peggio < SOGLIA) and mancanti == 0 and n == len(V)
    esiti.append(ok)
    print(f"  {os.path.basename(nome):20s} | {n} celle confrontate su {len(V)} nel file | celle non trovate {mancanti}"
          f" | scarto massimo {peggio:.2e} ({dove}) | {'RIPRODOTTO' if ok else 'DISCORDANTE'}")
print(f"\nsoglia {SOGLIA:g} (la precisione di scrittura dei CSV e' ~1e-8)")
if all(esiti) and esiti:
    print("VERIFICA: SUPERATA -- lo script unificato riproduce entrambi i file esistenti")
else:
    raise SystemExit("VERIFICA: FALLITA -- non sostituire gli script di partenza")
print(f"\nScritto: {OUT}/fewshot_tutto.csv  ({len(D)} righe = {len(GRUPPI_SEQ) + len(GRUPPI_CELLA)} gruppi x {len(KS)} k x {len(LAMS)} lambda)")
