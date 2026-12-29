# =====================================================================
# ANALISI DEL GRAFO ESTESO (stesso protocollo del pilota: cap 4000, pazienza 50 valutazioni = 500 epoche)
# confrontato con il PILOTA sul grafo ristretto (~/tesi/checkpoint_long), stessi seed.
# Solo CPU. Da terminale SSH:
#   export TMPDIR=~/tesi/tmp ; conda activate tesi
#   python ~/tesi/ANALISI_GRAFO_ESTESO.py 2>&1 | tee ~/tesi/analisi_grafo_esteso.txt
# =====================================================================
import os, re, pickle
import numpy as np
from scipy import stats

DL = os.path.expanduser("~/tesi/checkpoint_fg1")      # grafo ESTESO (passo 1)
D15 = os.path.expanduser("~/tesi/checkpoint_long")     # riferimento: grafo ristretto, stesso protocollo
SEEDS = [0, 1, 2, 3, 4]
METODI = ["GNN solo", "lambda=1", "lambda per gruppo", "GATE", "solo kNN"]
CAP = 4000


def load(D, kind, s):
    p = f"{D}/gate_{kind}_seed{s}.pkl"
    return pickle.load(open(p, "rb")) if os.path.exists(p) else None


L = {k: {s: load(DL, k, s) for s in SEEDS} for k in ("E1", "E3")}
S = {k: {s: load(D15, k, s) for s in SEEDS} for k in ("E1", "E3")}
print("Run grafo esteso completati:", sum(L[k][s] is not None for k in L for s in SEEDS), "/10")
print("Run di riferimento (grafo ristretto) completati:", sum(S[k][s] is not None for k in S for s in SEEDS), "/10\n")


def v(R, k, s, m, g):
    return R[k][s]["test"][m][g]


def ttest(d):
    d = np.asarray(d, float)
    if len(d) < 2:
        return float("nan"), float("nan")
    t, p = stats.ttest_1samp(d, 0.0)
    return t, p


# ---------- 1. EPOCHE DI STOP DEL PILOTA ----------
print("=== EPOCA DEL MIGLIORE E STOP SUL GRAFO ESTESO (dal log) ===")
logp = f"{DL}/stdout_log.txt"
if os.path.exists(logp):
    txt = open(logp).read()
    best = {(m[0], int(m[1])): (float(m[2]), int(m[3]))
            for m in re.findall(r"\[GATE-(E\d) s(\d)\] best VAL MRR ([\d.]+) @ep (\d+)", txt)}
    stop = {(m[0], int(m[1])): int(m[2]) for m in re.findall(r"\[GATE-(E\d) s(\d)\] early stop ep (\d+)", txt)}
    for k in ("E1", "E3"):
        for s in SEEDS:
            if (k, s) in best:
                val, e = best[(k, s)]
                note = f"early stop a {stop[(k, s)]}" if (k, s) in stop else f"NESSUN early stop: ha toccato il tetto di {CAP}"
                print(f"  {k} s{s}: best VAL {val:.4f} @ep {e:5d} | {note}")
            else:
                print(f"  {k} s{s}: (non trovato nel log)")
    print(f"  -> toccato il tetto: {sum(1 for k in best if k not in stop)}/{len(best)}")
    eps = [e for (_, e) in best.values()]
    if eps:
        print(f"  epoca del migliore: min {min(eps)}, mediana {int(np.median(eps))}, max {max(eps)}")
else:
    print(f"  {logp} non esiste: le epoche di stop non si leggono dal log (guarda coda_log.txt per i tempi).")

# ---------- 2. MEDIE: PILOTA vs 1500 ----------
print("\n=== MEDIA +- SD (test): GRAFO ESTESO a destra, grafo ristretto a sinistra ===")
for g in ("low", "high"):
    print(f"-- {g.upper()}")
    for k in ("E1", "E3"):
        for m in METODI:
            a = np.array([v(S, k, s, m, g) for s in SEEDS if S[k][s] is not None])
            b = np.array([v(L, k, s, m, g) for s in SEEDS if L[k][s] is not None])
            fa = f"{a.mean():.4f} +- {a.std(ddof=1):.4f}" if len(a) > 1 else "n/d"
            fb = f"{b.mean():.4f} +- {b.std(ddof=1):.4f}" if len(b) > 1 else "n/d"
            print(f"  {k} {m:18s} ristretto: {fa}   |   esteso: {fb}")

# ---------- 3. DIFFERENZE APPAIATE E3 - E1 NEL PILOTA ----------
print("\n=== DIFFERENZE APPAIATE E3 - E1 (GRAFO ESTESO, df=4) | tra parentesi: gli stessi numeri sul grafo ristretto ===")
pair = [s for s in SEEDS if L["E1"][s] is not None and L["E3"][s] is not None]
pair15 = [s for s in SEEDS if S["E1"][s] is not None and S["E3"][s] is not None]
for g in ("low", "high"):
    print(f"-- {g.upper()}")
    for m in METODI[:4]:
        d = np.array([v(L, "E3", s, m, g) - v(L, "E1", s, m, g) for s in pair])
        d15 = np.array([v(S, "E3", s, m, g) - v(S, "E1", s, m, g) for s in pair15])
        t, p = ttest(d)
        t15, p15 = ttest(d15)
        print(f"  {m:18s} media {d.mean():+.4f} t={t:+.2f} p={p:.3f} seed>0: {(d > 0).sum()}/{len(d)}   (ristretto: media {d15.mean():+.4f} p={p15:.3f})")
        print("     per seed:", " ".join(f"{a:+.4f}" for a in d))

# ---------- 4. EFFETTO DELLE EPOCHE: PILOTA - 1500, STESSO SEED ----------
print("\n=== EFFETTO DEL GRAFO ESTESO (esteso - ristretto, stesso seed e stesso modello) ===")
for k in ("E1", "E3"):
    for g in ("low", "high"):
        for m in ("GNN solo", "GATE"):
            ss = [s for s in SEEDS if L[k][s] is not None and S[k][s] is not None]
            d = np.array([v(L, k, s, m, g) - v(S, k, s, m, g) for s in ss])
            t, p = ttest(d)
            print(f"  {k} {g:4s} {m:9s} media {d.mean():+.4f} t={t:+.2f} p={p:.3f} seed>0: {(d > 0).sum()}/{len(d)}  " + " ".join(f"{a:+.4f}" for a in d))

# ---------- 5. GATE ----------
print("\n=== GATE scelto su validazione (grafo esteso) ===")
for k in ("E1", "E3"):
    for s in SEEDS:
        r = L[k][s]
        if r is not None:
            print(f"  {k} s{s}: (l0,beta)={r['gate']} lam_low={r['lam_low']} lam_high={r['lam_high']}")
print("\nLETTURA: se 'esteso - ristretto' e' vicino a zero, i nuovi tipi di nodo non aggiungono segnale; se e' positivo e coerente "
      "tra i seed, il grafo piu' ricco aiuta. Differenze piccole (<0,01-0,02) sono dentro il rumore.")
