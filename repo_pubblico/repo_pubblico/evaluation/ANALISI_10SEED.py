# =====================================================================
# ANALISI A 10 SEED (grafo ristretto, protocollo del pilota): E3 - E1, seed 0-4 (pilota) + seed 5-9 (nuovi)
# REGOLA DECISA PRIMA DEI RISULTATI: conta l'analisi su tutti i 10 seed; i seed 0-4 e 5-9 sono mostrati anche
# separatamente solo come controllo di replicazione (5-9 = replicazione indipendente), non per scegliere.
# Solo CPU. Da terminale SSH:
#   export TMPDIR=~/tesi/tmp ; conda activate tesi
#   python ~/tesi/ANALISI_10SEED.py 2>&1 | tee ~/tesi/analisi_10seed.txt
# =====================================================================
import os, re, pickle
import numpy as np
from scipy import stats

DA = os.path.expanduser("~/tesi/checkpoint_long")        # seed 0-4 (pilota)
DB = os.path.expanduser("~/tesi/checkpoint_long_s5_9")   # seed 5-9 (nuovi)
SEEDS = list(range(10))
METODI = ["GNN solo", "lambda=1", "lambda per gruppo", "GATE"]
CAP = 4000


def load(k, s):
    D = DA if s < 5 else DB
    p = f"{D}/gate_{k}_seed{s}.pkl"
    return pickle.load(open(p, "rb")) if os.path.exists(p) else None


R = {k: {s: load(k, s) for s in SEEDS} for k in ("E1", "E3")}
mancanti = [(k, s) for k in R for s in SEEDS if R[k][s] is None]
print("Run completati:", 20 - len(mancanti), "/20 | mancanti:", mancanti, "\n")
SEEDS = [s for s in SEEDS if R["E1"][s] is not None and R["E3"][s] is not None]
print("Coppie E1/E3 complete (seed):", SEEDS, "\n")


def v(k, s, m, g):
    return R[k][s]["test"][m][g]


def riassunto(d):
    d = np.asarray(d, float)
    n = len(d)
    t, p = stats.ttest_1samp(d, 0.0)
    se = d.std(ddof=1) / np.sqrt(n)
    ci = stats.t.interval(0.95, n - 1, loc=d.mean(), scale=se) if n > 1 else (float("nan"),) * 2
    try:
        pw = stats.wilcoxon(d).pvalue
    except Exception:
        pw = float("nan")
    return d.mean(), d.std(ddof=1), p, pw, ci, int((d > 0).sum()), n


# ---------- 1. EPOCHE ----------
print("=== 1. EPOCA DEL MIGLIORE E STOP (dal log) ===")
for etichetta, D, rng in (("seed 0-4", DA, range(0, 5)), ("seed 5-9", DB, range(5, 10))):
    p = f"{D}/stdout_log.txt"
    if not os.path.exists(p):
        print(f"  {etichetta}: {p} non esiste"); continue
    txt = open(p).read()
    best = {(m[0], int(m[1])): (float(m[2]), int(m[3])) for m in re.findall(r"\[GATE-(E\d) s(\d)\] best VAL MRR ([\d.]+) @ep (\d+)", txt)}
    stop = {(m[0], int(m[1])): int(m[2]) for m in re.findall(r"\[GATE-(E\d) s(\d)\] early stop ep (\d+)", txt)}
    ks = [k for k in best if k[1] in rng]
    eps = [best[k][1] for k in ks]
    cap = [k for k in ks if k not in stop]
    print(f"  {etichetta}: {len(ks)} run nel log | epoca del migliore min {min(eps) if eps else '-'} mediana {int(np.median(eps)) if eps else '-'} max {max(eps) if eps else '-'} | al tetto di {CAP}: {len(cap)} {cap}")

# ---------- 2. MEDIE ----------
print("\n=== 2. MEDIE +- SD (test), tutti i seed ===")
for g in ("low", "high"):
    print(f"-- {g.upper()}")
    for k in ("E1", "E3"):
        for m in METODI:
            a = np.array([v(k, s, m, g) for s in SEEDS])
            print(f"  {k} {m:18s} {a.mean():.4f} +- {a.std(ddof=1):.4f}   (n={len(a)})")

# ---------- 3. DIFFERENZE E3 - E1 ----------
print("\n=== 3. DIFFERENZE APPAIATE E3 - E1 (t-test appaiato, Wilcoxon, intervallo di confidenza 95%) ===")
for g in ("low", "high"):
    print(f"-- {g.upper()}")
    for m in METODI:
        d = np.array([v("E3", s, m, g) - v("E1", s, m, g) for s in SEEDS])
        mu, sd, p, pw, ci, npos, n = riassunto(d)
        print(f"  {m:18s} TUTTI i seed: media {mu:+.4f} SD {sd:.4f} p(t)={p:.3f} p(Wilcoxon)={pw:.3f} IC95% [{ci[0]:+.4f}, {ci[1]:+.4f}] seed>0 {npos}/{n}")
        print("     per seed:", " ".join(f"{a:+.4f}" for a in d))

# ---------- 4. REPLICAZIONE ----------
print("\n=== 4. REPLICAZIONE: seed 0-4 contro seed 5-9 (solo controllo, non per scegliere) ===")
for g in ("low", "high"):
    for m in METODI:
        for etichetta, rng in (("seed 0-4", range(0, 5)), ("seed 5-9", range(5, 10))):
            ss = [s for s in SEEDS if s in rng]
            if len(ss) < 2:
                continue
            d = np.array([v("E3", s, m, g) - v("E1", s, m, g) for s in ss])
            mu, sd, p, pw, ci, npos, n = riassunto(d)
            print(f"  {g:4s} {m:18s} {etichetta}: media {mu:+.4f} p(t)={p:.3f} seed>0 {npos}/{n}")

# ---------- 5. GATE ----------
print("\n=== 5. GATE scelto su validazione (beta, l0) ===")
bs = [R[k][s]["gate"][1] for k in R for s in SEEDS]
l0 = [R[k][s]["gate"][0] for k in R for s in SEEDS]
print("  beta = 0 in", sum(1 for b in bs if b == 0.0), "/", len(bs), "run | l0:", {x: l0.count(x) for x in sorted(set(l0))})
print("\nLETTURA: guarda l'intervallo di confidenza: se non contiene 0 e la replicazione (seed 5-9) ha lo stesso segno, l'effetto e' solido; "
      "se l'intervallo contiene 0, l'effetto non e' dimostrato. Niente seed aggiuntivi dopo questi.")
