# Scelta di k per gli archi di testo (CPU). Uso: python ANALISI_ARCHI_TESTO_SWEEP.py
# Regola scritta prima: k scelto per la media di VALIDAZIONE (Low/High al gate scelto) su E3 seed 0-2; se nessun k supera E3 senza archi
# (stessi seed, ~/tesi/checkpoint_long) in validazione, ci si ferma. Il test e' stampato solo per informazione e NON decide.
import os, pickle, numpy as np
H = os.path.expanduser("~/tesi")
def load(d, s):
    p = f"{d}/gate_E3_seed{s}.pkl"
    return pickle.load(open(p, "rb")) if os.path.exists(p) else None
def val(r):
    vg = r["val_grid"][r["gate"]]; return vg["low"], vg["high"]
def tst(r, nome):
    return r["test"][nome]["low"], r["test"][nome]["high"]
seeds = [0, 1, 2]
cfg = {"senza archi": f"{H}/checkpoint_long"}
for tag in ("k5", "k10", "a5", "a10", "c5", "c10"): cfg[tag] = f"{H}/checkpoint_txt_{tag}"
print("                |  VALIDAZIONE (gate scelto)  |  TEST (solo informazione, non decide)")
print("config          | media Low/High   | Low     High    | GNN solo Low High | gate Low  High   | n. seed")
res = {}
for nome, d in cfg.items():
    R = [load(d, s) for s in seeds]; R = [r for r in R if r is not None]
    if not R: print(f"{nome:<15} | (nessun risultato)"); continue
    v = np.array([val(r) for r in R]); g = np.array([tst(r, "GNN solo") for r in R]); t = np.array([tst(r, "GATE") for r in R])
    res[nome] = v.mean(0)
    print(f"{nome:<15} | {v.mean():.4f}           | {v[:,0].mean():.4f} {v[:,1].mean():.4f} | {g[:,0].mean():.4f} {g[:,1].mean():.4f}   | {t[:,0].mean():.4f} {t[:,1].mean():.4f} | {len(R)}")
if "senza archi" in res:
    base = res["senza archi"].mean()
    cand = {k: v.mean() for k, v in res.items() if k != "senza archi"}
    if cand:
        best = max(cand, key=cand.get)
        print(f"\nMigliore in validazione: {best} ({cand[best]:.4f}) contro senza archi ({base:.4f}): differenza {cand[best]-base:+.4f}")
        print("REGOLA:", "si puo' procedere con 10 seed E1/E3 su " + best if cand[best] > base else "nessun k supera il baseline in validazione: STOP, risultato negativo")

# ---- Regola per la variante C (scritta prima): criterio = validazione Low al gate; vincolo: validazione High non scende di > 0.01 ----
print("\n=== Variante C: validazione per seed (differenza contro senza archi) ===")
b = [load(cfg["senza archi"], s) for s in seeds]
if all(r is not None for r in b):
    bl = np.array([val(r) for r in b])
    for tag in ("c5", "c10", "a5"):
        R = [load(cfg[tag], s) for s in seeds]
        if not all(r is not None for r in R): print(f"{tag}: risultati incompleti"); continue
        v = np.array([val(r) for r in R]); dl = v[:, 0] - bl[:, 0]; dh = v[:, 1] - bl[:, 1]
        print(f"{tag:>4}: val Low per seed {np.round(dl, 4)} (media {dl.mean():+.4f}, seed positivi {int((dl > 0).sum())}/3) | val High media {dh.mean():+.4f} ({'ok' if dh.mean() > -0.01 else 'DANNO'})")
