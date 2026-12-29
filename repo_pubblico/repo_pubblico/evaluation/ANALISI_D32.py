# Test = descrizione; nessuna scelta si fa su di esso. d=32: ~/tesi/checkpoint_d32. Riferimenti d=128: E3 in checkpoint_long, H3 in checkpoint_hyp.
import os, pickle, glob
H = os.path.expanduser("~/tesi")
D32 = f"{H}/checkpoint_d32"
def load(path):
    return pickle.load(open(path, "rb")) if os.path.exists(path) else None
def riga(r):
    if r is None: return None
    t = r["test"]; vg = r["val_grid"]
    return dict(valg=vg[r["gate"]], gnn=t["GNN solo"], lam=t["lambda per gruppo"])
def get32(kind, s): return riga(load(f"{D32}/gate_{kind}_seed{s}.pkl"))
REF128 = {"E3": f"{H}/checkpoint_long", "E1": f"{H}/checkpoint_long", "H3": f"{H}/checkpoint_hyp", "H1": f"{H}/checkpoint_hyp"}
def get128(kind, s): return riga(load(f"{REF128[kind]}/gate_{kind}_seed{s}.pkl"))
# run troncati dal tetto di tempo
trunc = set()
for p in glob.glob(f"{D32}/stdout_log_D32_gpu*.txt"):
    cur = None
    for line in open(p, errors="ignore"):
        if "[GATE-" in line:
            cur = line.split("[GATE-")[1].split("]")[0]
        if "TRONCATO" in line and cur: trunc.add(cur)
print("Run TRONCATI dal tetto di 90 min (esclusi dalla regola):", sorted(trunc) or "nessuno")
print("\nTEST MRR (Low / High), d=32. GNN solo | rete+kNN (lambda su validazione per gruppo)")
for kind in ("E1", "E3", "H1", "H3", "C1", "C3"):
    for s in (0, 1):
        x = get32(kind, s)
        if x is None: continue
        tag = " [TRONCATO]" if f"{kind} s{s}" in trunc else ""
        print(f"{kind} s{s}: {x['gnn']['low']:.4f} {x['gnn']['high']:.4f} | {x['lam']['low']:.4f} {x['lam']['high']:.4f}{tag}")
print("\nRiferimento d=128 (stessi seed), GNN solo:")
for kind in ("E1", "E3", "H1", "H3"):
    for s in (0, 1):
        x = get128(kind, s)
        if x: print(f"{kind} s{s} (d=128): {x['gnn']['low']:.4f} {x['gnn']['high']:.4f} | {x['lam']['low']:.4f} {x['lam']['high']:.4f}")
print("\nDifferenze a d=32, stesso seed, GNN solo (Low / High):")
for a, b in (("H3", "E3"), ("C3", "E3"), ("C3", "H3"), ("H1", "E1"), ("C1", "E1")):
    for s in (0, 1):
        xa, xb = get32(a, s), get32(b, s)
        if xa and xb:
            print(f"  {a}-{b} s{s}: Low {xa['gnn']['low']-xb['gnn']['low']:+.4f}  High {xa['gnn']['high']-xb['gnn']['high']:+.4f}")
print("\nEffetto del testo (3-1) a d=32, GNN solo:")
for a, b in (("E3", "E1"), ("H3", "H1"), ("C3", "C1")):
    for s in (0, 1):
        xa, xb = get32(a, s), get32(b, s)
        if xa and xb:
            print(f"  {a}-{b} s{s}: Low {xa['gnn']['low']-xb['gnn']['low']:+.4f}  High {xa['gnn']['high']-xb['gnn']['high']:+.4f}")
print("\nE3 d=32 contro d=128 (la dimensione bassa costa all'euclideo?), GNN solo:")
for s in (0, 1):
    a, b = get32("E3", s), get128("E3", s)
    if a and b: print(f"  s{s}: Low {a['gnn']['low']-b['gnn']['low']:+.4f}  High {a['gnn']['high']-b['gnn']['high']:+.4f}")
print("\nREGOLA, per X in {H3, C3} contro E3, run non troncati:")
for X in ("H3", "C3"):
    dl, dh = [], []
    for s in (0, 1):
        if f"{X} s{s}" in trunc or f"E3 s{s}" in trunc: continue
        xa, xb = get32(X, s), get32("E3", s)
        if xa and xb:
            dl.append(xa["gnn"]["low"] - xb["gnn"]["low"]); dh.append(xa["gnn"]["high"] - xb["gnn"]["high"])
    if not dl: print(f"  {X}: nessun seed utilizzabile"); continue
    esito = "SEGNALE POSITIVO" if (all(d > 0 for d in dl) and all(d >= -0.02 for d in dh)) else ("NEGATIVO" if all(d < 0 for d in dl) else "INCONCLUSIVO")
    print(f"  {X}: seed {len(dl)} | Low {[round(d,4) for d in dl]} High {[round(d,4) for d in dh]} -> {esito}")
