# Pilota iperbolico (a) contro euclideo, stessi seed. CPU, pochi secondi. Uso: python ANALISI_IPERBOLICO_PILOTA.py
# Il test e' mostrato per descrivere, nessuna scelta si fa su di esso. Euclideo: ~/tesi/checkpoint_long (seed 0-4).
import os, pickle, numpy as np
H = os.path.expanduser("~/tesi")
DIR = {"E1": f"{H}/checkpoint_long", "E3": f"{H}/checkpoint_long", "H1": f"{H}/checkpoint_hyp", "H3": f"{H}/checkpoint_hyp", "B1": f"{H}/checkpoint_hyp", "B3": f"{H}/checkpoint_hyp", "K1": f"{H}/checkpoint_hyp", "K3": f"{H}/checkpoint_hyp", "R1": f"{H}/checkpoint_hyp", "R3": f"{H}/checkpoint_hyp", "S1": f"{H}/checkpoint_hyp", "S3": f"{H}/checkpoint_hyp", "T1": f"{H}/checkpoint_hyp", "T3": f"{H}/checkpoint_hyp"}
def load(kind, s):
    p = f"{DIR[kind]}/gate_{kind}_seed{s}.pkl"
    return pickle.load(open(p, "rb")) if os.path.exists(p) else None
seeds = [0, 1]
def riga(kind, s):
    r = load(kind, s)
    if r is None: return None
    t = r["test"]; vg = r["val_grid"]
    return dict(valg=vg[r["gate"]], gnn=t["GNN solo"], lam=t["lambda per gruppo"], gate=t["GATE"], knn=t["solo kNN"])
print("TEST MRR (Low / High). 'GNN solo' = solo la rete; 'lambda' = rete + kNN con lambda scelto su validazione per gruppo")
print("modello seed | GNN solo Low  High | rete+kNN (lambda) Low  High | VAL gate Low  High")
for kind in ("E1", "E3", "H1", "H3", "B1", "B3", "K1", "K3", "R1", "R3", "S1", "S3", "T1", "T3"):
    for s in seeds:
        x = riga(kind, s)
        if x is None: print(f"{kind}   s{s}   | (non disponibile)"); continue
        print(f"{kind}   s{s}   | {x['gnn']['low']:.4f} {x['gnn']['high']:.4f}      | {x['lam']['low']:.4f} {x['lam']['high']:.4f}              | {x['valg']['low']:.4f} {x['valg']['high']:.4f}")
print("\nDifferenza iperbolico - euclideo (stesso seed), GNN solo, TEST:")
for a, b in (("H1", "E1"), ("H3", "E3"), ("B1", "E1"), ("B3", "E3"), ("K1", "E1"), ("K3", "E3"), ("R1", "E1"), ("R3", "E3"), ("S1", "E1"), ("S3", "E3"), ("T1", "E1"), ("T3", "E3")):
    for s in seeds:
        xa, xb = riga(a, s), riga(b, s)
        if xa and xb:
            print(f"  {a}-{b} s{s}: Low {xa['gnn']['low']-xb['gnn']['low']:+.4f}  High {xa['gnn']['high']-xb['gnn']['high']:+.4f}")
print("\nEffetto del testo (3 - 1), GNN solo, TEST:")
for a, b, nome in (("E3", "E1", "euclideo"), ("H3", "H1", "iperbolico (a)"), ("B3", "B1", "iperbolico (b)"), ("K3", "K1", "iperbolico (clip r=1)"), ("R3", "R1", "iperbolico (clip r=1/sqrt(c))"), ("S3", "S1", "iperbolico (a) + decoder euclideo"), ("T3", "T1", "iperbolico S + LayerNorm tangente")):
    for s in seeds:
        xa, xb = riga(a, s), riga(b, s)
        if xa and xb:
            print(f"  {nome:<10} s{s}: Low {xa['gnn']['low']-xb['gnn']['low']:+.4f}  High {xa['gnn']['high']-xb['gnn']['high']:+.4f}")
