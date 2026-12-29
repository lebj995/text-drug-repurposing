# Quanto e' "ad albero" (adatto all'iperbolico) il nostro grafo e le sue relazioni? CPU, nessun training, pochi minuti.
# Misura: iperbolicita' di Gromov delta (come in Chami et al., HGCN 2019): delta_rel = 2*delta/diametro.
#   ~0 = molto simile a un albero (gerarchico, adatto all'iperbolico); ~1 = niente affatto (come una griglia o un grafo casuale).
# Uso: python ANALISI_IPERBOLICITA.py            (grafo ristretto + grafo esteso, e ogni relazione presa da sola)
# Regola scritta prima: serve solo a CAPIRE se esiste un sottografo piu' gerarchico del nostro; nessun training viene
import os, json, sys, time
import numpy as np, torch
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, shortest_path
H = os.path.expanduser("~/tesi")
rng = np.random.default_rng(0)
S = 400            # nodi campionati per misura
NBASE = 5          # punti base
GRAPHS = [("ristretto", f"{H}/checkpoint_v4/graph_data.pt"),
          ("esteso (senza anatomia)", f"{H}/checkpoint_fullgraph/graph_data_senza_anatomia.pt")]
rel_base = json.load(open(f"{H}/checkpoint_v4/relation_id_map.json"))

def delta_rel(ei, n, label):
    A = sp.coo_matrix((np.ones(ei.shape[1], dtype=np.int8), (ei[0], ei[1])), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(np.int8)
    ncomp, lab = connected_components(A, directed=False)
    if ncomp == 0: return None
    big = np.bincount(lab).argmax()
    nodes = np.where(lab == big)[0]
    if len(nodes) < 60:
        return None
    idx = rng.choice(nodes, size=min(S, len(nodes)), replace=False)
    D = shortest_path(A, method="D", directed=False, unweighted=True, indices=idx)[:, idx]
    diam = D.max()
    out = []
    for b in rng.choice(len(idx), size=NBASE, replace=False):
        P = 0.5 * (D[b][:, None] + D[b][None, :] - D)            # prodotto di Gromov (x|y)_w
        M = np.zeros_like(P)
        for k in range(P.shape[0]):
            M = np.maximum(M, np.minimum(P[:, k][:, None], P[k, :][None, :]))
        out.append((M - P).max())
    d = float(np.mean(out))
    return {"n_comp": len(nodes), "n_samp": len(idx), "delta": d, "diam": float(diam), "delta_rel": 2 * d / max(diam, 1)}

for gname, path in GRAPHS:
    if not os.path.exists(path):
        print(f"[{gname}] file non trovato: {path}"); continue
    g = torch.load(path, map_location="cpu", weights_only=False)
    ei = g["edge_index_train"].numpy(); et = g["edge_type_train"].numpy(); n = int(g["num_nodes"])
    names = {v: k for k, v in rel_base.items()}
    for k, v in (g.get("added_relations") or {}).items(): names[int(v)] = k
    print(f"\n=== {gname}: nodi {n}, archi {ei.shape[1]}, relazioni {len(set(et.tolist()))} ===")
    t0 = time.time()
    r = delta_rel(ei, n, "tutto")
    dd = {v for v, k in names.items() if k in ("indication", "contraindication", "off-label use")}
    keep = ~np.isin(et, list(dd))
    r2 = delta_rel(ei[:, keep], n, "senza farmaco-malattia")
    for lab, rr in (("tutto", r), ("senza archi farmaco-malattia", r2)):
        if rr: print(f"  {lab:<32} | componente {rr['n_comp']:>6} nodi | campione {rr['n_samp']} | delta {rr['delta']:.2f} | diametro {rr['diam']:.0f} | delta_rel {rr['delta_rel']:.2f}")
    print(f"  --- ogni relazione da sola (componente piu' grande, >= 60 nodi) ---   [{time.time()-t0:.0f} s]")
    rows = []
    for rid in sorted(set(et.tolist())):
        m = et == rid
        rr = delta_rel(ei[:, m], n, names.get(rid, str(rid)))
        rows.append((names.get(rid, str(rid)), int(m.sum()), rr))
    for nm, cnt, rr in sorted(rows, key=lambda x: (x[2] is None, x[2]["delta_rel"] if x[2] else 9)):
        if rr is None: print(f"  {nm:<34} | archi {cnt:>8} | componente troppo piccola"); continue
        print(f"  {nm:<34} | archi {cnt:>8} | componente {rr['n_comp']:>6} | delta {rr['delta']:.2f} | diametro {rr['diam']:.0f} | delta_rel {rr['delta_rel']:.2f}")
print("\nLettura: delta_rel vicino a 0 = struttura ad albero; vicino a 1 = non gerarchica. Gli alberi veri hanno delta 0.")
