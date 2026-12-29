# CPU, nessun training, pochi minuti. Misura il delta di Gromov relativo (0 = albero, 1 = non gerarchico) su 4 versioni del grafo,
# RIPETUTO con 5 campioni diversi (il delta su 400 nodi campionati e' rumoroso), e stampa media e deviazione standard.
# Uso: python ANALISI_IPERBOLICITA_SENZA_DD.py
import os, json, time
import numpy as np, torch
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, shortest_path
H = os.path.expanduser("~/tesi")
S, NBASE, REPS = 400, 5, 5
GRAPHS = [("ristretto", f"{H}/checkpoint_v4/graph_data.pt"),
          ("esteso (senza anatomia)", f"{H}/checkpoint_fullgraph/graph_data_senza_anatomia.pt")]
rel_base = json.load(open(f"{H}/checkpoint_v4/relation_id_map.json"))

def delta_rel(ei, n, rng):
    A = sp.coo_matrix((np.ones(ei.shape[1], dtype=np.int8), (ei[0], ei[1])), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(np.int8)
    ncomp, lab = connected_components(A, directed=False)
    big = np.bincount(lab).argmax(); nodes = np.where(lab == big)[0]
    idx = rng.choice(nodes, size=min(S, len(nodes)), replace=False)
    D = shortest_path(A, method="D", directed=False, unweighted=True, indices=idx)[:, idx]
    diam = D.max(); out = []
    for b in rng.choice(len(idx), size=NBASE, replace=False):
        P = 0.5 * (D[b][:, None] + D[b][None, :] - D)
        M = np.zeros_like(P)
        for k in range(P.shape[0]):
            M = np.maximum(M, np.minimum(P[:, k][:, None], P[k, :][None, :]))
        out.append((M - P).max())
    return len(nodes), float(diam), 2 * float(np.mean(out)) / max(diam, 1)

for gname, path in GRAPHS:
    if not os.path.exists(path): print(f"[{gname}] file non trovato: {path}"); continue
    g = torch.load(path, map_location="cpu", weights_only=False)
    ei = g["edge_index_train"].numpy(); et = g["edge_type_train"].numpy(); n = int(g["num_nodes"])
    names = {v: k for k, v in rel_base.items()}
    for k, v in (g.get("added_relations") or {}).items(): names[int(v)] = k
    print(f"\n=== {gname}: nodi {n}, archi {ei.shape[1]} ===")
    print("relazioni:", sorted(set(names.get(int(r), str(r)) for r in set(et.tolist()))))
    dd_ids = [v for v, k in names.items() if "drug" in k.lower() and k.lower().replace("-", "_").replace(" ", "_") in ("drug_drug", "drug_drug_interaction", "drug_drug_interactions")]
    if not dd_ids:
        dd_ids = [v for v, k in names.items() if k.lower().count("drug") >= 2]
    print("id relazione drug_drug trovati:", [(i, names[i]) for i in dd_ids])
    assert dd_ids, "nessuna relazione drug_drug riconosciuta: guarda la lista sopra e correggi dd_ids"
    dis_ids = [v for v, k in names.items() if k in ("indication", "contraindication", "off-label use")]
    versions = {
        "tutto": np.ones(len(et), bool),
        "senza farmaco-malattia": ~np.isin(et, dis_ids),
        "senza drug_drug": ~np.isin(et, dd_ids),
        "senza drug_drug e senza farmaco-malattia": ~np.isin(et, dd_ids + dis_ids),
    }
    for lab, keep in versions.items():
        vals = []; t0 = time.time()
        for r in range(REPS):
            nc, diam, dr = delta_rel(ei[:, keep], n, np.random.default_rng(100 + r)); vals.append(dr)
        print(f"  {lab:<44} | archi {int(keep.sum()):>8} | componente {nc:>6} | diametro {diam:.0f} | delta_rel media {np.mean(vals):.3f} (std {np.std(vals, ddof=1):.3f}, {REPS} campioni) [{time.time()-t0:.0f} s]")
print("\nLettura (regola): la premessa dell'ipotesi A regge se 'senza drug_drug' ha delta_rel piu' basso di 'tutto' di almeno 2 deviazioni standard.")
