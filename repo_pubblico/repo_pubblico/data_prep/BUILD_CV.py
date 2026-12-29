# Il fold 0 e' lo split originale (checkpoint_v4). I 5 gruppi di malattie di test sono disgiunti e coprono tutte le malattie.
# Uso:  cd ~/tesi && python BUILD_CV.py 2>&1 | tee ~/tesi/build_cv.txt        (prova senza dati: python BUILD_CV.py --selftest)
import os, sys, json
import numpy as np

NF = 4                                   # fold nuovi (1..4); il fold 0 e' l'originale
SEED_SPLIT = 2026
DD_NAMES = ("indication", "off-label use", "contraindication")

def key(src, dst, et, n, R):
    return (src.astype(np.int64) * n + dst.astype(np.int64)) * R + et.astype(np.int64)

def make_fold(ei_full, et_full, pos_all, test_loc, drug_rel):
    """Dal grafo COMPLETO (con tutti gli archi farmaco-malattia) toglie quelli delle malattie di test; divide i positivi."""
    is_dd = np.isin(et_full, drug_rel)
    touch = np.isin(ei_full[0], test_loc) | np.isin(ei_full[1], test_loc)
    keep = ~(is_dd & touch)
    in_test = np.isin(pos_all[1], test_loc)
    return ei_full[:, keep], et_full[keep], pos_all[:, ~in_test], pos_all[:, in_test]

def selftest():
    rng = np.random.default_rng(0)
    n, R = 50, 5; drug_rel = [3, 4]
    ei = rng.integers(0, n, (2, 400)); et = rng.integers(0, R, 400)
    pos = np.stack([rng.integers(0, 10, 60), rng.integers(10, 50, 60)])
    test = np.arange(10, 20)
    g, t, ptr, pte = make_fold(ei, et, pos, test, drug_rel)
    dd = np.isin(t, drug_rel)
    assert not (dd & (np.isin(g[0], test) | np.isin(g[1], test))).any()
    assert (~np.isin(et, drug_rel)).sum() == (~dd).sum()                      # gli archi non farmaco-malattia restano tutti
    assert ptr.shape[1] + pte.shape[1] == pos.shape[1] and np.isin(pte[1], test).all() and not np.isin(ptr[1], test).any()
    print("selftest OK")

def main():
    import torch, pandas as pd
    from sklearn.model_selection import StratifiedKFold
    H = os.path.expanduser("~/tesi"); D = f"{H}/checkpoint_v4"; OUT = f"{H}/cv"
    gd = torch.load(f"{D}/graph_data.pt", map_location="cpu", weights_only=False)
    print("chiavi di graph_data:", list(gd.keys()))
    ei0 = gd["edge_index_train"].numpy(); et0 = gd["edge_type_train"].numpy()
    n = int(gd["num_nodes"]); R = int(gd["num_relations"])
    ptr = np.asarray(gd["pos_train_local"]); pte = np.asarray(gd["pos_test_local"])
    nid = {int(k): int(v) for k, v in json.load(open(f"{D}/node_id_map.json")).items()}
    rel = json.load(open(f"{D}/relation_id_map.json"))
    ds = pd.read_csv(f"{D}/primekg_mondo_disease_dataset.csv")
    sets = json.load(open(f"{D}/train_test_sets.json")); ORIG_TEST = set(int(x) for x in sets["test_set"])
    drug_rel = [rel[k] for k in DD_NAMES]
    ids = ds["node_index"].astype("int64").values; low = ds["low_degree"].astype(bool).values
    print(f"nodi {n} | relazioni {R} | archi {ei0.shape[1]} | malattie {len(ids)} | malattie di test originali {len(ORIG_TEST)}")
    # 1. archi farmaco-malattia dal file grezzo
    kg = pd.read_csv(f"{H}/data/kg.csv", usecols=["relation", "x_index", "y_index"], low_memory=False).astype({"x_index": "int64", "y_index": "int64"})
    kg = kg[kg.relation.isin(DD_NAMES)]
    allk = np.fromiter(nid.keys(), dtype=np.int64)
    kg = kg[kg.x_index.isin(allk) & kg.y_index.isin(allk)]
    s = kg.x_index.map(nid).to_numpy(); d = kg.y_index.map(nid).to_numpy(); e = kg.relation.map(rel).to_numpy()
    test_loc0 = np.array(sorted(nid[i] for i in ORIG_TEST if i in nid))
    touch = np.isin(s, test_loc0) | np.isin(d, test_loc0)
    # 2. CONTROLLO: gli archi farmaco-malattia delle malattie di TRAINING nel grafo attuale = quelli del file grezzo
    cur_dd = np.isin(et0, drug_rel)
    print(f"archi farmaco-malattia nel grafo attuale: {int(cur_dd.sum())} | dal file grezzo per le malattie di training: {int((~touch).sum())} | per le malattie di test originali: {int(touch.sum())}")
    assert not (cur_dd & (np.isin(ei0[0], test_loc0) | np.isin(ei0[1], test_loc0))).any(), "il grafo attuale contiene archi farmaco-malattia di malattie di test"
    a = np.sort(key(ei0[0][cur_dd], ei0[1][cur_dd], et0[cur_dd], n, R)); b = np.sort(key(s[~touch], d[~touch], e[~touch], n, R))
    if a.shape != b.shape or not np.array_equal(a, b):
        print("ERRORE: gli archi farmaco-malattia del file grezzo NON coincidono con quelli del grafo attuale."); sys.exit(1)
    print("CONTROLLO SUPERATO: il file grezzo riproduce esattamente gli archi farmaco-malattia del grafo attuale")
    ei_full = np.concatenate([ei0, np.stack([s[touch], d[touch]])], axis=1); et_full = np.concatenate([et0, e[touch]])
    pos_all = np.concatenate([ptr, pte], axis=1)
    # 3. fold
    rest = np.array([i for i in ids if int(i) not in ORIG_TEST]); low_rest = np.array([l for i, l in zip(ids, low) if int(i) not in ORIG_TEST])
    skf = StratifiedKFold(n_splits=NF, shuffle=True, random_state=SEED_SPLIT)
    all_loc = np.asarray(gd["all_disease_local_arr"])
    folds = {0: sorted(ORIG_TEST)}
    for k, (_, te) in enumerate(skf.split(rest, low_rest), start=1):
        folds[k] = sorted(int(x) for x in rest[te])
    union = set(); tot_pos_test = 0
    for k, test_ids in folds.items():
        assert not (union & set(test_ids)); union |= set(test_ids)
        te_loc = np.array(sorted(nid[i] for i in test_ids if i in nid))
        tr_ids = [int(i) for i in ids if int(i) not in set(test_ids)]
        tr_loc = np.array(sorted(nid[i] for i in tr_ids if i in nid))
        if k == 0:
            ei_k, et_k, ptr_k, pte_k = ei0, et0, ptr, pte
        else:
            ei_k, et_k, ptr_k, pte_k = make_fold(ei_full, et_full, pos_all, te_loc, drug_rel)
        low_loc = {nid[int(i)] for i, l in zip(ids, low) if l and int(i) in nid}
        pd_low = np.array([int(x) in low_loc for x in pte_k[1]])
        dis_with_pos = len(set(pte_k[1].tolist()))
        print(f"fold {k}: malattie di test {len(test_ids)} (con positivi {dis_with_pos}) | righe di test {pte_k.shape[1]} (Low56 {int(pd_low.sum())}, High56 {int((~pd_low).sum())}) | righe di training {ptr_k.shape[1]} | archi {ei_k.shape[1]}")
        if k > 0: tot_pos_test += pte_k.shape[1]
        od = f"{OUT}/fold{k}"; os.makedirs(f"{od}/out", exist_ok=True)
        torch.save({"edge_index_train": torch.tensor(ei_k, dtype=torch.long), "edge_type_train": torch.tensor(et_k, dtype=torch.long),
                    "pos_train_local": ptr_k, "pos_test_local": pte_k, "all_disease_local_arr": all_loc,
                    "train_disease_local_arr": tr_loc, "test_disease_local_arr": te_loc, "num_nodes": n, "num_relations": R}, f"{od}/graph_data.pt")
        json.dump({"train_set": tr_ids, "test_set": [int(i) for i in test_ids]}, open(f"{od}/train_test_sets.json", "w"))
        for fn in ("primekg_mondo_disease_dataset.csv", "drugs.csv", "nodes_minimal.csv", "node_id_map.json", "relation_id_map.json", "sapbert_embeddings.pt"):
            dst = f"{od}/{fn}"
            if not os.path.exists(dst): os.symlink(f"{D}/{fn}", dst)
    assert len(union) == len(ids), "i fold non coprono tutte le malattie"
    assert tot_pos_test == ptr.shape[1], "i positivi dei fold 1-4 non sommano ai positivi di training originali"
    json.dump({str(k): v for k, v in folds.items()}, open(f"{OUT}/folds.json", "w"))
    print(f"\nOK: 5 fold disgiunti che coprono {len(union)} malattie; positivi di test dei fold 1-4 = {tot_pos_test} = positivi di training originali. Cartelle in {OUT}")

if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
