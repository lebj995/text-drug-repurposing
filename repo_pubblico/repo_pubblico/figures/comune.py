# Funzioni di lettura usate da disease_degree.py (solo CPU, sola lettura).
import os, json
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np, pandas as pd, torch
H = os.path.expanduser("~/tesi")
CK = f"{H}/checkpoint_v4"
CV = f"{H}/cv"
DD = ("indication", "off-label use", "contraindication")


def dataset():
    return pd.read_csv(f"{CK}/primekg_mondo_disease_dataset.csv")


def node_map():
    return {int(k): int(v) for k, v in json.load(open(f"{CK}/node_id_map.json")).items()}


def rel_map():
    return json.load(open(f"{CK}/relation_id_map.json"))


def graph(fold=0):
    return torch.load(f"{CV}/fold{fold}/graph_data.pt", map_location="cpu", weights_only=False)


def righe_test():
    """Le 19.690 righe di test dei 5 fold (dai file per riga lam2score), con dis locale e deg salvato."""
    out = []
    for k in range(5):
        d = np.load(f"{CV}/fold{k}/out_lam2/lam2score_fold{k}.npz")
        out.append(pd.DataFrame(dict(fold=k, drug=d["drug"], dis=d["dis"], deg=d["deg"], grp=d["grp"])))
    return pd.concat(out, ignore_index=True)
