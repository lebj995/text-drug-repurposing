# Figura distribuzione dei gradi (cap. 3) + controllo Low/High + statistiche "What the group is". Solo CPU, sola lettura.
# Uso: ~/miniforge3/envs/tesi/bin/python ~/tesi/fig_degree/disease_degree.py | tee ~/tesi/fig_degree/disease_degree.txt
import os, sys, json
sys.path.insert(0, os.path.expanduser("~/tesi/ondata2"))
from comune import *
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

OUT = f"{H}/fig_degree"
ds = dataset(); nid = node_map(); rel = rel_map()
g = graph(0); n = int(g["num_nodes"])
ei = g["edge_index_train"].numpy(); et = g["edge_type_train"].numpy()
DDID = [rel[r] for r in DD]; keep = ~np.isin(et, DDID)
deg = np.bincount(ei[0][keep], minlength=n) + np.bincount(ei[1][keep], minlength=n)   # archi diretti (src+dst), = NODE_DEG

cand = np.array([nid[i] for i in ds.node_index])
r = righe_test(); ev = r.drop_duplicates("dis")
assert (deg[r.dis.values] == r.deg.values).all(), "deg ricalcolato != deg salvato"
evl = ev.dis.values
print(f"nodi {n} | candidati {len(cand)} | valutabili {len(evl)} | deg sempre pari: {bool((deg[cand] % 2 == 0).all())}")
conn_c = deg[cand] // 2; conn_e = deg[evl] // 2

# ---------- 2. controllo ----------
ok = True
print("\n=== Controllo Low (<= 5 connessioni = <= 10 archi diretti) ===")
for name, c, exp in (("candidati", conn_c, (8586, 7227)), ("valutabili", conn_e, (425, 886))):
    lo, hi = int((c <= 5).sum()), int((c > 5).sum())
    m = (lo, hi) == exp; ok &= m
    print(f"  {name:10s} Low {lo} ({100*lo/len(c):.1f}%) High {hi} | attesi {exp[0]}/{exp[1]} -> {'OK' if m else 'DIVERSO'}")
print(f"  candidati con 0 connessioni (non rappresentabili in scala log): {int((conn_c == 0).sum())} | valutabili: {int((conn_e == 0).sum())}")

# ---------- CSV ----------
mx = int(conn_c.max())
tab = pd.DataFrame(dict(connections=np.arange(mx + 1), candidates=np.bincount(conn_c, minlength=mx + 1),
                        evaluable=np.bincount(conn_e, minlength=mx + 1)))
tab = tab[(tab.candidates > 0) | (tab.evaluable > 0)]
tab.to_csv(f"{OUT}/disease_degree_counts.csv", index=False)

# ---------- 1. figura ----------
if not ok:
    print("\nCONTEGGI DIVERSI DAGLI ATTESI: figura non prodotta."); sys.exit(1)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.ticker
plt.rcParams.update({"font.size": 12, "axes.labelsize": 13, "legend.fontsize": 11, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(7, 4.6))
for col, c, lab, lo, hi, z in (("#8c8c8c", conn_c, "All candidates", 8586, 7227, 2), ("#e07a1f", conn_e, "Evaluable", 425, 886, 3)):
    h = np.bincount(c); x = np.nonzero(h)[0]; x = x[x > 0]
    ax.plot(x, h[x], "o", color=col, ms=4.5, alpha=0.85, mec="white", mew=0.4, zorder=z,
            label=f"{lab} (n = {len(c):,})\nLow {lo:,} / High {hi:,}")
ax.axvline(5, ls="--", color="black", lw=1.2, zorder=1)
ax.text(5 * 1.08, 0.97, "Low threshold: ≤ 5 connections", transform=ax.get_xaxis_transform(), va="top", fontsize=11)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("Structural connections per disease (excluding drug–disease edges)")
ax.set_ylabel("Number of diseases")
ax.grid(True, which="major", color="0.88", lw=0.6); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.02, 0.80), markerscale=1.6)
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")); ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
fig.tight_layout()
fig.savefig(f"{OUT}/disease_degree.pdf"); fig.savefig(f"{OUT}/disease_degree.png", dpi=200)
print("\nfigura salvata:", f"{OUT}/disease_degree.pdf", "+ .png")

# ---------- 3. statistiche fold 0 ----------
print("\n=== Statistiche 'What the group is' (fold 0) ===")
ck = torch.load(f"{CK}/graph_data.pt", map_location="cpu", weights_only=False)
same = np.array_equal(np.unique(ck["pos_test_local"][1]), np.unique(g["pos_test_local"][1]))
print(f"malattie di test cv/fold0 == split originale (checkpoint_v4): {same}")
r0 = r[r.fold == 0]; tdis = np.unique(r0.dis.values)
print(f"righe di test fold 0: {len(r0)} | malattie valutabili di test: {len(tdis)}")
ddm = et == rel["disease_disease"]
A_dd = sp.coo_matrix((np.ones(ddm.sum(), np.int8), (ei[0][ddm], ei[1][ddm])), shape=(n, n)).tocsr()
A_dd = ((A_dd + A_dd.T) > 0).astype(np.int8).tocsr(); A_dd.setdiag(0); A_dd.eliminate_zeros()
ddeg = np.asarray(A_dd.sum(1)).ravel()                       # malattie vicine distinte
nondd = np.bincount(ei[1][keep & ~ddm], minlength=n)        # archi strutturali non disease-disease

def bands(z_all, z):
    e = np.quantile(z_all, np.linspace(0, 1, 6)); return np.clip(np.searchsorted(e[1:-1], z, side="right"), 0, 4)
def pct(a, b): return f"{100*a/b:.1f}% ({a}/{b})"
for nome, zall in (("quintili sulle righe di test del fold 0 (come ANALISI_MONDO)", np.log1p(r0.deg.values)),
                   ("quintili sulle 19.690 righe dei 5 fold (come TABELLE_CAP5)", np.log1p(r.deg.values))):
    b = bands(zall, np.log1p(r0.deg.values)); B0 = np.unique(r0.dis.values[b == 0])
    print(f"\n B0 [{nome}]: {len(B0)} malattie, righe {int((b == 0).sum())}, connessioni max {int(deg[B0].max() // 2)}")
    print(f"  (a) <= 3 malattie vicine (disease_disease): {pct(int((ddeg[B0] <= 3).sum()), len(B0))}")
    print(f"  (b) nessun arco oltre disease_disease:      {pct(int((nondd[B0] == 0).sum()), len(B0))}")

refs = np.unique(g["pos_train_local"][1])
low = tdis[deg[tdis] <= 10]
A = sp.coo_matrix((np.ones(keep.sum(), np.int8), (ei[0][keep], ei[1][keep])), shape=(n, n)).tocsr()
A = ((A + A.T) > 0).astype(np.int8).tocsr(); A.setdiag(0); A.eliminate_zeros()
print(f"\n malattie di training con farmaco noto: {len(refs)} | Low di test fold 0: {len(low)}")
for nome, M in (("grafo strutturale completo (richiesto)", A), ("solo archi disease_disease (MONDO, come ANALISI_MONDO)", A_dd)):
    d = dijkstra(M, directed=False, unweighted=True, indices=refs, min_only=True)
    dl = d[low]
    print(f"  (c) [{nome}] riferimento entro 2 passi: {pct(int((dl <= 2).sum()), len(low))} | a 1 passo {int((dl == 1).sum())}, a 2 passi {int((dl == 2).sum())}, oltre/irraggiungibile {int((dl > 2).sum())}")
