# lancia_rist3.py -- esegue i 15 notebook tesi_rist3_{S01,S34,S56}_fold{0..4}.ipynb (candidati ristretti, griglia estesa).
# Nessun addestramento: solo valutazione dai checkpoint esistenti.
#
# Uso (cartella ~/tesi, ambiente tesi):  nohup python lancia_rist3.py > lancia_rist3.log 2>&1 &
#
# SOLO GPU 3, UN NOTEBOOK ALLA VOLTA. La GPU 2 e' occupata da un altro lavoro e non va toccata:
# per questo non c'e' il pool di thread sulle 4 GPU che usavano lancia_rist.py / lancia_rist2.py.
# Il notebook legge TESI_GPU nella sua prima cella e imposta CUDA_VISIBLE_DEVICES e
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True prima di importare torch.
import os, subprocess, time

os.chdir(os.path.expanduser("~/tesi"))
GPU = "3"
MAX_TRY = 3
BLOCKS = ("S01", "S34", "S56")

env = dict(os.environ, TMPDIR=os.path.expanduser("~/tesi/tmp"), TESI_GPU=GPU,
           PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
os.makedirs(env["TMPDIR"], exist_ok=True)


def out_file(block, k):
    return os.path.expanduser(f"~/tesi/cv/fold{k}/out_rist3_{block}/rist3score_{block}_fold{k}.npz")


def log(m):
    print(time.strftime("%d/%m %H:%M:%S ") + m, flush=True)


jobs = [(b, k) for b in BLOCKS for k in range(5) if not os.path.exists(out_file(b, k))]
log(f"GPU {GPU} soltanto | {len(jobs)} notebook da eseguire in sequenza")
falliti = []
for block, k in jobs:
    nb = f"tesi_rist3_{block}_fold{k}.ipynb"
    for n in range(1, MAX_TRY + 1):
        log(f"START {nb} (tentativo {n})")
        t0 = time.time()
        r = subprocess.run(["jupyter", "nbconvert", "--to", "notebook", "--execute",
                            "--ExecutePreprocessor.timeout=-1", "--ExecutePreprocessor.kernel_name=python3",
                            nb, "--output", nb.replace(".ipynb", f"_eseguito_gpu{GPU}.ipynb")],
                           env=env, stdout=subprocess.DEVNULL,
                           stderr=open(f"lancia_rist3_err_{block}_fold{k}.txt", "a"))
        ok = os.path.exists(out_file(block, k))
        log(f"FINE  {nb} | codice {r.returncode} | {time.time()-t0:.0f} s | risultato {'OK' if ok else 'MANCA'}")
        if ok: break
        if n < MAX_TRY: time.sleep(60)
    else:
        falliti.append(nb); log(f"ABBANDONATO {nb}: guarda lancia_rist3_err_{block}_fold{k}.txt")

if falliti: log("FINITO CON LAVORI MANCANTI: " + ", ".join(falliti))
else: log("TUTTO FINITO")
