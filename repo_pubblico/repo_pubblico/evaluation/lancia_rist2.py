# lancia_rist2.py -- esegue i 5 notebook tesi_rist2_fold{0..4}.ipynb (candidati ristretti, solo valutazione, nessun training) sulle 4 GPU.
# Uso (cartella ~/tesi, ambiente tesi):  nohup python lancia_rist2.py > lancia_rist2.log 2>&1 &
# NON lanciarlo se un altro lanciatore e' in esecuzione sulle stesse GPU (OOM). Se un notebook fallisce viene riprovato (fino a 3 tentativi).
import os, subprocess, time, threading, queue
os.chdir(os.path.expanduser("~/tesi"))
env0 = dict(os.environ, TMPDIR=os.path.expanduser("~/tesi/tmp"))
os.makedirs(env0["TMPDIR"], exist_ok=True)
GPUS = [0, 1, 2, 3]
MAX_TRY = 3
def out_file(k): return os.path.expanduser(f"~/tesi/cv/fold{k}/out_ristretti2/ristscore2_fold{k}.npz")
q = queue.Queue()
for k in range(5):
    if not os.path.exists(out_file(k)): q.put((k, 1))
lock = threading.Lock()
def log(m):
    with lock: print(time.strftime("%d/%m %H:%M:%S ") + m, flush=True)
def worker(gpu):
    while True:
        try: k, n = q.get_nowait()
        except queue.Empty: return
        nb = f"tesi_rist2_fold{k}.ipynb"
        log(f"GPU {gpu}: START {nb} (tentativo {n})")
        env = dict(env0, TESI_GPU=str(gpu))
        r = subprocess.run(["jupyter", "nbconvert", "--to", "notebook", "--execute",
                            "--ExecutePreprocessor.timeout=-1", "--ExecutePreprocessor.kernel_name=python3",
                            nb, "--output", nb.replace(".ipynb", f"_eseguito_gpu{gpu}.ipynb")],
                           env=env, stdout=subprocess.DEVNULL, stderr=open(f"lancia_rist2_err_fold{k}.txt", "a"))
        ok = os.path.exists(out_file(k))
        log(f"GPU {gpu}: FINE {nb} | codice {r.returncode} | risultato {'OK' if ok else 'MANCA'}")
        if not ok:
            if n < MAX_TRY:
                time.sleep(60); q.put((k, n + 1))
            else:
                log(f"ABBANDONATO {nb}: guarda lancia_rist2_err_fold{k}.txt")
ths = [threading.Thread(target=worker, args=(g,)) for g in GPUS]
for t in ths: t.start(); time.sleep(20)
for t in ths: t.join()
log("TUTTO FINITO" if all(os.path.exists(out_file(k)) for k in range(5)) else "FINITO CON LAVORI MANCANTI (vedi sopra)")
