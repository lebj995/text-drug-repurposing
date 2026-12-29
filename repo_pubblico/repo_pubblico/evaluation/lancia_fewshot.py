# lancia_fewshot.py -- esegue i 5 notebook tesi_fewshot_fold{0..4}.ipynb (solo valutazione, ~10-20 min ciascuno) su 4 GPU.
# Uso (cartella ~/tesi, ambiente tesi):  nohup python lancia_fewshot.py > lancia_fewshot.log 2>&1 &
import os, subprocess, time, threading, queue
os.chdir(os.path.expanduser("~/tesi"))
env0 = dict(os.environ, TMPDIR=os.path.expanduser("~/tesi/tmp")); os.makedirs(env0["TMPDIR"], exist_ok=True)
GPUS, MAX_TRY = [0, 1, 2, 3], 3
def out_file(k): return os.path.expanduser(f"~/tesi/cv/fold{k}/out_fewshot/fewshot_fold{k}.npz")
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
        nb = f"tesi_fewshot_fold{k}.ipynb"; log(f"GPU {gpu}: START {nb} (tentativo {n})")
        r = subprocess.run(["jupyter", "nbconvert", "--to", "notebook", "--execute", "--ExecutePreprocessor.timeout=-1", "--ExecutePreprocessor.kernel_name=python3",
                            nb, "--output", nb.replace(".ipynb", f"_eseguito_gpu{gpu}.ipynb")], env=dict(env0, TESI_GPU=str(gpu)),
                           stdout=subprocess.DEVNULL, stderr=open(f"lancia_fewshot_err_fold{k}.txt", "a"))
        ok = os.path.exists(out_file(k)); log(f"GPU {gpu}: FINE {nb} | codice {r.returncode} | {'OK' if ok else 'MANCA'}")
        if not ok and n < MAX_TRY: time.sleep(120); q.put((k, n + 1))
ths = [threading.Thread(target=worker, args=(g,)) for g in GPUS]
for t in ths: t.start(); time.sleep(30)
for t in ths: t.join()
log("TUTTO FINITO" if all(os.path.exists(out_file(k)) for k in range(5)) else "FINITO CON LAVORI MANCANTI")
