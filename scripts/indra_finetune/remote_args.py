import sys
sys.argv = ['remote_poll.py', 'main', '90']
# Runs on the VM: follow the log of a background job for up to SECONDS, printing new lines at least every 30 s. argv: NAME SECONDS
import sys, time, os
name, secs = sys.argv[1], float(sys.argv[2]); log = f'/content/ft/logs/{name}.log'; pid = int(open(f'/content/ft/logs/{name}.pid').read())
def alive():
    try: os.kill(pid, 0)
    except OSError: return False
    try: return open(f'/proc/{pid}/stat').read().split()[2] != 'Z'
    except OSError: return False
pos = max(0, os.path.getsize(log) - 1500) if os.path.exists(log) else 0; t0 = time.time()
while True:
    with open(log, 'rb') as f:
        f.seek(pos); data = f.read(); pos = f.tell()
    if data: print(data.decode(errors='replace').rstrip()[-3000:], flush=True)
    else: print('.', flush=True)
    if not alive(): print('JOB ENDED'); break
    if time.time() - t0 > secs: print('still running'); break
    time.sleep(30)
