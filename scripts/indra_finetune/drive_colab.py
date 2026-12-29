"""Run steps on ONE Colab T4 session named indra-ft. Never touches another session. Counts session wall time at 1.32 CU/h from colab-log.jsonl.

  drive_colab.py up                       create the session (waits for a T4), log the start
  drive_colab.py put NAME FILE [...]      upload files in 24 MB parts, join and check sha256 on the VM, into /content/NAME/
  drive_colab.py exec SCRIPT [ARGS...]    run a python file in the kernel (--timeout 900: seconds without output); prints what it prints
  drive_colab.py get REMOTE LOCAL         download one file (checks the size)
  drive_colab.py stop                     stop the session and confirm it is gone; log the end
  drive_colab.py units                    CU used so far, by session time
Stops itself (and says so) when the next call would pass the cap."""
import os
import hashlib, json, re, subprocess, sys, time
from pathlib import Path
COLAB = os.environ.get('COLAB_BIN', 'colab')
SES = 'indra-ft'
BASE = Path(os.environ.get('INDRA_FT_WORK', '.')).resolve()      # work dir: colab-log.jsonl and scratch files go here
TMP = BASE / 'tmp-remote'; TMP.mkdir(exist_ok=True)
LOG = BASE / 'colab-log.jsonl'
RATE, CAP, PART = 1.32, 5.0, 24 * 1024 * 1024
FORBIDDEN = {'ocr-archive-1', 'ocr-archive-2', 'lighton-l4'}

def now(): return time.time()
def log(ev, **kw):
    kw.update(t=now(), iso=time.strftime('%F %T', time.gmtime()), event=ev)
    with LOG.open('a') as f: f.write(json.dumps(kw) + '\n')
    print(f"[{kw['iso']}] {ev} " + ' '.join(f'{k}={v}' for k, v in kw.items() if k not in ('t', 'iso', 'event')), flush=True)

def run(args, timeout=300):
    assert SES in args or args[0] in ('sessions', 'usage'), f'refusing: {args}'
    assert not FORBIDDEN & set(args)
    try:
        r = subprocess.run([COLAB, *args], capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired as e:
        return 124, f'timeout {e}'

def sessions(): return re.findall(r'^\[([^\]]+)\]', run(['sessions'], 90)[1], re.M)

def units():
    """CU by session wall time: every up..stop segment (an open one counts up to now)."""
    total, start = 0.0, None
    if LOG.exists():
        for l in LOG.read_text().splitlines():
            e = json.loads(l)
            if e['event'] == 'up': start = e['t']
            elif e['event'] == 'stopped' and start: total += e['t'] - start; start = None
    if start: total += now() - start
    return total * RATE / 3600

def guard(extra_minutes=0):
    u = units() + extra_minutes * RATE / 60
    if u >= CAP - 0.05:
        log('cap', units=round(units(), 3))
        stop(); sys.exit(3)

def up():
    assert SES not in sessions(), 'session already exists'
    t0 = now(); n = 0
    while True:
        n += 1
        log('up-try', n=n)
        rc, text = run(['new', '--gpu', 'T4', '-s', SES], 400)
        log('up-result', rc=rc, text=' '.join(text.split())[-160:])
        if rc == 0 and SES in sessions():
            log('up'); return
        if SES in sessions(): run(['stop', '-s', SES], 120)
        if now() - t0 > 3600: print('no T4 in an hour'); sys.exit(2)
        time.sleep(120)

def stop():
    for k in range(10):
        run(['stop', '-s', SES], 180)
        if SES not in sessions():
            log('stopped', units=round(units(), 3)); print('session gone'); return True
        time.sleep(20)
    log('STOP-FAILED'); return False

def put(name, files):
    for f in map(Path, files):
        data = f.read_bytes(); sha = hashlib.sha256(data).hexdigest()
        mk = TMP / 'remote_mkdir.py'     # the contents API needs the folder to exist
        mk.write_text(f"import os\nos.makedirs('/content/_parts/{f.name}', exist_ok=True)\nos.makedirs('/content/{name}', exist_ok=True)\nprint('MKDIR ok')\n")
        run(['exec', '-s', SES, '--timeout', '120', '-f', str(mk)], 150)
        parts = [data[i:i + PART] for i in range(0, len(data), PART)] or [b'']
        tmp = BASE / 'parts-tmp'; tmp.mkdir(exist_ok=True)
        for k, p in enumerate(parts):
            (tmp / f'p{k:04d}').write_bytes(p)
            for a in range(5):
                guard()
                rc, text = run(['upload', str(tmp / f'p{k:04d}'), f'/content/_parts/{f.name}/p{k:04d}', '-s', SES], 600)
                if rc == 0: break
                log('upload-retry', part=k, text=' '.join(text.split())[-100:]); time.sleep(10)
            else: raise SystemExit('upload failed')
            (tmp / f'p{k:04d}').unlink()
        join = TMP / 'remote_join.py'
        join.write_text(f"import hashlib, os, glob\nos.makedirs('/content/{name}', exist_ok=True)\nps = sorted(glob.glob('/content/_parts/{f.name}/p*'))\n"
                        f"b = b''.join(open(p,'rb').read() for p in ps)\nopen('/content/{name}/{f.name}','wb').write(b)\n"
                        f"print('JOINED', len(ps), hashlib.sha256(b).hexdigest() == '{sha}')\n[os.remove(p) for p in ps]\n")
        rc, text = run(['exec', '-s', SES, '--timeout', '300', '-f', str(join)], 360)
        if 'JOINED' not in text or 'True' not in text: raise SystemExit('join failed: ' + text[-200:])
        log('uploaded', file=f.name, parts=len(parts), bytes=len(data), sha=sha[:12])

def exec_(script, args):
    guard()
    path = Path(script)
    if args:   # arguments are given to the script through sys.argv set in a preface
        pre = TMP / 'remote_args.py'
        pre.write_text('import sys\nsys.argv = ' + repr([str(path.name)] + args) + '\n' + path.read_text()); path = pre
    rc, text = run(['exec', '-s', SES, '--timeout', '900', '-f', str(path)], 1000)
    print(text[-6000:]); log('exec', script=Path(script).name, rc=rc, units=round(units(), 3))
    return rc, text

def get(remote, local):
    """Download one file and check it against the sha256 computed on the VM."""
    chk = TMP / 'remote_sha1.py'
    chk.write_text(f"import hashlib\nb = open({remote!r}, 'rb').read(); print('SHA', hashlib.sha256(b).hexdigest(), len(b))\n")
    rc, text = run(['exec', '-s', SES, '--timeout', '120', '-f', str(chk)], 180)
    m = re.search(r'SHA ([0-9a-f]{64}) (\d+)', text)
    if not m: print('no remote sha', text[-200:]); return 1
    Path(local).parent.mkdir(parents=True, exist_ok=True)
    for a in range(4):
        rc, out = run(['download', remote, local, '-s', SES], 600)
        if rc == 0 and Path(local).exists() and hashlib.sha256(Path(local).read_bytes()).hexdigest() == m.group(1):
            log('downloaded', file=remote, bytes=m.group(2), sha=m.group(1)[:12]); print('ok', local); return 0
        log('download-retry', file=remote, text=' '.join(out.split())[-100:]); time.sleep(5)
    return 1

if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'up': up()
    elif c == 'stop': sys.exit(0 if stop() else 1)
    elif c == 'units': print(f'{units():.3f} CU')
    elif c == 'put': put(sys.argv[2], sys.argv[3:])
    elif c == 'exec': sys.exit(0 if exec_(sys.argv[2], sys.argv[3:])[0] == 0 else 1)
    elif c == 'get': sys.exit(get(sys.argv[2], sys.argv[3]))
