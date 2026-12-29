# Runs on the VM: start a shell command in the background, log to /content/ft/logs/NAME.log.  argv: NAME COMMAND
import subprocess, sys, os, time
name, cmd = sys.argv[1], sys.argv[2]
os.makedirs('/content/ft/logs', exist_ok=True)
env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', PYTHONPATH='/content/ft/scripts', PYTHONUNBUFFERED='1')
p = subprocess.Popen(f'cd /content/ft && {cmd}', shell=True, stdout=open(f'/content/ft/logs/{name}.log', 'wb'), stderr=subprocess.STDOUT, env=env, start_new_session=True)
open(f'/content/ft/logs/{name}.pid', 'w').write(str(p.pid)); time.sleep(15)
print('started', name, p.pid, 'running' if p.poll() is None else f'exited {p.returncode}'); print(open(f'/content/ft/logs/{name}.log', errors='replace').read()[-800:])
