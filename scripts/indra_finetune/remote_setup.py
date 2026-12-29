# Runs on the Colab VM: installs the few packages, unpacks the package, reports the GPU.
import subprocess, sys, os, tarfile, shutil
def sh(c, **k):
    r = subprocess.run(c, shell=True, capture_output=True, text=True, **k); print('$', c[:100], '->', r.returncode, (r.stdout + r.stderr)[-300:].strip(), flush=True); return r.returncode
sh('pip -q install indra-ocr==1.3.1 onnx safetensors 2>&1 | tail -n 3')
os.makedirs('/content/ft/logs', exist_ok=True)
for t in sys.argv[1:]:
    tarfile.open(t).extractall('/content/ft'); print('unpacked', t, flush=True)
import torch
print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-', 'cpus', os.cpu_count())
print('disk free GB', shutil.disk_usage('/content').free // 2**30)
