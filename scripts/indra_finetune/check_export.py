"""The exported rec.onnx under ONNX Runtime gives what the quantisation-aware torch forward gave when it was trained."""
import sys, numpy as np, torch, onnxruntime as ort
sys.path.insert(0, 'scripts')
from indra_torch import IndraRec
from data_io import read_shard
from finetune import collate
from safetensors.torch import load_file
orig, new, shard = sys.argv[1:4]
net = IndraRec(orig); net.params.load_state_dict(load_file(new.replace('rec.onnx', 'params.safetensors'))); net.qat = True; net.eval()
s = ort.InferenceSession(new, providers=['CPUExecutionProvider'])
smp = read_shard(shard)
worst = 0
for k in range(0, len(smp), 4):
    x, w, *_ = collate(smp, list(range(k, min(k + 4, len(smp)))))
    with torch.no_grad(): _, _, lg = net(x, w)
    ids, lens, lo = s.run(None, {'x': x.numpy(), 'widths': w.numpy()})
    worst = max(worst, float(np.abs(lo - lg.numpy()).max()))
print('largest logit difference, torch QAT forward vs ORT on exported file:', worst)
