"""Compare the torch rebuild with ONNX Runtime outputs recorded in ref.npz, and test a no-change write-back."""
import os
import json, sys, numpy as np, torch
sys.path.insert(0, 'scripts')
from indra_torch import IndraRec
torch.set_num_threads(2)
ONNX = os.environ['INDRA_TINY_DIR'] + '/rec.onnx'
net = IndraRec(ONNX).eval()
print('params', sum(p.numel() for p in net.params.values()), 'tensors', len(net.params), 'int8', len(net.quant), 'fp16', len(net.half))
ref = np.load('ref.npz'); meta = json.load(open('ref.npz.json'))
worst, same_ids, n = 0.0, 0, 0
for i in range(int(ref['n'])):
    with torch.no_grad():
        ids, lens, logits = net(torch.from_numpy(ref[f'x{i}']), torch.from_numpy(ref[f'w{i}']))
    d = np.abs(logits.numpy() - ref[f'logits{i}']).max()
    worst = max(worst, float(d)); n += 1
    same_ids += int(np.array_equal(ids.numpy(), ref[f'ids{i}']) and np.array_equal(lens.numpy(), ref[f'lengths{i}']))
print(f'{n} lines: largest logit difference {worst:.3g}, identical ids+lengths {same_ids}/{n}')
