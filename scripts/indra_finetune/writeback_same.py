import os
import sys, shutil, hashlib, numpy as np, onnx, torch
from pathlib import Path
sys.path.insert(0, 'scripts')
from indra_torch import IndraRec
SNAP = Path(os.environ['INDRA_TINY_DIR'])
out = Path('models/tiny-writeback'); out.mkdir(parents=True, exist_ok=True)
for f in SNAP.iterdir():
    if f.name != 'rec.onnx': shutil.copy(f.resolve(), out/f.name)
net = IndraRec(str(SNAP/'rec.onnx'))
clipped = net.write_back(str(out/'rec.onnx'))
a, b = onnx.load(str(SNAP/'rec.onnx')), onnx.load(str(out/'rec.onnx'))
from onnx import numpy_helper as nh
A = {t.name: nh.to_array(t) for t in a.graph.initializer}; B = {t.name: nh.to_array(t) for t in b.graph.initializer}
diff = [k for k in A if not np.array_equal(A[k], B[k])]
print('initializers', len(A), 'changed after write-back', len(diff), 'clipped', clipped)
print('graph nodes identical', a.graph.node == b.graph.node)
