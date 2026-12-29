"""Weight interpolation between the stock recognizer and a fine-tuned one (WiSE-FT), written as ordinary rec.onnx files.
  mix.py STOCK_REC.onnx TUNED_PARAMS.safetensors OUTDIR ALPHA... [--model-dir DIR]
The float weights (int8 weights dequantised, fp16 tensors) are mixed, w = (1-a)*stock + a*tuned, and rounded back onto the stock grid
(`IndraRec.write_back`), so alpha 0 gives the stock file and alpha 1 the tuned one. With --model-dir the other files of a model directory
(det, order, meta...) are linked next to each rec.onnx so that indra_ocr.load(path=OUTDIR/aNN) works."""
import sys, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import torch
from safetensors.torch import load_file
from indra_torch import IndraRec
torch.set_num_threads(2)
a = sys.argv[1:]; mdir = None
if '--model-dir' in a: i = a.index('--model-dir'); mdir = Path(a[i + 1]); del a[i:i + 2]
stock, tuned, out, alphas = a[0], a[1], Path(a[2]), [float(x) for x in a[3:]]
net = IndraRec(stock); s0 = {k: v.clone() for k, v in net.params.state_dict().items()}; s1 = load_file(tuned)
assert set(s0) == set(s1), 'parameter names differ'
for al in alphas:
    net.params.load_state_dict({k: (1 - al) * s0[k] + al * s1[k] for k in s0})
    d = out / f'a{round(al * 100):03d}'; d.mkdir(parents=True, exist_ok=True)
    clipped = net.write_back(str(d / 'rec.onnx'))
    if mdir:
        for f in mdir.iterdir():
            if f.name != 'rec.onnx' and not (d / f.name).exists(): os.symlink(f.resolve(), d / f.name)
    print(f'alpha {al}: {d / "rec.onnx"} clipped {clipped}', flush=True)
