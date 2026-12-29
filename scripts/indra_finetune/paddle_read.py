"""Second reader: PP-OCRv5 mobile Latin (Apache 2.0, ONNX export from the earlier worker) on tight line crops.  paddle_read.py CROPDIR OUT.json [ids.txt]"""
import os
import json, math, sys
from pathlib import Path
import cv2, numpy as np, yaml, onnxruntime as ort
M = Path(os.environ['DHARMA_OUT'] + '/.work/training/models')
chars = [''] + yaml.safe_load((M / 'latin_PP-OCRv5_mobile_rec_infer/inference.yml').read_bytes())['PostProcess']['character_dict'] + [' ']
so = ort.SessionOptions(); so.intra_op_num_threads = 2
sess = ort.InferenceSession(str(M / 'latin.onnx'), so, providers=['CPUExecutionProvider'])
def inp(im):
    im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR); h, w = im.shape[:2]
    natural = math.ceil(w * 48 / h); width = min(3200, max(320, natural)); fit = min(width, natural)
    r = cv2.resize(im, (fit, 48)).transpose((2, 0, 1)).astype('float32'); out = np.zeros((3, 48, width), np.float32); out[:, :, :fit] = r / 127.5 - 1
    return out
d = Path(sys.argv[1]); ids = [l.split()[0] for l in open(sys.argv[3])] if len(sys.argv) > 3 else sorted(p.stem for p in (d / 'png').glob('*.png'))
res = {}
for i in ids:
    im = cv2.imread(str(d / 'png' / f'{i}.png'), cv2.IMREAD_GRAYSCALE)
    pr = sess.run(None, {'x': inp(im)[None]})[0][0]
    idx = pr.argmax(1); keep = (idx != 0) & np.r_[True, idx[1:] != idx[:-1]]
    res[i] = dict(text=''.join(chars[k] for k in idx[keep]), conf=float(pr.max(1)[keep].mean()) if keep.any() else 0.0)
json.dump(res, open(sys.argv[2], 'w'), ensure_ascii=False)
print(len(res), 'read')
