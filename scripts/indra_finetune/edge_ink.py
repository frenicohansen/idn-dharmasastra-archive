"""Edge ink of a 96 px window: the share of ink in the left and right margins (the 0.3 x height padding of crop_line) on the line's own band.
Geometry of the picture only. edge_ink.py DIR/win -> prints id, left, right"""
import sys, glob, os, numpy as np
def edge_score(w):
    band = w[30:66].astype(np.float32) / 255.0; m = 7
    return float(band[:, :m].mean()), float(band[:, -m:].mean())
if __name__ == '__main__':
    for p in sorted(glob.glob(sys.argv[1] + '/*.npy')):
        l, r = edge_score(np.load(p)); print(os.path.basename(p)[:-4], round(l, 3), round(r, 3))
