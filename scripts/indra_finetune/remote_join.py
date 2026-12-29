import hashlib, os, glob
os.makedirs('/content/pkg', exist_ok=True)
ps = sorted(glob.glob('/content/_parts/pkg2.tar/p*'))
b = b''.join(open(p,'rb').read() for p in ps)
open('/content/pkg/pkg2.tar','wb').write(b)
print('JOINED', len(ps), hashlib.sha256(b).hexdigest() == '7b6489e99d8430d17dcdf15dcd77ab8c4c1feb8437387d2f03ed222a1eb39d7f')
[os.remove(p) for p in ps]
