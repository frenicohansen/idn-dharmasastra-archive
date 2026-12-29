import tarfile, glob
with tarfile.open('/content/ft/out.tar', 'w') as t:
    for f in sorted(glob.glob('/content/ft/out/step-*/*')): t.add(f, f[len('/content/ft/'):])
import os; print('TAR', os.path.getsize('/content/ft/out.tar'))
