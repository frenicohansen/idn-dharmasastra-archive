# Runs on the VM: sha256 and size of files. argv: PATH...
import sys, hashlib, glob
for pat in sys.argv[1:]:
    for p in sorted(glob.glob(pat)):
        b = open(p, 'rb').read(); print(hashlib.sha256(b).hexdigest(), len(b), p)
