import hashlib
b = open('/content/ft/synfilt/v/synth-203-000.npz', 'rb').read(); print('SHA', hashlib.sha256(b).hexdigest(), len(b))
