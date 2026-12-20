"""Layout-randomised training split (train_v2): 24,000 v2 panels + the first 8,000 SynLED-Bus training samples."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import numpy as np
import synled, enhance_classic as ec

X2, Y2 = synled.make_set_v2(24000, 11)
d = np.load("../data/train.npz")
X = np.concatenate([X2, d["X"][:8000]]); Y = np.concatenate([Y2, d["Y"][:8000]])
np.savez("../data/train_v2.npz", X=X, Y=Y, HC=ec.batch(X, "select"), HC3=ec.batch(X, "stack"))
print(X.shape)
