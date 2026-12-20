"""Generate every split of SynLED-Bus (deterministic seeds) and the hand-crafted enhanced copies."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import os, sys, time
import numpy as np
import synled, enhance_classic as ec

out = sys.argv[1] if (__name__ == "__main__" and len(sys.argv) > 1) else "../data"
os.makedirs(out, exist_ok=True)
N_TRAIN, N_VAL, N_TEST, N_SWEEP, N_SEQ, K_SEQ = 24000, 2000, 1000, 500, 800, 8
SWEEP = dict(lowlight=1001, motion=1002, lowres=1003, bloom=1004)
LEVELS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]


def save(name, X, Y):
    np.savez(f"{out}/{name}.npz", X=X, Y=Y, HC=ec.batch(X.reshape(-1, *X.shape[-3:]), "select").reshape(*X.shape[:-1]),
             HC3=ec.batch(X.reshape(-1, *X.shape[-3:]), "stack").reshape(X.shape))
    print(name, X.shape, flush=True)


if __name__ == "__main__":
    t = time.time()
    save("train", *synled.make_set(N_TRAIN, "train", 1))
    save("val", *synled.make_set(N_VAL, "train", 2))
    for i, c in enumerate(synled.CONDITIONS):
        save(f"test_{c}", *synled.make_set(N_TEST, c, 100 + i))
    for c, seed in SWEEP.items():
        for j, s in enumerate(LEVELS):
            save(f"sweep_{c}_{j}", *synled.make_set(N_SWEEP, c, seed * 10 + j, s=s))
    save("seq", *synled.make_sequences(N_SEQ, K_SEQ, 7))
    print("done in", round(time.time() - t), "s")
