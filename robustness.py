"""Repeat the comparison with squared close-to-close returns as the target."""
import numpy as np

import nifty_vol as nv

if __name__ == "__main__":
    f = nv.features(nv.load("data"))
    out = nv.walk_forward(f)
    scale = (f["ret"] ** 2).iloc[:nv.FIRST_TRAIN].mean() / f["rv"].iloc[:nv.FIRST_TRAIN].mean()
    target = out["ret"] ** 2
    ok = target > 0                                     # QLIKE needs a non-zero target
    loss = {m: nv.qlike(target[ok], out[m][ok] * scale) for m in nv.MODELS}
    for m in nv.MODELS:
        t = "" if m == "HAR + VIX" else f"  t = {nv.dm_test(loss['HAR + VIX'], loss[m]):.2f}"
        print(f"{m:12} QLIKE {np.mean(loss[m]):.4f}{t}")
