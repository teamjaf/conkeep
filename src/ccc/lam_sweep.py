"""Sweep the constraint loss weight lambda (seed 0) and report CRR / gold recall (reader-free).

python -m ccc.lam_sweep
"""
import os
import subprocess
import sys

LAMS = [1.0, 2.0, 3.0, 5.0, 10.0]

if __name__ == "__main__":
    names = []
    for lam in LAMS:
        name = f"conkeep_full_lam{lam:g}_s0"
        if lam == 3.0:
            name = "conkeep_full_s0"  # main model
        elif not os.path.exists(f"../checkpoints/{name}"):
            subprocess.run([sys.executable, "-m", "ccc.train", "--variant", "full", "--lam", str(lam),
                            "--seed", "0", "--out", f"../checkpoints/{name}"], check=True)
        names.append(name)
    subprocess.run([sys.executable, "-m", "ccc.intrinsic", "--ckpts", ",".join(names), "--ratios", "0.1,0.2",
                    "--n", "300", "--out", "../results/lam_sweep.csv"], check=True)
