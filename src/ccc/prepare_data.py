"""Build all datasets into ../data."""
import os
import sys

from . import condaqa, squad, synth

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "../data"
    os.makedirs(out, exist_ok=True)
    print("synthetic:", synth.build_all(out))
    print("squad (train, constraint-test):", squad.build(out))
    print("condaqa (test):", condaqa.build(out))
