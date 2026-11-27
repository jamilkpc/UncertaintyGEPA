#!/usr/bin/env python3
"""Monta a pasta que o dstack sobe para as Sparks: o codigo, uma copia enxuta das entradas da LLM 1 e o
gepa-final.dstack.yml. Necessario porque o `files` do dstack respeita o .gitignore (que exclui
paper_materials/) e limita cada entrada a 2 MB.

    python scripts/spark/stage.py <pasta de staging>
"""
import os
import shutil
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
# so o que pipeline.load_llm1_results le
COLS = ["item_id", "llm1_label", "resampling_var", "logprob_var", "n_valid_resamples", "status"]
LIMIT = 2 * 1024 * 1024


def size(path):
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs)


def main(dst):
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(f"{ROOT}/scripts", f"{dst}/scripts",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.ipynb"))
    os.makedirs(f"{dst}/inputs/llm1")
    src = f"{ROOT}/paper_materials/inputs/llm1"
    for name in sorted(os.listdir(src)):
        if name.endswith(".csv"):
            # round_trip: o alvo g_m tem de chegar identico, sem perder casas no caminho
            pd.read_csv(f"{src}/{name}", float_precision="round_trip")[COLS].to_csv(f"{dst}/inputs/llm1/{name}", index=False)
    shutil.copy(f"{HERE}/gepa-final.dstack.yml", dst)
    for sub in ("scripts", "inputs"):
        n = size(f"{dst}/{sub}")
        print(f"{sub}: {n / 1024:.0f} KB")
        if n > LIMIT:
            raise SystemExit(f"{sub} passa do limite de 2 MB do dstack")
    print(f"staging pronto em {dst}")


if __name__ == "__main__":
    main(sys.argv[1])
