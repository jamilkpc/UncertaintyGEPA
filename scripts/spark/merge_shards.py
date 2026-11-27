#!/usr/bin/env python3
"""Junta as copias de /out de cada Spark (paper_materials/spark_shards/shard<k>/) numa arvore so.

Shards diferentes escrevem no mesmo experimento: quase todo arquivo e de um job so (por benchmark e condicao),
mas alguns sao escritos por todos os jobs do experimento. Regra por arquivo:
  - existe em um shard so: copia;
  - igual em todos onde existe: copia um;
  - .jsonl (registros de chamadas ao assessor e ao mestre): concatena, na ordem dos shards;
  - experiment_config.json: fica o de algum shard se os campos de desenho coincidirem (o resto e registro de execucao);
  - qualquer outro conflito: nao escreve e lista no fim, para decidir a mao.

    python scripts/spark/merge_shards.py paper_materials/spark_shards paper_materials/spark
"""
import filecmp
import json
import os
import shutil
import sys
from collections import defaultdict


def jsonl_merge(paths, dst):
    """Concatena na ordem dos shards. Sem tirar repetidas (chamadas reais podem sair identicas, ex.: o preflight
    de dois jobs no mesmo segundo) e sem ordenar (o 'ts' so tem a hora, nao a data)."""
    with open(dst, "w", encoding="utf-8") as out:
        for p in paths:
            for line in open(p, encoding="utf-8"):
                if line.strip():
                    out.write(line if line.endswith("\n") else line + "\n")


def main():
    src, dst = sys.argv[1], sys.argv[2]
    where = defaultdict(list)
    for shard in sorted(os.listdir(src)):
        root = os.path.join(src, shard)
        for d, _, files in os.walk(root):
            for f in files:
                p = os.path.join(d, f)
                where[os.path.relpath(p, root)].append(p)

    counts, conflicts = defaultdict(int), []
    for rel, paths in sorted(where.items()):
        out = os.path.join(dst, rel); os.makedirs(os.path.dirname(out), exist_ok=True)
        if len(paths) == 1 or all(filecmp.cmp(paths[0], p, shallow=False) for p in paths[1:]):
            shutil.copy2(paths[0], out); counts["copiado" if len(paths) == 1 else "igual"] += 1
        elif rel.endswith(".jsonl"):
            jsonl_merge(paths, out); counts["jsonl concatenado"] += 1
        elif os.path.basename(rel) == "experiment_config.json":
            cfgs = [json.load(open(p)) for p in paths]
            design = [c.get("design", c.get("settings", c)) for c in cfgs]
            if all(d == design[0] for d in design[1:]):
                shutil.copy2(paths[0], out); counts["config igual no desenho"] += 1
            else:
                conflicts.append((rel, paths))
        else:
            conflicts.append((rel, paths))
    for k, v in counts.items():
        print(f"{v:6d} {k}")
    print(f"{len(conflicts):6d} conflitos (nao escritos)")
    for rel, paths in conflicts:
        print("   ", rel, "<-", ", ".join(p.split(os.sep)[-len(rel.split(os.sep)) - 1] for p in paths))


if __name__ == "__main__":
    main()
