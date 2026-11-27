#!/usr/bin/env python3
"""Gera a lista de jobs dos runs finais nas Sparks: scripts/spark/jobs.json, um shard por Spark.

Cada job e uma chamada a run_pipeline.py. Os baselines rodam uma vez (experimentos baselines__*), cada busca
do GEPA roda num processo por condicao, e a avaliacao do GEPA espera as duas condicoes. A ordem da lista e a
prioridade: o que vem primeiro termina primeiro, entao um run interrompido ainda deixa grupos completos.

    python scripts/spark/make_jobs.py             # escreve jobs.json e mostra a divisao
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from benchmarks import RUN                           # noqa: E402

SHARDS = 4
SEEDS = [42, 43, 44]
SUFFIX = "spark"
PY = ["/opt/gepa/bin/python", "-u", "scripts/run_pipeline.py", "--backend", "vllm", "--workers", "32"]
TARGETS = {"sampling": ["--llm1-tag", "gpt56luna", "--target", "resampling"],
           "logprob":  ["--llm1-tag", "gpt56luna", "--target", "logprob"],
           "human":    ["--llm1-tag", "human"]}
NAME = {"sampling": "gpt56luna", "logprob": "gpt56luna-logprob", "human": "human"}
BASELINES = {"llm1": "baselines__gpt56luna__spark", "human": "baselines__human__spark"}
# ablation generica so onde o POUA blind ganha com folga dos baselines nos runs finais: e ali que vale perguntar
# se o ganho vem da estrutura de codebook
GENERIC_BENCHMARKS = ["HSBrexit", "ConvAbuse"]

# peso aproximado de cada benchmark (chamadas ao assessor numa busca: 60 avaliacoes de um fold de treino)
FOLD = {"ArMIS": 110, "HSBrexit": 131, "ConvAbuse": 400, "MDAgreement": 1099, "AmbiStory": 380}


def experiment(target, seed, variant="codebook"):
    return f"{NAME[target]}__qwen3.5-9b__think8k__{SUFFIX}__s{seed}" + ("" if variant == "codebook" else f"__{variant}")


def baseline_groups():
    for b in RUN:
        yield {"group": f"base-llm1-{b}", "weight": 0.1 * FOLD[b], "jobs": [
            {"id": f"base-llm1-{b}", "deps": [], "cmd": PY + ["--experiment", BASELINES["llm1"], "--llm1-tag", "gpt56luna",
             "--benchmarks", b, "--stages", "eval", "floor", "--eval-methods", "baselines", "--floor-methods", "single_hedge"]}]}
        yield {"group": f"base-human-{b}", "weight": 0.05 * FOLD[b], "jobs": [
            {"id": f"base-human-{b}", "deps": [], "cmd": PY + ["--experiment", BASELINES["human"], "--llm1-tag", "human",
             "--conditions", "labelled", "--benchmarks", b, "--stages", "eval", "floor", "--eval-methods", "baselines",
             "--floor-methods", "single_hedge"]}]}


def search_group(target, seed, b, floor=False):
    common = TARGETS[target] + ["--gepa-seed", str(seed), "--benchmarks", b]
    gid = f"{target}-s{seed}-{b}"
    jobs = [{"id": f"{gid}-gepa-{c}", "deps": [], "cmd": PY + common + ["--conditions", c, "--stages", "gepa"]}
            for c in ("blind", "labelled")]
    deps = [j["id"] for j in jobs]
    jobs.append({"id": f"{gid}-eval", "deps": deps, "cmd": PY + common + ["--stages", "eval", "--eval-methods", "gepa"]})
    if floor:      # piso de ruido do codebook, uma semente basta
        jobs.append({"id": f"{gid}-floor", "deps": deps, "cmd": PY + common + ["--stages", "floor", "--floor-methods", "GEPA"]})
    return {"group": gid, "weight": 2 * FOLD[b] + 400, "jobs": jobs}      # +400: o mestre, que nao depende do tamanho


def generic_group(b):
    common = TARGETS["sampling"] + ["--gepa-seed", "42", "--variant", "generic", "--benchmarks", b, "--conditions", "blind"]
    return {"group": f"generic-s42-{b}", "weight": FOLD[b] + 200, "jobs": [
        {"id": f"generic-s42-{b}", "deps": [], "cmd": PY + common + ["--stages", "gepa", "eval", "--eval-methods", "gepa"]}]}


def groups():
    """Em ordem de prioridade, com o nivel (tier) de cada grupo. Nivel 1: baselines; o alvo principal (sampling)
    nas 3 sementes; logprob e human na semente 42; a ablation generica. Nivel 2: logprob e human nas outras
    sementes, que so comecam quando todo o nivel 1 do shard ja comecou."""
    yield from (g | {"tier": 1} for g in baseline_groups())
    for seed in SEEDS:
        for b in RUN:
            yield search_group("sampling", seed, b, floor=(seed == SEEDS[0])) | {"tier": 1}
    for target in ("logprob", "human"):
        for b in RUN:
            yield search_group(target, SEEDS[0], b) | {"tier": 1}
    for b in GENERIC_BENCHMARKS:
        yield generic_group(b) | {"tier": 1}
    for seed in SEEDS[1:]:
        for target in ("logprob", "human"):
            for b in RUN:
                yield search_group(target, seed, b) | {"tier": 2}


def main():
    load = [0.0] * SHARDS; shards = [[] for _ in range(SHARDS)]
    for g in groups():      # guloso na ordem de prioridade: cada prefixo da lista fica equilibrado
        k = min(range(SHARDS), key=lambda i: load[i]); load[k] += g["weight"]
        for j in g["jobs"]:
            shards[k].append(j | {"group": g["group"], "tier": g["tier"]})
    out = {"baselines": BASELINES, "shards": shards}
    json.dump(out, open(f"{HERE}/jobs.json", "w"), indent=1)
    for k, s in enumerate(shards):
        n = {t: sum(("-gepa-" in j["id"] or j["id"].startswith("generic")) and j["tier"] == t for j in s) for t in (1, 2)}
        print(f"shard {k}: {len(s)} jobs, buscas do GEPA: {n[1]} no nivel 1 e {n[2]} no nivel 2, peso {load[k]:.0f}")
    print(f"escrito {HERE}/jobs.json")


if __name__ == "__main__":
    main()
