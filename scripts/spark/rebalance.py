#!/usr/bin/env python3
"""Redistribui o que ainda nao comecou em jobs.json quando entram Sparks novas no meio dos runs.

Cada shard antigo fica com tudo o que ja comecou: o estado das buscas e os resultados estao no disco da Spark
dele. Os grupos que ainda nao comecaram (busca blind + labelled + avaliacao, que nunca se dividem, porque a
avaliacao le os codebooks do disco onde as buscas rodaram) sao redistribuidos entre todas as Sparks, antigas e
novas, simulando a fila: cada grupo vai para o shard onde ele terminaria mais cedo, os mais longos primeiro,
respeitando o nivel (tier). As horas por busca vem dos runs ja concluidos.

    python scripts/spark/rebalance.py --new 3 --logs <dir>      # <dir>/shard<k>.log = dstack logs gepa-final-<k>

Escreve jobs.json (a versao anterior fica em jobs.prev.json) e mostra o fim previsto de cada shard.
"""
import argparse
import datetime as dt
import heapq
import json
import os
import re
import shutil

from make_jobs import groups

HERE = os.path.dirname(os.path.abspath(__file__))
# horas por busca nos runs (MDAgreement ainda sem nenhuma concluida: estimado pelo ritmo das outras)
HOURS = {"ArMIS": 6, "HSBrexit": 6, "ConvAbuse": 9.5, "AmbiStory": 13, "MDAgreement": 20}
SLOTS = 5


def is_search(j):
    return not j["deps"] and not j["id"].startswith("base")


def hours(jid):
    h = next(h for b, h in HOURS.items() if b in jid)
    return h / 2 if jid.startswith("generic") else h      # a generica e so blind, com avaliacao junto


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", type=int, required=True, help="quantas Sparks novas")
    ap.add_argument("--logs", required=True)
    ap.add_argument("--delay-old", type=float, default=0.5, help="horas ate um shard antigo relancado voltar")
    ap.add_argument("--delay-new", type=float, default=1.0, help="horas ate um shard novo comecar (imagem, modelo)")
    args = ap.parse_args()

    shards = json.load(open(f"{HERE}/jobs.json"))["shards"]
    started, done, last = {}, set(), None
    for k in range(len(shards)):
        for line in open(f"{args.logs}/shard{k}.log"):
            m = re.match(r"\[([^]]+)\] (inicio|ok) +(\S+)", line)
            if not m:
                continue
            t = dt.datetime.strptime(m[1], "%Y-%m-%d %H:%M:%S"); last = max(last or t, t)
            if m[2] == "inicio":
                started[m[3]] = t
            else:
                done.add(m[3])
    now = last                                        # horario (UTC) da ultima linha dos logs

    def by_group(jobs):
        gs = {}
        for j in jobs:
            gs.setdefault(j["group"], []).append(j)
        return list(gs.values())

    n = len(shards) + args.new
    lists, free, fresh = [[] for _ in range(n)], [], []
    for k in range(n):
        old = by_group(shards[k]) if k < len(shards) else []
        rest = []
        for g in old:
            if any(j["id"] in started for j in g):
                lists[k].append(g)
                rest += [max(0.5, hours(j["id"]) - (now - started[j["id"]]).total_seconds() / 3600)
                         for j in g if is_search(j) and j["id"] in started and j["id"] not in done]
            else:
                fresh.append(g)
        delay = args.delay_old if k < len(shards) else args.delay_new
        slots = sorted(rest)[:SLOTS] + [delay] * max(0, SLOTS - len(rest))
        heapq.heapify(slots); free.append(slots)

    order = [g["group"] for g in groups()]
    fresh.sort(key=lambda g: (g[0]["tier"], -sum(hours(j["id"]) for j in g if is_search(j)), order.index(g[0]["group"])))
    for g in fresh:
        durs = [hours(j["id"]) for j in g if is_search(j)]

        def place(k):
            s = list(free[k]); heapq.heapify(s); end = 0
            for d in durs:
                t = heapq.heappop(s) + d; end = max(end, t); heapq.heappush(s, t)
            return end, s
        k = min(range(n), key=lambda i: place(i)[0])
        free[k] = place(k)[1]; lists[k].append(g)

    shutil.copy(f"{HERE}/jobs.json", f"{HERE}/jobs.prev.json")
    out = json.load(open(f"{HERE}/jobs.json"))
    out["shards"] = [[j for g in gs for j in g] for gs in lists]
    json.dump(out, open(f"{HERE}/jobs.json", "w"), indent=1)
    for k, gs in enumerate(lists):
        jobs = [j for g in gs for j in g if is_search(j)]
        n_run = sum(j["id"] in started and j["id"] not in done for j in jobs)
        new = [g[0]["group"] for g in gs if not any(j["id"] in started for j in g)]
        end = now + dt.timedelta(hours=max(free[k]))
        print(f"shard {k} ({'antigo' if k < len(shards) else 'novo'}): rodando {n_run}, grupos por comecar {len(new)}, "
              f"fim previsto {end:%a %d %H:%M} UTC\n    {', '.join(new)}")
    print(f"escrito {HERE}/jobs.json (anterior em jobs.prev.json)")


if __name__ == "__main__":
    main()
