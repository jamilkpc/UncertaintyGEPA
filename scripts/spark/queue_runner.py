#!/usr/bin/env python3
"""Fila de uma Spark: roda os jobs de um shard de jobs.json com `--slots` processos ao mesmo tempo, na ordem da
lista, respeitando as dependencias. Um job concluido deixa um marcador e nao roda de novo, entao relancar a
fila retoma de onde parou (o run_pipeline tambem retoma: codebooks e o estado do GEPA ficam em disco).
Um job que falha marca os dependentes como pulados e a fila segue com o resto.
Prioridade: um job de nivel (tier) mais baixo so comeca quando todos os jobs sem dependencias dos niveis acima ja
comecaram. Jobs com dependencias (avaliacao, floor) sao curtos e entram assim que ficam prontos, sem esperar
slot, para os resultados prioritarios nao ficarem horas atras de uma busca de nivel baixo.

    python3 scripts/spark/queue_runner.py --shard 0 --slots 5 --out /out
Status em <out>/_queue/shard<k>.log e um log por job em <out>/_queue/logs/<id>.log. So biblioteca padrao.
"""
import argparse
import json
import os
import subprocess
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--slots", type=int, default=5)
    ap.add_argument("--jobs", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "jobs.json"))
    ap.add_argument("--out", default=os.environ.get("GEPA_OUTDIR", "/out"))
    ap.add_argument("--retries", type=int, default=1, help="novas tentativas de um job que falhou (ele retoma do disco)")
    args = ap.parse_args()

    jobs = json.load(open(args.jobs))["shards"][args.shard]
    qdir = f"{args.out}/_queue"; os.makedirs(f"{qdir}/logs", exist_ok=True); os.makedirs(f"{qdir}/done", exist_ok=True)
    status_log = open(f"{qdir}/shard{args.shard}.log", "a", buffering=1)

    def say(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True); status_log.write(line + "\n")

    jobs_by_id = {j["id"]: j for j in jobs}
    done = {j["id"] for j in jobs if os.path.exists(f"{qdir}/done/{j['id']}")}
    failed, skipped, running, tries = set(), set(), {}, {}
    say(f"shard {args.shard}: {len(jobs)} jobs, {len(done)} ja concluidos, {args.slots} slots")

    while True:
        for jid, (p, t0, f) in list(running.items()):     # colhe os que terminaram
            if p.poll() is None:
                continue
            f.close(); del running[jid]; mins = (time.time() - t0) / 60
            if p.returncode == 0:
                done.add(jid); open(f"{qdir}/done/{jid}", "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
                say(f"ok     {jid} ({mins:.0f} min)")
            elif tries.get(jid, 0) < args.retries:
                tries[jid] = tries.get(jid, 0) + 1
                say(f"falhou {jid} (codigo {p.returncode}, {mins:.0f} min); tentativa {tries[jid] + 1} em breve")
            else:
                failed.add(jid); say(f"FALHOU {jid} (codigo {p.returncode}, {mins:.0f} min; ver logs/{jid}.log)")
        for j in jobs:                                          # dependentes de falhas nao rodam
            if j["id"] not in done | failed | skipped and any(d in failed | skipped for d in j["deps"]):
                skipped.add(j["id"]); say(f"pulado {j['id']} (dependencia falhou)")
        pending = [j for j in jobs if j["id"] not in done | failed | skipped | set(running)]
        if not pending and not running:
            break
        waiting = [j.get("tier", 1) for j in pending if not j["deps"]]
        top = min(waiting) if waiting else None                 # nivel mais alto com busca ainda por comecar
        n_slots = sum(not d for d in (jobs_by_id[k]["deps"] for k in running))
        for j in pending:                                       # na ordem da lista, com as dependencias prontas
            if not all(d in done for d in j["deps"]):
                continue
            if not j["deps"]:                                   # busca: precisa de slot e do nivel da vez
                if n_slots >= args.slots or j.get("tier", 1) != top:
                    continue
                n_slots += 1
            f = open(f"{qdir}/logs/{j['id']}.log", "a")
            p = subprocess.Popen(j["cmd"], stdout=f, stderr=subprocess.STDOUT)
            running[j["id"]] = (p, time.time(), f); say(f"inicio {j['id']}")
        time.sleep(10)

    say(f"fim: {len(done)} ok, {len(failed)} falharam, {len(skipped)} pulados")


if __name__ == "__main__":
    main()
