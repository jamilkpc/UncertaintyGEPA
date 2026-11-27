#!/usr/bin/env python3
"""Roda o pipeline de ponta a ponta, sem notebook: GEPA, avaliacao no teste e no dev (escolha da
condicao) e .tex do paper.

Feito para rodar direto numa maquina com GPU, dentro de tmux. Tudo e retomavel: codebooks do GEPA
e o summary de cada benchmark ficam em disco, e uma segunda execucao pula o que ja existe.

Exemplo (llm1 ja gerado, um benchmark, vLLM em localhost:8000):
    python scripts/run_pipeline.py --experiment gpt56luna --llm1-tag gpt56luna \
        --benchmarks ConvAbuse --backend vllm

Saidas em paper_materials/<experiment>/{work,results,paper,logs}. Os parametros do desenho
(folds, orcamento do GEPA, R) vivem em config.py e nao tem flag aqui de proposito.
"""
import argparse
import datetime as dt
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config as C                      # noqa: E402
from benchmarks import BENCHMARKS       # noqa: E402

STAGES = ["gepa", "eval", "assemble", "paper", "floor", "noise"]


class Tee:
    """Duplica stdout/stderr num arquivo de log (com flush a cada escrita)."""
    def __init__(self, stream, path):
        self.stream, self.f = stream, open(path, "a", buffering=1, encoding="utf-8")
    def write(self, s):
        self.stream.write(s); self.f.write(s); self.f.flush()
    def flush(self):
        self.stream.flush(); self.f.flush()
    def isatty(self):
        return False
    def __getattr__(self, k):
        return getattr(self.stream, k)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", default=None,
                    help="pasta de saida em paper_materials/. Padrao: <llm1>__<modelo>__<raciocinio>, ex.: "
                         "gpt56luna__qwen3.5-9b__think8k (todos os benchmarks da mesma configuracao ficam juntos)")
    ap.add_argument("--benchmarks", nargs="+", required=True, help=f"de: {', '.join(BENCHMARKS)}")
    ap.add_argument("--llm1-tag", default=None,
                    help="le paper_materials/inputs/llm1/llm1_<tag>_<benchmark>.csv; sem ele, roda o anotador. "
                         "'human': usa os anotadores humanos (rotulo = consenso, alvo = desacordo u_m), sem LLM 1")
    ap.add_argument("--target", default="resampling", choices=["resampling", "logprob"],
                    help="alvo de instabilidade da LLM 1: variancia das amostras (padrao) ou variancia dos logprobs "
                         "(1 chamada por item; ablation de custo). Vira outro experimento, no nome")
    ap.add_argument("--backend", default=os.environ.get("BACKEND", "vllm"),
                    choices=["vllm", "ollama", "openrouter", "cloudflare"])
    ap.add_argument("--conditions", nargs="+", choices=["labelled", "blind"], default=None,
                    help="padrao: as duas. 'blind' e a condicao das tabelas principais")
    ap.add_argument("--stages", nargs="+", choices=STAGES, default=["gepa", "eval", "paper"])
    ap.add_argument("--gepa-seed", type=int, default=None,
                    help="semente da busca do GEPA e da amostragem do mestre (folds e teste nao mudam). "
                         "Com ela, o experimento ganha o sufixo __s<semente>")
    ap.add_argument("--variant", default="codebook", choices=["codebook", "generic"],
                    help="'generic': o mestre reescreve o prompt sem a estrutura de codebook (ablation; sufixo __generic)")
    ap.add_argument("--eval-methods", default="all", choices=["all", "gepa", "baselines"],
                    help="o que o estagio eval roda: 'baselines' uma vez num experimento proprio e 'gepa' nos de cada "
                         "semente; depois 'assemble' junta os dois")
    ap.add_argument("--baselines-from", nargs="+", default=None,
                    help="estagio assemble: experimento(s) com os baselines, em ordem de preferencia por condicao "
                         "(ex.: o de rotulos humanos antes do da LLM 1, para o alvo human)")
    ap.add_argument("--floor-k", type=int, default=3, help="passadas do estagio floor (piso de ruido)")
    ap.add_argument("--floor-methods", nargs="+", default=["single_hedge", "GEPA"],
                    help="metodos do estagio floor; os sem prompt ainda (ex.: GEPA sem codebook) sao pulados")
    ap.add_argument("--noise-bench", default=None, help="benchmark do teste de ruido (padrao: o primeiro)")
    ap.add_argument("--noise-k", type=int, default=3, help="repeticoes do teste de ruido")
    ap.add_argument("--workers", type=int, default=None, help="chamadas simultaneas (sobrescreve o padrao do backend)")
    ap.add_argument("--force-eval", action="store_true", help="reavalia mesmo com summary_<bench>.csv existente")
    ap.add_argument("--no-preflight", action="store_true", help="pula o teste rapido de assessor e mestre")
    ap.add_argument("--dry-run", action="store_true", help="so carrega os dados e mostra o custo; nao chama LLM")
    return ap.parse_args(argv)


def _design_settings(args):
    """Tudo que, se mudar, torna dois runs incomparaveis. Fica em <experimento>/experiment_config.json."""
    return {"backend": args.backend,
            "modelos": {"vllm": C.VLLM_MODEL, "ollama": C.OLLAMA_MODELS, "openrouter": C.OR_MODELS}.get(args.backend),
            "master_effort": C.MASTER_EFFORT, "master_thinking_budget": C.MASTER_THINKING_BUDGET,
            "master_max_tokens": C.MASTER_MAX_TOKENS, "server_context": C.SERVER_CONTEXT,
            "seed": C.SEED, "R": C.R, "n_train_folds": C.N_TRAIN_FOLDS, "n_val_folds": C.N_VAL_FOLDS,
            "max_metric_calls": C.MAX_METRIC_CALLS, "coverage_floor": C.COVERAGE_FLOOR, "llm1_tag": args.llm1_tag, "target": args.target,
            "gepa_seed": C.GEPA_SEED, "variant": C.VARIANT}


def check_experiment_config(base, args):
    """Recusa misturar configuracoes no mesmo experimento (ex.: budget 4000 e depois 8000)."""
    import json
    path = f"{base}/experiment_config.json"; now = _design_settings(args)
    if os.path.exists(path):
        old = json.load(open(path))
        old.setdefault("target", "resampling")      # experimentos antigos nao tinham estas chaves
        old.setdefault("gepa_seed", old.get("seed")); old.setdefault("variant", "codebook")
        diff = {k: (old.get(k), now[k]) for k in now if old.get(k) != now[k]}
        if diff:
            raise SystemExit("este experimento foi criado com outra configuracao (antes -> agora):\n  "
                             + "\n  ".join(f"{k}: {a} -> {b}" for k, (a, b) in diff.items())
                             + "\nUse outro --experiment para nao misturar resultados.")
    else:      # atomico: dois processos do mesmo experimento (uma condicao cada) podem criar o arquivo juntos
        tmp = f"{path}.{os.getpid()}"
        json.dump(now, open(tmp, "w"), indent=1, ensure_ascii=False); os.replace(tmp, path)


def stage(name):
    print(f"\n{'=' * 70}\n[{dt.datetime.now():%H:%M:%S}] {name}\n{'=' * 70}", flush=True)


def preflight():
    """Uma chamada ao assessor e uma ao mestre, para falhar cedo (chave, modelo, timeout, content vazio)."""
    import gepa_search, llm
    llm.CONTEXT.update(key=None, phase="preflight", method=None)
    t = time.time()
    h, raw = llm.run_assessor("An English tweet was labelled for OFFENSIVE LANGUAGE. Judge how uncertain "
                              "a coder deciding this item's label would be.",
                              {"texts": ["lovely weather today"], "labels": [0]}, "blind", "HSBrexitOff")
    if h[0] is None:
        raise SystemExit(f"preflight: assessor nao devolveu hedge valido. Resposta: {raw[0][:300]!r}")
    print(f"  assessor ok ({time.time() - t:.1f}s) hedge={h[0]}")
    t = time.time()
    out = gepa_search.smoke_test_master()
    print(f"  mestre ok ({time.time() - t:.1f}s): {out[:100]!r}")


def main(argv=None):
    args = parse_args(argv)
    if args.gepa_seed is not None:
        C.GEPA_SEED = args.gepa_seed
    C.VARIANT = args.variant
    if not args.experiment:
        args.experiment = C.derive_experiment_name(args.llm1_tag, args.backend, args.target, args.gepa_seed, args.variant)
    unknown = [b for b in args.benchmarks if b not in BENCHMARKS]
    if unknown:
        raise SystemExit(f"benchmarks desconhecidos: {unknown}. Disponiveis: {list(BENCHMARKS)}")

    base = C.set_experiment(args.experiment)
    os.makedirs(f"{base}/logs", exist_ok=True)
    log = f"{base}/logs/run_{dt.datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}.log"   # pid: processos em paralelo no mesmo experimento
    sys.stdout, sys.stderr = Tee(sys.stdout, log), Tee(sys.stderr, log)
    print(f"log: {log}\nexperimento: {args.experiment}\nargs: {vars(args)}")

    C.TARGET_KIND = "human" if args.llm1_tag == C.HUMAN_TAG else "llm1"
    C.TARGET_SOURCE = args.target
    if args.conditions:
        C.CONDITIONS = list(args.conditions)
    run = list(args.benchmarks)
    t0 = time.time()

    import evaluation, gepa_search, paper, pipeline

    if args.dry_run:
        stage("dry-run: dados e custo (nenhuma chamada a LLM)")
        pipeline.estimate_cost(pipeline.load_corpora(run), llm1_given=bool(args.llm1_tag))
        return

    llm_stages = any(s in args.stages for s in ("gepa", "eval", "floor", "noise"))
    if llm_stages:                       # so o estagio paper nao precisa de servidor
        C.configure(args.backend)
        if args.workers:
            C.WORKERS = args.workers
    print(f"backend={args.backend} workers={C.WORKERS} conditions={C.CONDITIONS} stages={args.stages}")
    if not args.no_preflight and any(s in args.stages for s in ("gepa", "eval")):
        stage("preflight")
        preflight()

    frames = codebooks = None
    if any(s in args.stages for s in ("gepa", "eval", "floor")):
        stage("dados e LLM 1")
        data = pipeline.load_corpora(run)
        pipeline.estimate_cost(data, llm1_given=bool(args.llm1_tag))
        frames = pipeline.build_frames(data, llm1_tag=args.llm1_tag)

    if "gepa" in args.stages:
        check_experiment_config(base, args)
        stage("GEPA: um codebook por benchmark e condicao")
        codebooks = gepa_search.optimize_codebooks(frames, run, C.CONDITIONS)

    if "eval" in args.stages:
        stage("avaliacao no teste e no dev")
        codebooks = codebooks or paper.load_codebooks()
        missing = [f"{b}__{c}" for b in run for c in C.CONDITIONS if f"{b}__{c}" not in codebooks]
        if missing and args.eval_methods != "baselines":
            raise SystemExit(f"faltam codebooks para a avaliacao: {missing}. Rode o estagio 'gepa'.")
        for b in run:
            if os.path.exists(f"{C.RESDIR}/summary_{b}.csv") and not args.force_eval:
                print(f"{b}: summary_{b}.csv ja existe, pulando (use --force-eval para refazer)")
            else:
                evaluation.evaluate_test(frames, codebooks, [b], methods=args.eval_methods)
                evaluation.data_stats(frames, b)
                evaluation.paired_comparisons(b)
            # o dev serve para escolher a condicao; os baselines o guardam mesmo com uma condicao so, porque
            # entram por `assemble` em experimentos que tem as duas
            if len(C.CONDITIONS) < 2 and args.eval_methods != "baselines":
                continue
            if os.path.exists(f"{C.RESDIR}/dev_summary_{b}.csv") and not args.force_eval:
                print(f"{b}: dev_summary_{b}.csv ja existe, pulando")
            else:
                stage(f"avaliacao no dev (escolha da condicao): {b}")
                evaluation.evaluate_test(frames, codebooks, [b], split="dev", methods=args.eval_methods)
            if len(C.CONDITIONS) > 1:
                evaluation.select_condition(b)
                evaluation.select_condition(b, by="g")

    if "assemble" in args.stages:
        stage("baselines avaliados uma vez + GEPA deste experimento")
        if not args.baselines_from:
            raise SystemExit("o estagio assemble precisa de --baselines-from")
        for b in run:
            evaluation.assemble(b, [str(C.OUTDIR / e / "results") for e in args.baselines_from])

    if "floor" in args.stages:
        stage("piso de ruido: mesma avaliacao repetida no teste")
        codebooks = codebooks or paper.load_codebooks()
        for b in run:
            print(evaluation.floor_test(frames, codebooks, b, C.CONDITIONS, args.floor_methods, args.floor_k).to_string())

    if "paper" in args.stages:
        stage("tabelas .tex (todos os benchmarks com resultado no experimento)")
        on_disk = paper.benchmarks_on_disk()
        extra = [b for b in on_disk if not os.path.exists(f"{C.RESDIR}/data_{b}.csv") and not (frames and b in frames)]
        if extra and args.llm1_tag:      # estatisticas de dados que faltam (experimentos antigos)
            f2 = pipeline.build_frames(pipeline.load_corpora(extra), llm1_tag=args.llm1_tag)
            frames = {**(frames or {}), **f2}
        paper.write_all(frames)

    if "noise" in args.stages:
        stage("teste de ruido do assessor")
        _, summary = evaluation.noise_test(args.noise_bench or run[0], k=args.noise_k)
        print(summary.to_string())

    print(f"\nconcluido em {(time.time() - t0) / 60:.1f} min. Saidas em {base}")


if __name__ == "__main__":
    main()
