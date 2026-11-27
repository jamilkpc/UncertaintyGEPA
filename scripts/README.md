# scripts/

Pipeline em módulos, mais um notebook (`run.ipynb`) para olhar resultados e um runner de linha de comando
(`run_pipeline.py`) para execuções longas.

## Rodar numa máquina com GPU

### 1. Servidor vLLM (fp8 dinâmico, em `tmux`)
```bash
python3 -m venv ~/venv-vllm && source ~/venv-vllm/bin/activate
pip install -U vllm
tmux new -s vllm
VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve Qwen/Qwen3.5-9B --host 127.0.0.1 --port 8000 \
  --quantization fp8 --max-model-len 16384 --language-model-only \
  --reasoning-parser qwen3 --gpu-memory-utilization 0.65 --max-num-seqs 32 --seed 42
```
- `--host 127.0.0.1`: o vLLM escuta em todas as interfaces por padrão. Anote `vllm --version`.
- `VLLM_USE_FLASHINFER_SAMPLER=0`: evita a compilação do sampler do FlashInfer, que pode falhar quando o
  `nvcc` do sistema é antigo. Se o seu CUDA toolkit for recente, pode omitir.
- `--gpu-memory-utilization`: fração da memória da GPU reservada ao servidor. Reduza se a GPU for
  compartilhada; com a GPU livre, pode subir.

### 2. Projeto (outro venv, ou o mesmo)
```bash
# da sua máquina local, copiando também os dados da LLM 1 (não estão no git):
rsync -av --exclude .git --exclude paper_materials --exclude __pycache__ --exclude '*.ipynb' \
  ./ user@gpu-host:~/UncertaintyGEPA/
rsync -av paper_materials/inputs/ user@gpu-host:~/UncertaintyGEPA/paper_materials/inputs/

# no servidor:
cd ~/UncertaintyGEPA && python3 -m venv ~/venv-gepa && source ~/venv-gepa/bin/activate
pip install -r scripts/requirements.txt
```
O `rsync` tem de rodar na máquina de origem, não no servidor.

### 3. Rodar (em outro `tmux`)
```bash
tmux new -s gepa
python scripts/run_pipeline.py --dry-run --experiment myrun --llm1-tag mytag --benchmarks ConvAbuse
python -u scripts/run_pipeline.py --experiment myrun --llm1-tag mytag \
    --benchmarks ConvAbuse --backend vllm
```
Sair do tmux sem matar: `Ctrl-b d`. Voltar: `tmux attach -t gepa`.

- Retomável: codebooks (`work/codebook_*.txt`, estado em `work/gepa_runs/`) e `results/summary_<bench>.csv`
  ficam em disco, e uma nova execução pula o que existe (`--force-eval` refaz a avaliação).
- Estágios: `--stages gepa eval paper floor noise`. Só uma condição: `--conditions blind`.
- Log: `paper_materials/<experiment>/logs/run_*.log`.

### Experimentos: nomes, benchmarks e comparação
Um **experimento** é uma configuração (LLM 1, modelos, ajustes do mestre), e não um benchmark. Sem `--experiment`, o
nome sai da configuração: `<llm1>__<modelo>__<raciocínio>`, ex.: `gpt56luna__qwen3.5-9b__think8k`. Todos os
benchmarks rodados com a mesma configuração ficam na mesma pasta, cada um com seus próprios arquivos
(`summary_<bench>.csv`, `per_item_<bench>.csv`, `data_<bench>.csv`, `paired_<bench>.csv`, `codebook_<bench>__*.txt`).
Rodar um benchmark novo **acrescenta** os arquivos dele e não mexe nos outros. O estágio `paper` reconstrói os
`.tex` sempre a partir de **todos** os benchmarks que têm resultado no experimento, então as tabelas só crescem.
Outra configuração (ex.: outro orçamento de raciocínio) vira outra pasta, e a trava recusa misturar.

```bash
bash scripts/sh/run_think8k.sh ArMIS HSBrexit        # mestre com 8000 tokens de raciocínio, no vLLM já em pé
python scripts/compare_experiments.py EXP_A EXP_B # lado a lado, em paper_materials/comparison/
```
Tabelas geradas em `<experimento>/paper/`: `tab_data`, `tab_main` (rho(h,u) com intervalos, painéis com e sem
rótulo), `tab_paired` (diferenças pareadas com intervalo), `tab_paired_methods`, `tab_ablation`, `tab_stability`,
`tab_floor` (se o estágio `floor` rodou), `codebooks` e `macros`. `--stages paper` não precisa de servidor.

### Versão "humano": anotadores humanos no lugar da LLM 1
`--llm1-tag human` troca a LLM 1 pelos anotadores humanos e mantém o resto do pipeline: o **rótulo** passa a ser o consenso
humano e o **alvo de instabilidade** `g_m` passa a ser o desacordo humano `u_m` do item. Não há arquivo de LLM 1 nem
chamada a ela. Roda só a condição **blind** por padrão. O experimento sai em `paper_materials/human__<modelo>__think8k/`,
separado dos outros pelo nome, e a trava de configuração impede misturar.

**É uma variante supervisionada, não uma réplica:** o alvo de treino é a mesma quantidade que se mede no teste, então
`rho_g == rho_u` no `summary`, a coluna "hedge − g_m" da `tab_paired` fica vazia, e a regra "nada humano entra na busca"
não vale. O teste continua sendo um split à parte (o GEPA só vê o treino e o dev).

```bash
bash scripts/sh/run_human_all.sh                    # os 5 benchmarks, só blind, do menor para o maior, em sequência (espera outros runs)
CONDITIONS="blind labelled" bash scripts/sh/run_human_all.sh   # inclui a labelled
bash scripts/sh/run_human_all.sh ArMIS ConvAbuse    # só estes, nesta ordem
NOWAIT=1 bash scripts/sh/run_human_all.sh ...       # não espera
python scripts/compare_experiments.py gpt56luna__qwen3.5-9b__think8k human__qwen3.5-9b__think8k
```

### Ablation de custo: alvo = variância dos logprobs (`--target logprob`)
O alvo de instabilidade `g_m` passa a ser a `logprob_var` da LLM 1, a variância do rótulo sob as probabilidades por opção,
que sai da **mesma chamada** que dá o rótulo (1 chamada por item, contra 21 do reamostrado). O rótulo da LLM 1 e o resto do
pipeline são os mesmos. É outro experimento (`gpt56luna-logprob__<modelo>__think8k`), separado pelo nome e pela trava.
Cuidado ao interpretar: as probabilidades vêm truncadas no top-20 da API, então um zero pode ser "abaixo do corte" e não
"confiança total" (`logprob_status` = `ok_partial_label_support`).

```bash
bash scripts/sh/run_logprob_all.sh                  # os 5 benchmarks, só blind, em sequência (espera a fila da LLM 1)
NOWAIT=1 bash scripts/sh/run_logprob_all.sh ArMIS   # sem esperar
python scripts/compare_experiments.py gpt56luna__qwen3.5-9b__think8k gpt56luna-logprob__qwen3.5-9b__think8k
```

### Ajustes do mestre e experimentos separados
O mestre (LLM 3) raciocina por padrão. Variáveis de ambiente (valem no vLLM; o servidor precisa de `--reasoning-config`):

| Variável | Efeito |
|---|---|
| `MASTER_THINKING_BUDGET` | tokens de raciocínio por chamada (ex.: 4000, 8000) |
| `MASTER_MAX_TOKENS` | teto total da resposta; reduzido sozinho para caber no contexto do servidor (`SERVER_CONTEXT`, padrão 16384) |
| `MASTER_EFFORT=none` | desliga o raciocínio do mestre |

Cada chamada do mestre é registrada em `<experimento>/work/master_calls.jsonl` (tokens, tempo, se o orçamento
foi atingido, se caiu para o modo sem raciocínio). Cada experimento guarda suas configurações em
`experiment_config.json` e **recusa rodar** com configurações diferentes: para testar outro orçamento, use outro
`--experiment`.

### 3b. Piso de ruído do assessor
Mede quanto o hedge varia entre execuções idênticas (mesmo prompt, mesmo item, temperatura 0). Não precisa
de GEPA nem de codebooks: usa o prompt semente. Pode rodar em outra janela do tmux enquanto o run principal
anda (~11 min; `--workers 8` para disputar menos o servidor):
```bash
python -u scripts/run_pipeline.py --experiment myrun --llm1-tag mytag \
    --benchmarks ConvAbuse --conditions blind --stages floor \
    --floor-methods single_hedge --floor-k 3 --workers 8
```
Saídas: `results/floor_<bench>_<cond>_<método>.csv` (hedge de cada passada) e
`results/floor_summary_<bench>.csv` (itens que mudam, maior diferença de ρ entre passadas e o intervalo
bootstrap dela). O `.tex` (`tab_floor.tex`) sai com `--stages paper`, que **precisa do summary da
avaliação**, então rode-o depois do run principal. Para o codebook otimizado: `--floor-methods GEPA`.
Um run que já estava em andamento carregou o `paper.py` antigo e não gera `tab_floor.tex`; depois que
terminar, rode `--stages paper` de novo.

### 4. Trazer os resultados de volta
```bash
rsync -av user@gpu-host:~/UncertaintyGEPA/paper_materials/myrun/ paper_materials/myrun/
```
e abra `scripts/run.ipynb`.

## Runs finais nas DGX Sparks (dstack, 3 sementes)
Cada Spark sobe um vLLM e roda uma fila de jobs (`scripts/spark/queue_runner.py`) com 5 processos.
- **Sementes:** `--gepa-seed` muda só a busca do GEPA e a amostragem do mestre; folds, dev e teste ficam fixos.
  O experimento ganha o sufixo `__s<semente>`.
- **Baselines uma vez:** prompts fixos a temperatura 0 não dependem da semente nem do alvo. Rodam em
  `baselines__gpt56luna__spark` e `baselines__human__spark` (rótulos humanos no labelled) com
  `--eval-methods baselines`; os experimentos de cada semente avaliam só o GEPA (`--eval-methods gepa`).
  O estágio `assemble` junta os dois e refaz summary, pareados e escolha da condição (pelo u e pelo g do dev).
- **Ablation `--variant generic`:** o mesmo GEPA sem pedir estrutura de codebook (sufixo `__generic`).
- **Custo:** além de `master_calls.jsonl`, `work/assessor_calls.jsonl` guarda chamadas, tokens e tempo do
  assessor por fase (gepa, eval_test, eval_dev, floor).

```bash
python scripts/spark/make_jobs.py                  # jobs.json: 4 shards, em ordem de prioridade
python scripts/spark/rebalance.py --new 3 --logs D # Sparks novas no meio: redistribui o que nao comecou
python scripts/spark/stage.py /tmp/gepa-stage      # código + entradas enxutas (o dstack respeita o .gitignore)
cd /tmp/gepa-stage && for k in 0 1 2 3; do SHARD=$k dstack apply -f gepa-final.dstack.yml -n gepa-final-$k -y -d; done
```
Saídas em `/out` (volume da própria Spark). Antes de parar os runs, copie e junte (os jobs de um experimento
ficam espalhados por várias Sparks, e os `.jsonl` de chamadas existem em todas):
```bash
SSH_CONFIG=~/ssh_sparks.conf bash scripts/spark/pull_results.sh 0:<host0> 1:<host1> ...   # um pacote por shard
python scripts/spark/merge_shards.py paper_materials/spark_shards paper_materials/spark_shards/_merged
```
Os runs de 24–27/11/2026 estão organizados em `paper_materials/runs_spark/` (ver o README de lá):
`baselines/{llm1,human}`, `{sampling,logprob,human}/s{42,43,44}` e `ablation_free_form/s42`. Depois,
localmente, para cada experimento (o mesmo ambiente dos runs, para o `experiment_config.json` bater):
```bash
BACKEND=vllm MASTER_THINKING_BUDGET=8000 MASTER_MAX_TOKENS=12000 SERVER_CONTEXT=16384 python scripts/run_pipeline.py \
  --backend vllm --no-preflight --experiment runs_spark/sampling/s42 --llm1-tag gpt56luna --gepa-seed 42 \
  --benchmarks HSBrexit ArMIS ConvAbuse MDAgreement AmbiStory --stages assemble paper \
  --baselines-from runs_spark/baselines/llm1
# logprob: + --target logprob; human: --llm1-tag human --baselines-from runs_spark/baselines/human runs_spark/baselines/llm1
python scripts/export_results.py runs_spark/sampling/s42 ...      # -> experiments/runs_spark/ (sem texto)
```

## Layout
```
paper_materials/
  inputs/llm1/llm1_<tag>_<benchmark>.csv      entrada: rótulo + 20 reamostragens por item
  <experiment>/work/       codebook_<bench>__<cond>.txt, trajectory_*.json, gepa_runs/
  <experiment>/results/    summary_<bench>.csv, per_item_<bench>.csv, data_<bench>.csv, paired_<bench>.csv, floor_*.csv
  <experiment>/paper/      tab_*.tex, macros.tex, codebooks.tex, results_skeleton.tex
  <experiment>/logs/
```
