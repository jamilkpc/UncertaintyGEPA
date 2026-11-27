# runs_spark — resultados finais (3 sementes), DGX Sparks, 24–27/11/2026

Export de `paper_materials/runs_spark/` sem o texto dos itens nem as respostas brutas do assessor
(`scripts/export_results.py`). Substituem `runs_finais/` como resultados do artigo.

**Desenho comum:** LLM1 = gpt-5.6-luna (anotações pré-computadas); LLM2 (assessor, sem thinking) e LLM3 (mestre,
thinking até 8000 tokens) = Qwen3.5-9B fp8 no vLLM 0.31 (nv26.10); GEPA 0.1.4, 60 avaliações por busca, 6 folds
de treino e 2 de dev, piso de cobertura 0.9; folds e bootstrap com semente 42. A semente do GEPA varia.

| Pasta | O que é |
|---|---|
| `baselines/llm1` | baselines de prompt fixo (single_hedge, pros_cons, reclassify, topk_wrong) com o alvo da LLM1, blind e labelled, teste e dev, + piso de ruído do single_hedge. Rodados uma vez e juntados a cada semente (estágio `assemble`). |
| `baselines/human` | os mesmos baselines com o alvo humano (rótulo = consenso, g = u), só labelled. |
| `sampling/s4X` | **método principal**: g = variância das 20 reamostras da LLM1. Em s42, também o piso de ruído do codebook. |
| `logprob/s4X` | ablation de alvo: g = variância de log-probabilidade da LLM1. |
| `human/s4X` | referência supervisionada: g = discordância humana. |
| `ablation_free_form/s42` | o mesmo GEPA pedindo instruções de forma livre em vez de um codebook (`--variant generic`); só blind, HSBrexit e ConvAbuse. Comparar com `sampling/s42`, blind. |

Em cada experimento: `metrics/` (summary, per_item sem texto, paired, data, floor, dev_*, selected_* pela
escolha da condição com ρ(h,u) do dev e selected_by_g_* com ρ(h,g) do dev), `tables/` (os `.tex`),
`codebooks/` (prompts vencedores), `master_calls.jsonl` e `assessor_calls.jsonl` (custo; o `ts` só tem a hora)
e `experiment_config.json`. Os experimentos com GEPA já trazem os baselines juntados.

152/152 jobs concluídos, sem falhas, em 7 Sparks; os jobs de um experimento rodaram em várias Sparks e foram
juntados com `scripts/spark/merge_shards.py`.
