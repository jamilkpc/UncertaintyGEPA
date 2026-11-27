"""Avaliacao no teste (todos os metodos) e o teste de ruido do assessor a temperatura 0."""
import collections
import glob
import os

import numpy as np
import pandas as pd

import config as C
import metrics as M
from benchmarks import BENCHMARKS
from llm import assess_blind_meta, run_assessor
from prompts import baselines, seed_codebook


def _methods(bench, cond, codebooks, which):
    """Prompts avaliados: "all" (baselines + GEPA), "baselines" ou "gepa". Os baselines nao dependem da semente
    da busca nem do alvo, entao podem rodar uma vez num experimento so deles e entrar nos outros por `assemble`."""
    meths = dict(baselines(bench, cond)) if which in ("all", "baselines") else {}
    if which in ("all", "gepa"):
        meths["GEPA"] = codebooks[f"{bench}__{cond}"]
    return meths


def summarize(per_item, split="test"):
    """Uma linha por (benchmark, condicao, metodo) a partir dos hedges por item: rho com u e com g, intervalo
    bootstrap, teto da escala, cobertura e distribuicao dos niveis. Usada na avaliacao e por `assemble`."""
    rows = []
    for b, pb in per_item.groupby("benchmark", sort=False):
        items = pb.drop_duplicates("item_id")
        K_u, ceil_u = M.rho_max_discrete(items.u_m.tolist()); _, ceil_g = M.rho_max_discrete(items.g_m.tolist())
        for (cond, name), g in pb.groupby(["condition", "method"], sort=False):
            h = [C.HEDGE_TO_ORD.get(x) if isinstance(x, str) else None for x in g.hedge]
            um, gm = g.u_m.tolist(), g.g_m.tolist()
            ru = M.spearman(h, um); rg = M.spearman(h, gm)
            lo, hi = M.spearman_ci(h, um)
            dist = collections.Counter(x for x in h if x is not None)
            rows.append({
                "benchmark": b, "condition": cond, "method": name,
                "rho_u": ru, "ci_lo": lo, "ci_hi": hi, "ceil_u": ceil_u, "pct_ceil": ru / ceil_u,
                "rho_g": rg, "ceil_g": ceil_g, "coverage": M.coverage(h),
                "levels_used": len(dist), "modal_share": (max(dist.values()) / sum(dist.values())
                                                          if dist else float("nan")),
                "n_test": len(g), "K_u": K_u})
            print(f"{split:4} {b:14} {cond:9} {name:14} rho_u={ru:+.3f} [{lo:+.2f},{hi:+.2f}]  "
                  f"rho_g={rg:+.3f}  niveis={len(dist)}  cov={M.coverage(h):.0%}")
    return pd.DataFrame(rows)


def evaluate_test(frames, codebooks, run=None, split="test", methods="all"):
    """Roda os metodos (`methods`: "all", "baselines" ou "gepa") no split `split` de cada benchmark e condicao.
    Grava `results/summary_<bench>.csv` e `results/per_item_<bench>.csv` (um par por benchmark, para
    rodar outro benchmark depois nao sobrescrever este) e devolve (summary, per_item) do que rodou.
    Com split="dev" os arquivos ganham o prefixo `dev_`; servem para escolher a condicao (select_condition)."""
    import llm
    pre = "" if split == "test" else f"{split}_"
    summaries, per_item = [], []
    for b in (run or list(frames)):
        f = frames[b]; test = M.test_fold_with_human(f[f.split_orig == split])
        parts = []
        for cond in C.CONDITIONS:
            for name, prompt in _methods(b, cond, codebooks, methods).items():
                llm.CONTEXT.update(key=f"{b}__{cond}", phase=f"eval_{split}", method=name)
                h, raw = run_assessor(prompt, test, cond, b)
                parts.append(pd.DataFrame({
                    "benchmark": b, "condition": cond, "method": name,
                    "item_id": test["ids"], "text": test["texts"],
                    "llm1_label": test["labels"], "consensus": test["consensus"],
                    "g_m": test["gm"], "u_m": test["um"],
                    "hedge": [C.HEDGES[x] if isinstance(x, int) else None for x in h], "raw": raw}))
        pi = pd.concat(parts); summ = summarize(pi, split)
        summ.to_csv(f"{C.RESDIR}/{pre}summary_{b}.csv", index=False)
        pi.to_csv(f"{C.RESDIR}/{pre}per_item_{b}.csv", index=False)
        summaries.append(summ); per_item.append(pi)
    return pd.concat(summaries), pd.concat(per_item)


def select_condition(bench, by="u"):
    """A condicao (labelled ou blind) tratada como hiperparametro: para cada metodo, escolhe a que tem o maior
    rho no dev e reporta o teste dessa condicao. by="u": rho(h, u), o desacordo humano do dev (grava
    selected_<bench>.csv); by="g": rho(h, g), o alvo da LLM 1, sem nenhum dado humano na escolha (grava
    selected_by_g_<bench>.csv). O teste continua intocado nos dois casos."""
    col = f"rho_{by}"
    dev = pd.read_csv(f"{C.RESDIR}/dev_summary_{bench}.csv")
    test = pd.read_csv(f"{C.RESDIR}/summary_{bench}.csv").set_index(["condition", "method"])
    rows = []
    for m, g in dev.groupby("method", sort=False):
        best = g.loc[g[col].idxmax()]; t = test.loc[(best.condition, m)]
        rows.append({"benchmark": bench, "method": m, "condition": best.condition,
                     **{f"dev_{col}_{c}": float(g[g.condition == c][col].iloc[0]) if (g.condition == c).any()
                        else float("nan") for c in ("labelled", "blind")},
                     "rho_u": t.rho_u, "ci_lo": t.ci_lo, "ci_hi": t.ci_hi, "rho_g": t.rho_g,
                     "levels_used": t.levels_used, "modal_share": t.modal_share, "n_test": t.n_test})
    out = pd.DataFrame(rows)
    out.to_csv(f"{C.RESDIR}/selected_{bench}.csv" if by == "u" else f"{C.RESDIR}/selected_by_g_{bench}.csv", index=False)
    print(f"escolha da condicao por {col} no dev:")
    print(out[["method", "condition", f"dev_{col}_labelled", f"dev_{col}_blind", "rho_u"]].round(3).to_string(index=False))
    return out


def assemble(bench, baseline_resdirs):
    """Junta aos hedges do GEPA deste experimento os hedges dos baselines, avaliados uma vez em outro experimento
    (`baseline_resdirs`: pastas results/ em ordem de preferencia; para cada condicao vale a primeira que a tiver).
    Os baselines ficam identicos em todas as sementes e alvos, e o ruido do servidor sai das comparacoes.
    Refaz summary, comparacoes pareadas e escolha da condicao. Idempotente: descarta baselines ja juntados."""
    rt = dict(float_precision="round_trip")
    for pre in ("", "dev_"):
        own_path = f"{C.RESDIR}/{pre}per_item_{bench}.csv"
        if not os.path.exists(own_path):
            continue
        own = pd.read_csv(own_path, **rt); own = own[own.method == "GEPA"]
        ref = own.drop_duplicates("item_id").set_index("item_id")
        parts = []
        for cond in C.CONDITIONS:
            src = next((d for d in baseline_resdirs if os.path.exists(f"{d}/{pre}per_item_{bench}.csv")
                        and (pd.read_csv(f"{d}/{pre}per_item_{bench}.csv", usecols=["condition"]).condition == cond).any()),
                       None)
            if src is None:
                raise SystemExit(f"{bench} {pre or 'test_'}{cond}: nenhum experimento de baselines tem essa condicao")
            base = pd.read_csv(f"{src}/{pre}per_item_{bench}.csv", **rt)
            base = base[(base.condition == cond) & (base.method != "GEPA")]
            if set(base.item_id) != set(ref.index):
                raise SystemExit(f"{bench} {cond}: itens dos baselines ({src}) diferentes dos deste experimento")
            if cond == "labelled":     # o rotulo mostrado ao assessor tem de ser o mesmo do GEPA
                bad = (base.set_index("item_id").llm1_label != ref.llm1_label.reindex(base.item_id).values).sum()
                if bad:
                    raise SystemExit(f"{bench} labelled: {bad} rotulos diferentes entre os baselines ({src}) e o GEPA")
            for c in ("g_m", "u_m", "llm1_label", "consensus"):     # o alvo g muda com o experimento
                base[c] = base.item_id.map(ref[c]).values
            print(f"{bench} {pre or 'test_'}{cond}: baselines de {os.path.dirname(src)}")
            parts += [base, own[own.condition == cond]]
        pi = pd.concat(parts)
        pi.to_csv(own_path, index=False)
        summarize(pi, pre.rstrip("_") or "test").to_csv(f"{C.RESDIR}/{pre}summary_{bench}.csv", index=False)
    paired_comparisons(bench)
    if os.path.exists(f"{C.RESDIR}/dev_summary_{bench}.csv") and len(C.CONDITIONS) > 1:
        select_condition(bench, by="u"); select_condition(bench, by="g")


def noise_test(bench="HSBrexitOff", k=3, provider="keep"):
    """Repete `k` vezes o mesmo prompt (condicao blind, itens de teste de `bench`) e mede quanto o
    hedge muda entre execucoes. Nao usa o LLM 1: o assessor so le o texto e u_m vem do loader.

    provider: "keep" usa C.OR_PROVIDER["assessor"]; None deixa o roteador escolher; ou um nome.
    Devolve (runs, summary): os hedges de cada execucao e um resumo da estabilidade."""
    d = BENCHMARKS[bench]["loader"]().reset_index(drop=True)
    d = d[d.split_orig == "test"].reset_index(drop=True)
    texts, um = d.text.tolist(), d.u_m.tolist()
    prompt = seed_codebook(bench, "blind")
    print(f"{bench}: {len(d)} itens de teste, {k} repeticoes")

    saved = C.OR_PROVIDER["assessor"]
    if provider != "keep": C.OR_PROVIDER["assessor"] = provider
    if C.BACKEND == "openrouter":
        print("provedor fixado:", C.OR_PROVIDER["assessor"])
    runs, provs_all = [], []
    try:
        for i in range(k):
            res = assess_blind_meta(prompt, texts)
            hs, provs = [h for h, _ in res], [p for _, p in res]
            runs.append(hs); provs_all.append(provs)
            print(f"run {i}: rho_u={M.spearman(hs, um):+.3f}  cobertura={M.coverage(hs):.0%}  "
                  f"provedores={dict(collections.Counter(provs))}")
    finally:
        C.OR_PROVIDER["assessor"] = saved

    pd.DataFrame({"item_id": d.item_id, "text": texts,
                  **{f"hedge_{i}": r for i, r in enumerate(runs)},
                  **{f"provider_{i}": p for i, p in enumerate(provs_all)}}
                 ).to_csv(f"{C.RESDIR}/noise_{bench}_blind.csv", index=False)

    A = np.array([[np.nan if h is None else h for h in r] for r in runs])        # K x n
    ok = ~np.isnan(A).any(axis=0)                                               # validos em todas
    rho = np.array([M.spearman(r, um) for r in runs])
    pair = [np.mean(A[i, ok] == A[j, ok]) for i in range(len(A)) for j in range(i + 1, len(A))]
    diff = [abs(rho[i] - rho[j]) for i in range(len(rho)) for j in range(i + 1, len(rho))]
    summary = pd.Series({
        "n_items_validos": int(ok.sum()),
        "itens_que_mudam": float(np.mean([len(set(c)) > 1 for c in A[:, ok].T])),
        "concordancia_par_a_par": float(np.mean(pair)),
        "rho_u_media": rho.mean(), "rho_u_dp": rho.std(ddof=1) if len(rho) > 1 else float("nan"),
        "rho_u_amplitude": rho.max() - rho.min(),
        "max_dif_par_a_par": max(diff) if diff else float("nan")})
    return runs, summary


# ---- piso de ruido do assessor nos prompts que entram nas tabelas ---------------------------
def _floor_path(bench, cond, method):
    return f"{C.RESDIR}/floor_{bench}_{cond}_{method}.csv"


def floor_test(frames, codebooks, bench, conditions=None, methods=("single_hedge", "GEPA"), k=3):
    """Repete `k` vezes, no split de teste, a avaliacao de cada (condicao, metodo): as mesmas chamadas
    ao assessor, temperatura 0, para medir quanto o hedge varia entre execucoes identicas. Os metodos
    cujo prompt ainda nao existe (ex.: GEPA antes do codebook) sao pulados. Um CSV por
    (benchmark, condicao, metodo) com o hedge de cada passada; refazer so recalcula o que falta."""
    f = frames[bench]; test = M.test_fold_with_human(f[f.split_orig == "test"])
    for cond in (conditions or C.CONDITIONS):
        prompts = dict(baselines(bench, cond))
        if f"{bench}__{cond}" in codebooks:
            prompts["GEPA"] = codebooks[f"{bench}__{cond}"]
        for name in methods:
            if name not in prompts:
                print(f"{bench} {cond} {name}: sem prompt ainda, pulando"); continue
            path = _floor_path(bench, cond, name)
            if os.path.exists(path) and sum(c.startswith("hedge_") for c in pd.read_csv(path, nrows=1).columns) >= k:
                print(f"{bench} {cond} {name}: {k} passadas ja em {os.path.basename(path)}, pulando"); continue
            out = {"item_id": test["ids"], "u_m": test["um"]}
            import llm
            llm.CONTEXT.update(key=f"{bench}__{cond}", phase="floor", method=name)
            for i in range(k):
                h, _ = run_assessor(prompts[name], test, cond, bench)
                out[f"hedge_{i}"] = h
                print(f"{bench:12} {cond:9} {name:13} passada {i}: rho_u={M.spearman(h, test['um']):+.3f} cov={M.coverage(h):.0%}")
            pd.DataFrame(out).to_csv(path, index=False)
    return floor_summary(bench)


def floor_summary(bench):
    """Resumo de todos os floor_<bench>_*.csv em disco: ρ por passada, itens que mudam e a diferenca
    entre passadas identicas com intervalo bootstrap (4000 reamostragens e semente fixa, como no paper)."""
    rows = []
    for path in sorted(glob.glob(f"{C.RESDIR}/floor_{bench}_*_*.csv")):
        _, _, cond, method = os.path.basename(path)[:-4].split("_", 3)
        d = pd.read_csv(path, float_precision="round_trip"); cols = [c for c in d.columns if c.startswith("hedge_")]
        H = [[None if pd.isna(x) else int(x) for x in d[c]] for c in cols]
        um = d.u_m.tolist(); rho = np.array([M.spearman(h, um) for h in H])
        A = np.array([[np.nan if x is None else x for x in h] for h in H]); ok = ~np.isnan(A).any(axis=0)
        flips = float(np.mean([len(set(c)) > 1 for c in A[:, ok].T]))
        rng = np.random.default_rng(C.SEED); hh = [np.array(h, dtype=float) for h in H]; uu = np.array(um)
        best = (0.0, (float("nan"), float("nan")))
        for i in range(len(H)):
            for j in range(i + 1, len(H)):
                delta = rho[i] - rho[j]
                ok2 = ~np.isnan(hh[i]) & ~np.isnan(hh[j]); n = int(ok2.sum()); idx = np.arange(len(uu))[ok2]
                B = []
                for _ in range(4000):
                    r = rng.choice(idx, n)
                    B.append(M.spearman(hh[i][r], uu[r]) - M.spearman(hh[j][r], uu[r]))
                if abs(delta) >= abs(best[0]):
                    best = (delta, tuple(np.percentile(B, [2.5, 97.5])))
        rows.append({"benchmark": bench, "condition": cond, "method": method, "k": len(H), "n_items": int(ok.sum()),
                     "rho_mean": rho.mean(), "rho_sd": rho.std(ddof=1) if len(rho) > 1 else float("nan"),
                     "rho_range": rho.max() - rho.min(), "items_flip": flips,
                     "max_abs_diff": abs(best[0]), "diff_ci_lo": best[1][0], "diff_ci_hi": best[1][1]})
    out = pd.DataFrame(rows)
    if len(out): out.to_csv(f"{C.RESDIR}/floor_summary_{bench}.csv", index=False)
    return out


# ---- estatisticas do benchmark e comparacoes pareadas (lidas depois pelo estagio paper) --------
def data_stats(frames, bench):
    """Resumo do benchmark como o pipeline o viu; fica em results/data_<bench>.csv para o estagio
    paper nao precisar recarregar os dados."""
    f = frames[bench]; K, _ = M.rho_max_discrete(f.u_m)
    row = {"benchmark": bench, "items": len(f), "ann_min": int(f.n_ann.min()), "ann_max": int(f.n_ann.max()),
           "pct_um0": float((f.u_m == 0).mean() * 100), "K_u": int(K), "pct_gm0": float((f.g_m == 0).mean() * 100),
           "rho_gu": M.spearman(f.g_m, f.u_m), "acc_llm1": float((f.llm1_label == f.consensus).mean()),
           "acc_majority": float(f.consensus.value_counts(normalize=True).max()),
           "n_train": int((f.split_orig == "train").sum()), "n_dev": int((f.split_orig == "dev").sum()),
           "n_test": int((f.split_orig == "test").sum())}
    pd.DataFrame([row]).to_csv(f"{C.RESDIR}/data_{bench}.csv", index=False)
    return row


def _rho(h, u):
    ok = ~(np.isnan(h) | np.isnan(u))
    if ok.sum() < 3 or len(set(h[ok])) < 2 or len(set(u[ok])) < 2:
        return 0.0
    r = M.spearman(list(h[ok]), list(u[ok])); return r


def _paired(a, b, u, n_boot, rng):
    """rho(a,u) - rho(b,u) nos itens validos de ambos, com intervalo bootstrap percentil sobre os itens."""
    ok = ~(np.isnan(a) | np.isnan(b) | np.isnan(u)); a, b, u = a[ok], b[ok], u[ok]; n = len(u)
    delta = _rho(a, u) - _rho(b, u)
    B = []
    for _ in range(n_boot):
        ix = rng.integers(0, n, n); B.append(_rho(a[ix], u[ix]) - _rho(b[ix], u[ix]))
    lo, hi = np.percentile(B, [2.5, 97.5])
    return delta, float(lo), float(hi)


def paired_comparisons(bench, n_boot=4000):
    """Lê results/per_item_<bench>.csv e grava results/paired_<bench>.csv com diferencas pareadas de
    rho(h, u) e seus intervalos (bootstrap sobre itens, semente fixa):
      method_vs_seed: cada metodo contra o single_hedge, por condicao;
      label_effect:   o mesmo metodo com rotulo menos sem rotulo;
      hedge_vs_g:     rho(h,u) menos rho(g,u), o hedge contra o proprio alvo de treino, para o GEPA."""
    # round_trip: o leitor padrao arredonda floats quase iguais (u_m do AmbiStory) e muda os empates
    d = pd.read_csv(f"{C.RESDIR}/per_item_{bench}.csv", float_precision="round_trip"); d["h"] = d.hedge.map(C.HEDGE_TO_ORD)
    items = sorted(d.item_id.unique()); ix = {k: i for i, k in enumerate(items)}
    base = d.drop_duplicates("item_id").set_index("item_id").loc[items]
    u = base.u_m.to_numpy(float); g = base.g_m.to_numpy(float)
    H = {}
    for (c, m), grp in d.groupby(["condition", "method"]):
        v = np.full(len(items), np.nan); v[[ix[k] for k in grp.item_id]] = grp.h.to_numpy(float); H[(c, m)] = v
    rng = np.random.default_rng(C.SEED); rows = []
    def add(kind, cond, method, a, b, A, B_, U=u):
        dl, lo, hi = _paired(A, B_, U, n_boot, rng)
        rows.append({"benchmark": bench, "kind": kind, "condition": cond, "method": method, "a": a, "b": b,
                     "delta": dl, "ci_lo": lo, "ci_hi": hi, "n": int((~(np.isnan(A) | np.isnan(B_))).sum())})
    for (c, m), v in H.items():
        if m != "single_hedge" and (c, "single_hedge") in H:
            add("method_vs_seed", c, m, f"{m}", "single_hedge", v, H[(c, "single_hedge")])
    for m in sorted({m for (_, m) in H}):
        if ("labelled", m) in H and ("blind", m) in H:
            add("label_effect", "both", m, f"{m} labelled", f"{m} blind", H[("labelled", m)], H[("blind", m)])
    for c in ("blind", "labelled"):
        if (c, "GEPA") in H and not np.allclose(g, u, equal_nan=True):     # versao humana: g == u, comparacao vazia
            add("hedge_vs_g", c, "GEPA", "hedge", "g_m", H[(c, "GEPA")], g)
    out = pd.DataFrame(rows); out.to_csv(f"{C.RESDIR}/paired_{bench}.csv", index=False)
    return out


def ensure_paired(bench):
    """Gera paired_<bench>.csv se faltar ou se o per_item for mais novo."""
    pi, pr = f"{C.RESDIR}/per_item_{bench}.csv", f"{C.RESDIR}/paired_{bench}.csv"
    if not os.path.exists(pr) or os.path.getmtime(pr) < os.path.getmtime(pi):
        print(f"{bench}: calculando comparacoes pareadas ..."); return paired_comparisons(bench)
    return pd.read_csv(pr)
