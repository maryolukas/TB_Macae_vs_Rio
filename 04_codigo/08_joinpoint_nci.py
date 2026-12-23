"""
08_joinpoint_nci.py — Joinpoint regression pelo método de Kim et al. (2000).

Implementa o algoritmo do NCI *Joinpoint Regression Program*:

1. Modelo log-linear contínuo por partes (continuous piecewise-linear), com os
   segmentos unidos nos joinpoints:
        ln(taxa) = b0 + b1*x + b2*(x-tau1)+ + b3*(x-tau2)+ + ...
   ajustado por mínimos quadrados ponderados (WLS) com pesos = 1/Var(ln taxa),
   derivados do erro-padrão das taxas padronizadas (delta-method:
   Var(ln r) = (se/r)^2  ->  peso = (r/se)^2).

2. Localização dos joinpoints por busca em grade (grid search), minimizando a
   soma ponderada dos quadrados dos resíduos (SSE_w), respeitando o mínimo de
   pontos por segmento (padrão NCI: >= 2 pontos de um joinpoint a cada
   extremidade, excluindo o joinpoint).

3. Seleção do número de joinpoints por TESTE DE PERMUTAÇÃO de Monte Carlo
   (Kim 2000): para k0 = 0..JPmax-1, testa H0(k0) vs Ha(JPmax) com estatística
   tipo-F e p-valor por permutação dos resíduos; nível de cada teste
   alpha/(JPmax-k0) (correção de Bonferroni para controlar a probabilidade
   global de sobreajuste). Seleciona o menor k0 não rejeitado.

4. APC por segmento (= 100*(exp(slope)-1)) com IC95% pela covariância da WLS;
   AAPC global por Clegg et al. (2009), também a partir da covariância (trata
   automaticamente a correlação entre as inclinações dos segmentos).

Saídas (05_resultados/tabelas/):
- joinpoint_apc_aapc.csv          (mesmo schema da análise principal + nota de seleção)
- joinpoint_fit_<grupo>.csv       (ano, taxa_obs, taxa_fit) para as figuras
- joinpoint_resumo.csv            (grupo, K, joinpoint(s), método, p-valores)

Referências:
- Kim HJ, Fay MP, Feuer EJ, Midthune DN. Permutation tests for joinpoint
  regression with applications to cancer rates. Stat Med 2000;19(3):335-351.
- Clegg LX, Hankey BF, Tiwari R, Feuer EJ, Edwards BK. Estimating average annual
  per cent change in trend analysis. Stat Med 2009;28(29):3670-3682.
"""
from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

TAB_DIR = Path(__file__).resolve().parent.parent / "05_resultados" / "tabelas"

Z95 = 1.959964  # quantil normal 0.975 (coerente com o resto do relatório)
SEED = 20260528  # reprodutibilidade do teste de permutação
B_PERM = 4499    # nº de permutações (padrão NCI)
MIN_END = 2      # pontos mínimos de um joinpoint a cada extremidade (excl. jp)
MIN_MID = 2      # pontos mínimos entre dois joinpoints (excl. jps)


# --------------------------------------------------------------------------- #
# Núcleo: ajuste contínuo por partes via WLS
# --------------------------------------------------------------------------- #
def _design(x: np.ndarray, taus: tuple[float, ...]) -> np.ndarray:
    """Matriz de design do modelo linear contínuo por partes.

    Colunas: [1, x, (x-tau1)+, (x-tau2)+, ...]
    """
    cols = [np.ones_like(x, dtype=float), x.astype(float)]
    for t in taus:
        cols.append(np.maximum(x - t, 0.0))
    return np.column_stack(cols)


def _wls(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Mínimos quadrados ponderados. Retorna (beta, cov_beta, sse_ponderado).

    Pesos w = 1/Var(y_i) (variâncias conhecidas) -> cov(beta) = (X' W X)^-1.
    """
    sw = np.sqrt(w)
    Xw = X * sw[:, None]
    yw = y * sw
    beta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    resid = y - X @ beta
    sse = float(np.sum(w * resid ** 2))
    XtWX = Xw.T @ Xw
    try:
        cov = np.linalg.inv(XtWX)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(XtWX)
    return beta, cov, sse


def _candidate_taus(x: np.ndarray, k: int) -> list[tuple[float, ...]]:
    """Combinações válidas de k joinpoints sobre os x interiores (grid = dados).

    Restrições NCI: >= MIN_END pontos (excl. jp) de cada joinpoint à extremidade
    correspondente e >= MIN_MID pontos (excl. jps) entre joinpoints adjacentes.
    Joinpoints assentam em valores observados de x (grid search method).
    """
    n = len(x)
    if k == 0:
        return [tuple()]
    # índices candidatos: deixam MIN_END pontos antes (excl.) e depois (excl.)
    lo, hi = MIN_END, n - 1 - MIN_END  # inclusivo
    idx_cand = list(range(lo, hi + 1))
    out: list[tuple[float, ...]] = []
    for combo in combinations(idx_cand, k):
        ok = True
        for a, b in zip(combo, combo[1:]):
            # pontos estritamente entre os índices a e b: (b - a - 1)
            if (b - a - 1) < MIN_MID:
                ok = False
                break
        if ok:
            out.append(tuple(float(x[i]) for i in combo))
    return out


def _best_fit_k(x, y, w, k):
    """Melhor modelo com k joinpoints (menor SSE ponderado via grid search)."""
    best = None
    for taus in _candidate_taus(x, k):
        X = _design(x, taus)
        if X.shape[1] >= len(x):  # sem graus de liberdade
            continue
        beta, cov, sse = _wls(X, y, w)
        if best is None or sse < best["sse"]:
            best = {"taus": taus, "beta": beta, "cov": cov, "sse": sse, "X": X}
    if best is None:  # fallback: k=0
        X = _design(x, tuple())
        beta, cov, sse = _wls(X, y, w)
        best = {"taus": tuple(), "beta": beta, "cov": cov, "sse": sse, "X": X}
    return best


def _max_joinpoints(n: int) -> int:
    """JPmax viável dado n pontos e as restrições de segmento."""
    k = 0
    while _candidate_taus(np.arange(n, dtype=float), k + 1):
        k += 1
        if k >= 4:
            break
    return k


# --------------------------------------------------------------------------- #
# Teste de permutação (Kim 2000)
# --------------------------------------------------------------------------- #
def _fstat(sse0: float, sse1: float) -> float:
    """Estatística tipo-F (monótona na redução relativa de SSE)."""
    if sse1 <= 1e-12:
        return np.inf if sse0 > sse1 else 0.0
    return (sse0 - sse1) / sse1


def _perm_pvalue(x, y, w, k0, k1, rng, B=B_PERM):
    """p-valor por permutação para H0(k0) vs Ha(k1), k1>k0."""
    fit0 = _best_fit_k(x, y, w, k0)
    fit1 = _best_fit_k(x, y, w, k1)
    f_obs = _fstat(fit0["sse"], fit1["sse"])

    yhat0 = fit0["X"] @ fit0["beta"]
    sw = np.sqrt(w)
    resid_w = sw * (y - yhat0)  # resíduos ponderados ~ trocáveis sob H0

    count = 0
    for _ in range(B):
        perm = rng.permutation(resid_w)
        y_star = yhat0 + perm / sw
        s0 = _best_fit_k(x, y_star, w, k0)["sse"]
        s1 = _best_fit_k(x, y_star, w, k1)["sse"]
        if _fstat(s0, s1) >= f_obs - 1e-12:
            count += 1
    return (count + 1) / (B + 1), f_obs


def select_joinpoints(x, y, w, jpmax=None, alpha=0.05, B=B_PERM, seed=SEED):
    """Procedimento sequencial de Kim 2000. Retorna (k_sel, detalhes)."""
    n = len(x)
    if jpmax is None:
        jpmax = min(2, _max_joinpoints(n))  # padrão conservador p/ séries curtas
    rng = np.random.default_rng(seed)
    tests = []
    k_sel = jpmax
    for k0 in range(jpmax):
        p, f_obs = _perm_pvalue(x, y, w, k0, jpmax, rng, B=B)
        nivel = alpha / (jpmax - k0)
        rejeita = p <= nivel
        tests.append({"k0": k0, "vs": jpmax, "p": p, "nivel": nivel,
                      "f": f_obs, "rejeita": rejeita})
        if not rejeita:
            k_sel = k0
            break
    return k_sel, {"jpmax": jpmax, "alpha": alpha, "B": B, "tests": tests}


# --------------------------------------------------------------------------- #
# APC / AAPC a partir do modelo selecionado
# --------------------------------------------------------------------------- #
def _segment_slopes(beta, k):
    """Inclinações por segmento = somas cumulativas de [b1, b2, ..., b_{k+1}].

    Retorna lista de vetores seletores c_j tais que slope_j = c_j @ beta.
    """
    p = len(beta)  # = 2 + k
    selectors = []
    for j in range(k + 1):
        c = np.zeros(p)
        # slope do segmento j usa b1 (índice 1) + b2..b_{j+1} (índices 2..j+1)
        c[1] = 1.0
        for m in range(2, j + 2):
            c[m] = 1.0
        selectors.append(c)
    return selectors


def joinpoint_analysis(anos, taxas, se, jpmax=None, alpha=0.05, B=B_PERM, seed=SEED):
    """Análise completa para uma série. Retorna dict com seleção, APC, AAPC e fit."""
    x = np.asarray(anos, dtype=float)
    r = np.asarray(taxas, dtype=float)
    se = np.asarray(se, dtype=float)
    y = np.log(r)
    # peso = 1/Var(ln r) = (r/se)^2 ; protege se=0
    w = np.where(se > 0, (r / se) ** 2, 1.0)

    k_sel, det = select_joinpoints(x, y, w, jpmax=jpmax, alpha=alpha, B=B, seed=seed)
    fit = _best_fit_k(x, y, w, k_sel)
    beta, cov, taus = fit["beta"], fit["cov"], fit["taus"]

    selectors = _segment_slopes(beta, k_sel)
    bounds = [x.min()] + list(taus) + [x.max()]
    segmentos = []
    for j, c in enumerate(selectors):
        slope = float(c @ beta)
        se_slope = float(np.sqrt(max(c @ cov @ c, 0.0)))
        apc = (np.exp(slope) - 1) * 100
        lo = (np.exp(slope - Z95 * se_slope) - 1) * 100
        hi = (np.exp(slope + Z95 * se_slope) - 1) * 100
        segmentos.append({
            "inicio": int(round(bounds[j])), "fim": int(round(bounds[j + 1])),
            "apc": round(apc, 2), "ic_lo": round(lo, 2), "ic_hi": round(hi, 2),
        })

    # AAPC (Clegg 2009): média das inclinações ponderada pelo comprimento (anos)
    lengths = np.array([bounds[j + 1] - bounds[j] for j in range(k_sel + 1)], dtype=float)
    W = lengths.sum()
    a = np.zeros(len(beta))
    for j, c in enumerate(selectors):
        a += (lengths[j] / W) * c
    aapc_slope = float(a @ beta)
    aapc_se = float(np.sqrt(max(a @ cov @ a, 0.0)))
    aapc = (np.exp(aapc_slope) - 1) * 100
    aapc_lo = (np.exp(aapc_slope - Z95 * aapc_se) - 1) * 100
    aapc_hi = (np.exp(aapc_slope + Z95 * aapc_se) - 1) * 100

    taxa_fit = np.exp(fit["X"] @ beta)
    return {
        "n_joinpoints": k_sel,
        "joinpoint_years": [int(round(t)) for t in taus],
        "segmentos": segmentos,
        "aapc": round(aapc, 2), "aapc_ic_lo": round(aapc_lo, 2),
        "aapc_ic_hi": round(aapc_hi, 2),
        "selecao": det,
        "anos": x, "taxa_obs": r, "taxa_fit": taxa_fit,
    }


# --------------------------------------------------------------------------- #
# Pipeline: recalcula joinpoint para os 3 grupos a partir das taxas padronizadas
# --------------------------------------------------------------------------- #
def main():
    print("=" * 60)
    print("Joinpoint NCI (Kim 2000) — recálculo das tendências")
    print("=" * 60)
    pad = pd.read_csv(TAB_DIR / "taxas_padronizadas_who.csv")

    jp_rows = []
    resumo = []
    for grupo in ["macae", "rj_mun", "rj_outro"]:
        sub = pad[pad["grupo"] == grupo].sort_values("ano")
        res = joinpoint_analysis(sub["ano"].values, sub["taxa_pad_100k"].values,
                                 sub["se"].values)
        anos = res["anos"]
        for seg in res["segmentos"]:
            jp_rows.append({"grupo": grupo, "tipo": "APC",
                            "periodo": f"{seg['inicio']}-{seg['fim']}",
                            "valor_pct": seg["apc"], "ic_lo": seg["ic_lo"],
                            "ic_hi": seg["ic_hi"]})
        jp_rows.append({"grupo": grupo, "tipo": "AAPC",
                        "periodo": f"{int(anos[0])}-{int(anos[-1])}",
                        "valor_pct": res["aapc"], "ic_lo": res["aapc_ic_lo"],
                        "ic_hi": res["aapc_ic_hi"]})
        ptxt = ", ".join(f"k0={t['k0']} vs {t['vs']}: p={t['p']:.4f} (α={t['nivel']:.4f})"
                         for t in res["selecao"]["tests"])
        jp_rows.append({"grupo": grupo, "tipo": "_selecao",
                        "periodo": f"K={res['n_joinpoints']}; {ptxt}",
                        "valor_pct": None, "ic_lo": None, "ic_hi": None})

        # CSV de fit para a figura
        pd.DataFrame({"ano": anos.astype(int), "taxa_obs": res["taxa_obs"],
                      "taxa_fit": np.round(res["taxa_fit"], 2)}).to_csv(
            TAB_DIR / f"joinpoint_fit_{grupo}.csv", index=False, encoding="utf-8")

        jp_years = res["joinpoint_years"]
        resumo.append({"grupo": grupo, "K": res["n_joinpoints"],
                       "joinpoints": ";".join(map(str, jp_years)) or "-",
                       "aapc": res["aapc"], "aapc_ic_lo": res["aapc_ic_lo"],
                       "aapc_ic_hi": res["aapc_ic_hi"],
                       "metodo": "Kim2000 perm-test; WLS contínuo; B=%d" % B_PERM})
        msg = f"  {grupo:9s}: K={res['n_joinpoints']}"
        if jp_years:
            msg += f" (jp={jp_years})"
        msg += f" | AAPC={res['aapc']:+.2f}% [{res['aapc_ic_lo']:+.2f}; {res['aapc_ic_hi']:+.2f}]"
        for seg in res["segmentos"]:
            msg += f"\n             APC {seg['inicio']}-{seg['fim']}: {seg['apc']:+.2f}% [{seg['ic_lo']:+.2f}; {seg['ic_hi']:+.2f}]"
        print(msg)

    pd.DataFrame(jp_rows).to_csv(TAB_DIR / "joinpoint_apc_aapc.csv",
                                 index=False, encoding="utf-8")
    pd.DataFrame(resumo).to_csv(TAB_DIR / "joinpoint_resumo.csv",
                                index=False, encoding="utf-8")
    print(f"\nOK -> joinpoint_apc_aapc.csv, joinpoint_resumo.csv, joinpoint_fit_*.csv")


if __name__ == "__main__":
    main()
