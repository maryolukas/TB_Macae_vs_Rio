"""
04_inferencial.py — Análise inferencial

Pipeline:
1. Padronização direta das taxas pela população padrão WHO 2000-2025.
2. IRR Macaé vs RJ-mun via Poisson GLM com offset=log(pop), ajustado por
   faixa etária quinquenal × sexo.
3. Joinpoint regression simplificada (0 ou 1 joinpoint, seleção por AIC) com
   APC/AAPC e IC95% por delta-method.
4. Análises de sensibilidade:
   (i)   FINAIS apenas (2014-2019, exclui PRELIM)
   (ii)  Casos novos apenas (TRATAMENTO=1)
   (iii) POPTBR vs POPSVS (não implementado — POPSVS é primário)
   (iv)  Exclusão de Pessoas Privadas de Liberdade (PPL) — controle hospitalar/penitenciário
5. Figuras: taxas padronizadas, joinpoint por grupo, forest plot do IRR.

Saídas em 05_resultados/tabelas/ e 05_resultados/figuras/.

Referências metodológicas:
- WHO Standard Population 2000-2025: Ahmad OB et al., 2001 (GPE Discussion Paper 31).
- Garwood-Fay IC Poisson exato: Sahai & Khurshid, Biom J 1993.
- Joinpoint: Kim HJ et al., Stat Med 2000 (NCI). Implementação aqui é simplificada
  (AIC + grid-search) — para regulatório usar NCI Joinpoint Regression Program.
- Poisson GLM: McCullagh & Nelder, Generalized Linear Models, 1989.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (  # noqa: E402
    ANOS_ESTUDO,
    DATA_PROC,
    RESULTS_DIR,
)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from scipy import stats  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COR_MACAE = "#C8102E"
COR_RJ_MUN = "#003D7A"
COR_RJ_OUTRO = "#888888"

TAB_DIR = RESULTS_DIR / "tabelas"
FIG_DIR = RESULTS_DIR / "figuras"

# =====================================================
# População padrão WHO 2000-2025 (Ahmad et al. 2001)
# Pesos relativos por faixa etária quinquenal (somam 1.0)
# =====================================================
WHO_STD_2000_2025 = {
    "0-4":   0.0886,
    "5-9":   0.0869,
    "10-14": 0.0860,
    "15-19": 0.0847,
    "20-24": 0.0822,
    "25-29": 0.0793,
    "30-34": 0.0761,
    "35-39": 0.0715,
    "40-44": 0.0659,
    "45-49": 0.0604,
    "50-54": 0.0537,
    "55-59": 0.0455,
    "60-64": 0.0372,
    "65-69": 0.0296,
    "70-74": 0.0221,
    "75-79": 0.0152,
    "80+":   0.0151,
}
FAIXAS_WHO = list(WHO_STD_2000_2025.keys())
assert abs(sum(WHO_STD_2000_2025.values()) - 1.0) < 0.001, "Pesos WHO devem somar 1"


def quinquenio(idade) -> str | None:
    """Retorna faixa quinquenal '0-4', '5-9', ..., '75-79', '80+' (ou None se inválida)."""
    if pd.isna(idade) or idade < 0:
        return None
    if idade >= 80:
        return "80+"
    lo = int(idade // 5) * 5
    return f"{lo}-{lo + 4}"


# =====================================================
# Carregamento e long-format
# =====================================================
def carregar_dados() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carrega dados e adiciona quinquênio em casos e populações."""
    print("[1/7] Carregando dados...")
    df = pd.read_parquet(DATA_PROC / "tb_analitico.parquet")
    pop = pd.read_parquet(DATA_PROC / "populacoes.parquet")

    # Normalizar
    df["TRATAMENTO"] = df["TRATAMENTO"].astype(str).str.strip()
    df["CS_SEXO"] = df["CS_SEXO"].astype(str).str.strip()
    df["POP_LIBER"] = df["POP_LIBER"].astype(str).str.strip()

    # Quinquênio nos casos
    df["_faixa_who"] = df["_idade_anos"].apply(quinquenio)

    # Quinquênio nas populações (POPSVS: idade 0-80, 80="80+")
    pop["_faixa_who"] = pop["idade"].apply(quinquenio)

    print(f"  - Casos: {len(df):,}".replace(",", "."))
    print(f"  - Pop:   {len(pop):,} (POPSVS)".replace(",", "."))
    print(f"  - Faixas WHO presentes: {sorted(df['_faixa_who'].dropna().unique())}")
    return df, pop


def construir_long_format(
    df: pd.DataFrame,
    pop: pd.DataFrame,
    grupos: list[str] = ["macae", "rj_mun"],
    excluir_ppl: bool = False,
    apenas_tratamento_novo: bool = False,
) -> pd.DataFrame:
    """Constrói long format: ano × grupo × faixa × sexo, com casos e pop.

    Args:
        excluir_ppl: se True, remove POP_LIBER=='1' dos casos (sensibilidade).
        apenas_tratamento_novo: se True, filtra TRATAMENTO=='1' (caso novo).
    """
    sub = df[df["_municipio_grupo"].isin(grupos)].copy()
    sub = sub[sub["_faixa_who"].notna() & sub["CS_SEXO"].isin(["M", "F"])]
    if excluir_ppl:
        sub = sub[sub["POP_LIBER"] != "1"]
    if apenas_tratamento_novo:
        sub = sub[sub["TRATAMENTO"] == "1"]

    casos = (
        sub.groupby(["_ano_notif", "_municipio_grupo", "_faixa_who", "CS_SEXO"], observed=True)
        .size()
        .rename("casos")
        .reset_index()
        .rename(columns={
            "_ano_notif": "ano",
            "_municipio_grupo": "grupo",
            "_faixa_who": "faixa",
            "CS_SEXO": "sexo",
        })
    )

    pop_long = (
        pop[pop["grupo"].isin(grupos)]
        .groupby(["ano", "grupo", "_faixa_who", "sexo"], observed=True)["populacao"]
        .sum()
        .reset_index()
        .rename(columns={"_faixa_who": "faixa", "populacao": "pop"})
    )

    # Grade completa: produto cartesiano
    grade = pd.MultiIndex.from_product(
        [ANOS_ESTUDO, grupos, FAIXAS_WHO, ["M", "F"]],
        names=["ano", "grupo", "faixa", "sexo"],
    ).to_frame(index=False)

    longo = grade.merge(pop_long, on=["ano", "grupo", "faixa", "sexo"], how="left")
    longo = longo.merge(casos, on=["ano", "grupo", "faixa", "sexo"], how="left")
    longo["casos"] = longo["casos"].fillna(0).astype(int)
    longo["pop"] = longo["pop"].fillna(0).astype(int)
    return longo


# =====================================================
# Taxas padronizadas por método direto (WHO 2000-2025)
# =====================================================
def taxas_padronizadas(longo: pd.DataFrame, per: int = 100_000) -> pd.DataFrame:
    """Padronização direta por faixa etária (WHO 2000-2025).

    Variância pela aproximação delta-method (Brillinger 1986):
        Var(taxa_pad) = Σ w_i² × (casos_i / pop_i²) × per²
    onde w_i é o peso WHO e pop_i é a pop específica da faixa no grupo×ano.

    Para faixas com pop_i = 0, contribuição é zero.
    """
    resultados = []
    for (ano, grupo), gg in longo.groupby(["ano", "grupo"]):
        gg_faixa = gg.groupby("faixa", observed=True)[["casos", "pop"]].sum()
        gg_faixa = gg_faixa.reindex(FAIXAS_WHO).fillna(0)

        taxa_pad = 0.0
        var_pad = 0.0
        for faixa, w in WHO_STD_2000_2025.items():
            # Cast para float para evitar overflow do pandas Int64 em p**2
            c = float(gg_faixa.loc[faixa, "casos"])
            p = float(gg_faixa.loc[faixa, "pop"])
            if p > 0:
                tx_f = c / p * per
                taxa_pad += w * tx_f
                var_pad += (w ** 2) * (c / (p ** 2)) * (per ** 2)
        se = np.sqrt(var_pad)
        lo = max(0.0, taxa_pad - 1.96 * se)
        hi = taxa_pad + 1.96 * se
        resultados.append({
            "ano": ano,
            "grupo": grupo,
            "taxa_pad_100k": round(taxa_pad, 2),
            "se": round(se, 3),
            "ic_lo": round(lo, 2),
            "ic_hi": round(hi, 2),
        })
    return pd.DataFrame(resultados).sort_values(["grupo", "ano"]).reset_index(drop=True)


# =====================================================
# IRR via Poisson GLM
# =====================================================
def ajustar_glm_poisson(
    longo: pd.DataFrame,
    referencia: str = "rj_mun",
    ajustar_idade_sexo: bool = True,
    ajustar_ano: bool = True,
) -> dict:
    """Ajusta Poisson GLM e retorna IRR + IC95% para grupo Macaé vs referência.

    Modelo:
        log(E[casos]) = α + β·I(grupo=macae) [+ γ·I(faixa) + δ·I(sexo) + ε·ano] + log(pop)

    Filtra linhas com pop=0.
    """
    df = longo[longo["pop"] > 0].copy()
    df["log_pop"] = np.log(df["pop"])

    # Codificar grupo como 0/1 (1 = macae)
    df["macae"] = (df["grupo"] == "macae").astype(int)

    # Construir matriz de design
    if ajustar_idade_sexo:
        X = pd.get_dummies(df[["faixa", "sexo"]], drop_first=True, dtype=float)
        X["macae"] = df["macae"].values
    else:
        X = pd.DataFrame({"macae": df["macae"].values})
    if ajustar_ano:
        X["ano_c"] = df["_ano_centrado"].values if "_ano_centrado" in df.columns else (df["ano"] - df["ano"].mean()).values
    X = sm.add_constant(X, has_constant="add")

    model = sm.GLM(df["casos"].values, X.values.astype(float),
                   family=sm.families.Poisson(),
                   offset=df["log_pop"].values)
    res = model.fit()

    # Encontrar índice do parâmetro 'macae'
    col_names = list(X.columns)
    idx_macae = col_names.index("macae")
    beta = res.params[idx_macae]
    se = res.bse[idx_macae]
    irr = np.exp(beta)
    lo = np.exp(beta - 1.96 * se)
    hi = np.exp(beta + 1.96 * se)
    z = beta / se
    p = 2 * (1 - stats.norm.cdf(abs(z)))

    return {
        "irr_macae_vs_" + referencia: round(irr, 3),
        "ic_lo": round(lo, 3),
        "ic_hi": round(hi, 3),
        "beta": round(beta, 4),
        "se": round(se, 4),
        "z": round(z, 2),
        "p_value": p,
        "n_obs": len(df),
        "deviance": round(res.deviance, 1),
        "aic": round(res.aic, 1),
        "model": res,
    }


# =====================================================
# Joinpoint Regression simplificado
# =====================================================
def ajustar_segmento_loglinear(anos: np.ndarray, taxas: np.ndarray) -> tuple[float, float, float]:
    """Regressão log-linear em um segmento. Retorna (intercept, slope, ssr).

    log(taxa) = α + β·ano  →  APC = (exp(β)-1)*100
    """
    y = np.log(taxas)
    x = anos.astype(float)
    n = len(x)
    if n < 2:
        return (y[0] if n == 1 else 0.0, 0.0, 0.0)
    X = np.vstack([np.ones(n), x]).T
    coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    ssr = float(np.sum((y - pred) ** 2))
    return (float(coef[0]), float(coef[1]), ssr)


def apc_ic95(slope: float, se_slope: float) -> tuple[float, float, float]:
    """APC = (exp(β)-1)*100, com IC95% via delta-method em β."""
    apc = (np.exp(slope) - 1) * 100
    lo = (np.exp(slope - 1.96 * se_slope) - 1) * 100
    hi = (np.exp(slope + 1.96 * se_slope) - 1) * 100
    return (apc, lo, hi)


def joinpoint_grid(
    anos: np.ndarray,
    taxas: np.ndarray,
    candidatos: list[int] | None = None,
) -> dict:
    """Joinpoint simplificado: testa 0 ou 1 joinpoint, escolhe via AIC.

    Para K=0: log-linear simples.
    Para K=1: grid sobre candidatos (default: anos interiores), escolhe o melhor.

    Returns:
        {n_joinpoints, joinpoint_year, segmentos, apc_aapc, aic_0, aic_1}
    """
    n = len(anos)
    log_taxas = np.log(taxas)

    # K=0: log-linear simples
    a0, b0, ssr0 = ajustar_segmento_loglinear(anos, taxas)
    # Erro padrão de β0 (regressão OLS simples)
    x_c = anos - anos.mean()
    se_b0 = np.sqrt(ssr0 / (n - 2) / np.sum(x_c ** 2))
    # AIC = n*log(SSR/n) + 2*k para SSR conhecido (ajuste OLS)
    k0 = 2
    aic_0 = n * np.log(ssr0 / n) + 2 * k0 if ssr0 > 0 else -np.inf
    apc_0, lo_0, hi_0 = apc_ic95(b0, se_b0)

    if candidatos is None:
        # Candidatos: anos interiores (deixar pelo menos 3 obs em cada segmento)
        candidatos = list(anos[2:-2])

    best_jp = None
    best_ssr = np.inf
    best_segments = None
    for jp in candidatos:
        mask1 = anos <= jp
        mask2 = anos >= jp
        if mask1.sum() < 3 or mask2.sum() < 3:
            continue
        a1, b1, ssr1 = ajustar_segmento_loglinear(anos[mask1], taxas[mask1])
        a2, b2, ssr2 = ajustar_segmento_loglinear(anos[mask2], taxas[mask2])
        ssr_total = ssr1 + ssr2
        if ssr_total < best_ssr:
            best_ssr = ssr_total
            best_jp = int(jp)
            best_segments = ((a1, b1, ssr1, mask1), (a2, b2, ssr2, mask2))

    if best_jp is None:
        # Não conseguiu testar joinpoint — retorna K=0
        return {
            "n_joinpoints": 0,
            "joinpoint_year": None,
            "segmentos": [{"inicio": int(anos[0]), "fim": int(anos[-1]),
                           "apc": round(apc_0, 2), "ic_lo": round(lo_0, 2),
                           "ic_hi": round(hi_0, 2)}],
            "aapc": round(apc_0, 2),
            "aapc_ic_lo": round(lo_0, 2),
            "aapc_ic_hi": round(hi_0, 2),
            "aic_0": round(aic_0, 2),
            "aic_1": None,
            "selecionado": "K=0",
        }

    k1 = 4  # 2 inclinações + 2 interceptos
    aic_1 = n * np.log(best_ssr / n) + 2 * k1 if best_ssr > 0 else -np.inf

    # Selecionar pelo AIC
    if aic_1 + 2 < aic_0:  # exigência: AIC_1 melhor por ≥ 2
        # K=1 vence
        (a1, b1, ssr1, mask1), (a2, b2, ssr2, mask2) = best_segments
        n1 = int(mask1.sum())
        n2 = int(mask2.sum())
        x1_c = anos[mask1] - anos[mask1].mean()
        x2_c = anos[mask2] - anos[mask2].mean()
        se_b1 = np.sqrt(ssr1 / max(n1 - 2, 1) / np.sum(x1_c ** 2)) if n1 > 2 else float("nan")
        se_b2 = np.sqrt(ssr2 / max(n2 - 2, 1) / np.sum(x2_c ** 2)) if n2 > 2 else float("nan")
        apc_1, lo_1, hi_1 = apc_ic95(b1, se_b1)
        apc_2, lo_2, hi_2 = apc_ic95(b2, se_b2)

        # AAPC ponderado pelo nº de intervalos em cada segmento
        # (segmento 1 tem n1-1 intervalos; segmento 2 tem n2-1 intervalos)
        w1 = n1 - 1
        w2 = n2 - 1
        # AAPC: média ponderada das slopes em log-scale, depois exp-1
        b_aapc = (b1 * w1 + b2 * w2) / (w1 + w2)
        se_aapc = np.sqrt((w1 * se_b1) ** 2 + (w2 * se_b2) ** 2) / (w1 + w2)
        aapc, aapc_lo, aapc_hi = apc_ic95(b_aapc, se_aapc)

        return {
            "n_joinpoints": 1,
            "joinpoint_year": best_jp,
            "segmentos": [
                {"inicio": int(anos[mask1][0]), "fim": int(anos[mask1][-1]),
                 "apc": round(apc_1, 2), "ic_lo": round(lo_1, 2), "ic_hi": round(hi_1, 2)},
                {"inicio": int(anos[mask2][0]), "fim": int(anos[mask2][-1]),
                 "apc": round(apc_2, 2), "ic_lo": round(lo_2, 2), "ic_hi": round(hi_2, 2)},
            ],
            "aapc": round(aapc, 2),
            "aapc_ic_lo": round(aapc_lo, 2),
            "aapc_ic_hi": round(aapc_hi, 2),
            "aic_0": round(aic_0, 2),
            "aic_1": round(aic_1, 2),
            "selecionado": "K=1",
        }
    else:
        # K=0 vence
        return {
            "n_joinpoints": 0,
            "joinpoint_year": None,
            "segmentos": [{"inicio": int(anos[0]), "fim": int(anos[-1]),
                           "apc": round(apc_0, 2), "ic_lo": round(lo_0, 2),
                           "ic_hi": round(hi_0, 2)}],
            "aapc": round(apc_0, 2),
            "aapc_ic_lo": round(lo_0, 2),
            "aapc_ic_hi": round(hi_0, 2),
            "aic_0": round(aic_0, 2),
            "aic_1": round(aic_1, 2),
            "selecionado": "K=0",
        }


# =====================================================
# Figuras
# =====================================================
def fig_taxas_padronizadas(tab_pad: pd.DataFrame) -> Path:
    """Taxas padronizadas anuais com IC95% sombreado."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for grupo, cor, label, marker in [
        ("macae", COR_MACAE, "Macaé", "o"),
        ("rj_mun", COR_RJ_MUN, "RJ-município", "s"),
        ("rj_outro", COR_RJ_OUTRO, "RJ-outros", "^"),
    ]:
        sub = tab_pad[tab_pad["grupo"] == grupo].sort_values("ano")
        if sub.empty:
            continue
        ax.plot(sub["ano"], sub["taxa_pad_100k"], marker + "-", color=cor, label=label, linewidth=2)
        ax.fill_between(sub["ano"], sub["ic_lo"], sub["ic_hi"], color=cor, alpha=0.15)

    ax.set_xlabel("Ano de notificação")
    ax.set_ylabel("Taxa padronizada por 100.000 hab.")
    ax.set_title("Incidência de tuberculose padronizada por idade (WHO 2000-2025)",
                 fontsize=12, weight="bold")
    ax.set_xticks(ANOS_ESTUDO)
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(loc="best", frameon=False)
    fig.tight_layout()
    p = FIG_DIR / "06_taxas_padronizadas_who.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_joinpoint(grupo: str, anos: np.ndarray, taxas: np.ndarray,
                  resultado: dict, cor: str, label: str) -> Path:
    """Visualiza joinpoint para um grupo."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(anos, taxas, "o", color=cor, markersize=8, label="Observado", zorder=3)

    # Plotar segmentos ajustados
    for seg in resultado["segmentos"]:
        mask = (anos >= seg["inicio"]) & (anos <= seg["fim"])
        x_seg = anos[mask]
        y_seg = taxas[mask]
        # Ajustar log-linear no segmento e plotar
        a, b, _ = ajustar_segmento_loglinear(x_seg, y_seg)
        x_fit = np.linspace(seg["inicio"], seg["fim"], 50)
        y_fit = np.exp(a + b * x_fit)
        ax.plot(x_fit, y_fit, "-", color=cor, alpha=0.85, linewidth=2.2,
                label=f"APC {seg['inicio']}-{seg['fim']}: {seg['apc']:+.2f}% [{seg['ic_lo']:+.2f}; {seg['ic_hi']:+.2f}]")

    if resultado["joinpoint_year"] is not None:
        jp_idx = list(anos).index(resultado["joinpoint_year"])
        ax.axvline(resultado["joinpoint_year"], color="black", linestyle=":", alpha=0.5)
        ax.text(resultado["joinpoint_year"] + 0.1, ax.get_ylim()[1] * 0.95,
                f"Joinpoint = {resultado['joinpoint_year']}", fontsize=9)

    aapc_txt = (f"AAPC ({anos[0]}-{anos[-1]}) = {resultado['aapc']:+.2f}% "
                f"[{resultado['aapc_ic_lo']:+.2f}; {resultado['aapc_ic_hi']:+.2f}]")
    ax.set_title(f"Joinpoint — Tuberculose padronizada, {label}\n{aapc_txt}",
                 fontsize=11, weight="bold")
    ax.set_xlabel("Ano de notificação")
    ax.set_ylabel("Taxa padronizada por 100.000 hab.")
    ax.set_xticks(ANOS_ESTUDO)
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(loc="best", frameon=False, fontsize=8)
    fig.tight_layout()
    p = FIG_DIR / f"07_joinpoint_{grupo}.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_irr_forest(tab_irr: pd.DataFrame) -> Path:
    """Forest plot dos IRR de cada modelo (bruto, ajustado, sensibilidades)."""
    fig, ax = plt.subplots(figsize=(8, max(3, len(tab_irr) * 0.5)))

    y = np.arange(len(tab_irr))
    ax.errorbar(
        tab_irr["irr"], y,
        xerr=[tab_irr["irr"] - tab_irr["ic_lo"], tab_irr["ic_hi"] - tab_irr["irr"]],
        fmt="s", color=COR_MACAE, ecolor="gray", capsize=4, markersize=8, linewidth=1.5,
    )
    ax.axvline(1, color="black", linestyle="--", alpha=0.5, label="IRR = 1 (sem diferença)")
    ax.set_yticks(y)
    ax.set_yticklabels(tab_irr["modelo"])
    ax.set_xlabel("IRR (Macaé vs RJ-município) com IC 95%")
    ax.set_title("Razão de taxas de incidência (IRR) — Macaé vs RJ-município, 2014-2023",
                 fontsize=11, weight="bold")
    ax.legend(loc="best", frameon=False)
    ax.grid(True, alpha=0.3, linestyle="--", axis="x")
    # Anotar valores
    for i, (irr, lo, hi) in enumerate(zip(tab_irr["irr"], tab_irr["ic_lo"], tab_irr["ic_hi"])):
        ax.text(hi + 0.03, i, f"{irr:.3f} [{lo:.3f}–{hi:.3f}]", va="center", fontsize=9)
    ax.set_xscale("log")
    fig.tight_layout()
    p = FIG_DIR / "08_irr_forest.png"
    fig.savefig(p)
    plt.close(fig)
    return p


# =====================================================
# Pipeline principal
# =====================================================
def main():
    print("\n" + "=" * 60)
    print("Análise inferencial — 04_inferencial.py")
    print("=" * 60)

    # 1. Carregar e preparar
    df, pop = carregar_dados()

    # 2. Long format completo (3 grupos para taxas padronizadas)
    print("\n[2/7] Construindo long format (3 grupos)...")
    longo_3grp = construir_long_format(df, pop, grupos=["macae", "rj_mun", "rj_outro"])
    print(f"  - Linhas long: {len(longo_3grp):,}".replace(",", "."))
    longo_3grp.to_csv(TAB_DIR / "_long_format.csv", index=False, encoding="utf-8")

    # 3. Taxas padronizadas WHO 2000-2025
    print("\n[3/7] Taxas padronizadas (WHO 2000-2025)...")
    tab_pad = taxas_padronizadas(longo_3grp)
    tab_pad.to_csv(TAB_DIR / "taxas_padronizadas_who.csv", index=False, encoding="utf-8")
    # Versão pública: mask <5 (mas taxas padronizadas raramente caem nessa faixa para Macaé)
    print(f"  -> taxas_padronizadas_who.csv ({len(tab_pad)} linhas)")
    print(f"     Macaé 2014: {tab_pad[(tab_pad['grupo']=='macae')&(tab_pad['ano']==2014)]['taxa_pad_100k'].iloc[0]:.1f}/100k")
    print(f"     Macaé 2023: {tab_pad[(tab_pad['grupo']=='macae')&(tab_pad['ano']==2023)]['taxa_pad_100k'].iloc[0]:.1f}/100k")
    print(f"     RJ-mun 2014: {tab_pad[(tab_pad['grupo']=='rj_mun')&(tab_pad['ano']==2014)]['taxa_pad_100k'].iloc[0]:.1f}/100k")
    print(f"     RJ-mun 2023: {tab_pad[(tab_pad['grupo']=='rj_mun')&(tab_pad['ano']==2023)]['taxa_pad_100k'].iloc[0]:.1f}/100k")

    # 4. IRR Macaé vs RJ-mun (modelos múltiplos)
    print("\n[4/7] IRR Macaé vs RJ-mun (Poisson GLM)...")
    longo_2grp = construir_long_format(df, pop, grupos=["macae", "rj_mun"])

    modelos = []

    # Bruto (sem ajuste, sem ano)
    res_cru = ajustar_glm_poisson(longo_2grp, ajustar_idade_sexo=False, ajustar_ano=False)
    modelos.append({"modelo": "Bruto", **{k: v for k, v in res_cru.items() if k != "model"}})

    # Ajustado por idade + sexo
    res_aj = ajustar_glm_poisson(longo_2grp, ajustar_idade_sexo=True, ajustar_ano=False)
    modelos.append({"modelo": "Ajustado por idade + sexo", **{k: v for k, v in res_aj.items() if k != "model"}})

    # Ajustado por idade + sexo + ano (tendência linear)
    res_full = ajustar_glm_poisson(longo_2grp, ajustar_idade_sexo=True, ajustar_ano=True)
    modelos.append({"modelo": "Ajustado por idade + sexo + ano", **{k: v for k, v in res_full.items() if k != "model"}})

    # Sensibilidade: exclusão de PPL
    longo_2grp_no_ppl = construir_long_format(df, pop, grupos=["macae", "rj_mun"], excluir_ppl=True)
    res_no_ppl = ajustar_glm_poisson(longo_2grp_no_ppl, ajustar_idade_sexo=True, ajustar_ano=True)
    modelos.append({"modelo": "Ajustado, exclui PPL", **{k: v for k, v in res_no_ppl.items() if k != "model"}})

    # Sensibilidade: apenas FINAIS (2014-2019)
    df_fin = df[df["_ano_notif"] <= 2019]
    longo_fin = construir_long_format(df_fin, pop, grupos=["macae", "rj_mun"])
    res_fin = ajustar_glm_poisson(longo_fin, ajustar_idade_sexo=True, ajustar_ano=True)
    modelos.append({"modelo": "Ajustado, só FINAIS (2014-2019)", **{k: v for k, v in res_fin.items() if k != "model"}})

    # Sensibilidade: apenas casos novos (TRATAMENTO=1)
    longo_novos = construir_long_format(df, pop, grupos=["macae", "rj_mun"], apenas_tratamento_novo=True)
    res_novos = ajustar_glm_poisson(longo_novos, ajustar_idade_sexo=True, ajustar_ano=True)
    modelos.append({"modelo": "Ajustado, só TRATAMENTO=1 (caso novo)", **{k: v for k, v in res_novos.items() if k != "model"}})

    # Salvar tabela IRR
    tab_irr_full = pd.DataFrame(modelos)
    # Renomear coluna 'irr_macae_vs_rj_mun' para 'irr'
    irr_col = [c for c in tab_irr_full.columns if c.startswith("irr_macae_vs_")][0]
    tab_irr_full = tab_irr_full.rename(columns={irr_col: "irr"})
    tab_irr_full.to_csv(TAB_DIR / "irr_macae_vs_rj.csv", index=False, encoding="utf-8")

    for m in modelos:
        irr = m[[k for k in m if k.startswith("irr_macae")][0]]
        print(f"  - {m['modelo']:42s}: IRR={irr:.3f} [{m['ic_lo']:.3f}–{m['ic_hi']:.3f}] (p={m['p_value']:.2e})")

    # Salvar resumo do modelo principal
    with open(TAB_DIR / "irr_modelo_resumo.txt", "w", encoding="utf-8") as f:
        f.write("Modelo Poisson GLM — Macaé vs RJ-município\n")
        f.write("Ajustado por: faixa etária quinquenal + sexo + ano (centrado)\n")
        f.write("Offset = log(população POPSVS)\n")
        f.write("=" * 60 + "\n\n")
        f.write(str(res_full["model"].summary()))
        f.write("\n\n")
        f.write(f"IRR Macaé vs RJ-mun: {res_full['irr_macae_vs_rj_mun']:.3f} "
                f"[IC95% {res_full['ic_lo']:.3f} - {res_full['ic_hi']:.3f}]\n")
    print(f"  -> irr_macae_vs_rj.csv + irr_modelo_resumo.txt")

    # 5. Joinpoint regression
    print("\n[5/7] Joinpoint regression (APC/AAPC)...")
    jp_resultados = {}
    jp_rows = []
    for grupo in ["macae", "rj_mun", "rj_outro"]:
        sub = tab_pad[tab_pad["grupo"] == grupo].sort_values("ano")
        anos = sub["ano"].values
        taxas = sub["taxa_pad_100k"].values
        if (taxas <= 0).any():
            print(f"  - {grupo}: pula (taxas <= 0)")
            continue
        res = joinpoint_grid(anos, taxas)
        jp_resultados[grupo] = (anos, taxas, res)

        for seg in res["segmentos"]:
            jp_rows.append({
                "grupo": grupo,
                "tipo": "APC",
                "periodo": f"{seg['inicio']}-{seg['fim']}",
                "valor_pct": seg["apc"],
                "ic_lo": seg["ic_lo"],
                "ic_hi": seg["ic_hi"],
            })
        jp_rows.append({
            "grupo": grupo,
            "tipo": "AAPC",
            "periodo": f"{anos[0]}-{anos[-1]}",
            "valor_pct": res["aapc"],
            "ic_lo": res["aapc_ic_lo"],
            "ic_hi": res["aapc_ic_hi"],
        })
        jp_rows.append({
            "grupo": grupo,
            "tipo": "_selecao",
            "periodo": f"AIC_K0={res['aic_0']}, AIC_K1={res['aic_1']}",
            "valor_pct": None,
            "ic_lo": None,
            "ic_hi": None,
        })
        msg = f"  - {grupo}: K={res['n_joinpoints']}"
        if res["joinpoint_year"]:
            msg += f" (jp={res['joinpoint_year']})"
        msg += f" — AAPC={res['aapc']:+.2f}% [{res['aapc_ic_lo']:+.2f}; {res['aapc_ic_hi']:+.2f}]"
        print(msg)

    pd.DataFrame(jp_rows).to_csv(TAB_DIR / "joinpoint_apc_aapc.csv", index=False, encoding="utf-8")

    # 6. Sensibilidades adicionais (taxa padronizada)
    print("\n[6/7] Análises de sensibilidade complementares...")
    sens_rows = []

    # (i) Só FINAIS (2014-2019)
    longo_fin_3grp = construir_long_format(df_fin, pop, grupos=["macae", "rj_mun", "rj_outro"])
    tab_pad_fin = taxas_padronizadas(longo_fin_3grp)
    for grupo in ["macae", "rj_mun"]:
        sub = tab_pad_fin[tab_pad_fin["grupo"] == grupo]
        sens_rows.append({
            "analise": "Taxa padronizada média (FINAIS 2014-2019)",
            "grupo": grupo,
            "valor": round(sub["taxa_pad_100k"].mean(), 2),
            "n_anos": len(sub),
        })

    # (ii) Só casos novos (TRATAMENTO=1)
    df_novos = df[df["TRATAMENTO"] == "1"]
    longo_novos_3grp = construir_long_format(df_novos, pop, grupos=["macae", "rj_mun", "rj_outro"])
    tab_pad_novos = taxas_padronizadas(longo_novos_3grp)
    for grupo in ["macae", "rj_mun"]:
        sub = tab_pad_novos[tab_pad_novos["grupo"] == grupo]
        sens_rows.append({
            "analise": "Taxa padronizada média (TRATAMENTO=1, caso novo)",
            "grupo": grupo,
            "valor": round(sub["taxa_pad_100k"].mean(), 2),
            "n_anos": len(sub),
        })

    # (iii) Excluindo PPL (POP_LIBER=1)
    df_no_ppl = df[df["POP_LIBER"] != "1"]
    longo_no_ppl_3grp = construir_long_format(df_no_ppl, pop, grupos=["macae", "rj_mun", "rj_outro"])
    tab_pad_no_ppl = taxas_padronizadas(longo_no_ppl_3grp)
    for grupo in ["macae", "rj_mun"]:
        sub = tab_pad_no_ppl[tab_pad_no_ppl["grupo"] == grupo]
        sens_rows.append({
            "analise": "Taxa padronizada média (exclui PPL)",
            "grupo": grupo,
            "valor": round(sub["taxa_pad_100k"].mean(), 2),
            "n_anos": len(sub),
        })

    # Comparação: taxa pad média do período total (referência)
    for grupo in ["macae", "rj_mun"]:
        sub = tab_pad[tab_pad["grupo"] == grupo]
        sens_rows.append({
            "analise": "Taxa padronizada média (REFERÊNCIA — todos os anos, todos os casos)",
            "grupo": grupo,
            "valor": round(sub["taxa_pad_100k"].mean(), 2),
            "n_anos": len(sub),
        })

    pd.DataFrame(sens_rows).to_csv(TAB_DIR / "sensibilidade.csv", index=False, encoding="utf-8")
    print(f"  -> sensibilidade.csv ({len(sens_rows)} linhas)")

    # 7. Figuras
    print("\n[7/7] Gerando figuras...")
    p1 = fig_taxas_padronizadas(tab_pad)
    print(f"  -> {p1.name}")

    for grupo, (anos, taxas, res) in jp_resultados.items():
        cor = {"macae": COR_MACAE, "rj_mun": COR_RJ_MUN, "rj_outro": COR_RJ_OUTRO}[grupo]
        label = {"macae": "Macaé", "rj_mun": "RJ-município", "rj_outro": "RJ-outros"}[grupo]
        p = fig_joinpoint(grupo, anos, taxas, res, cor, label)
        print(f"  -> {p.name}")

    p_forest = fig_irr_forest(tab_irr_full)
    print(f"  -> {p_forest.name}")

    # Sumário final
    print("\n" + "=" * 60)
    print("RESULTADOS PRINCIPAIS — análise inferencial")
    print("=" * 60)
    print(f"Taxa padronizada Macaé 2023:  {tab_pad[(tab_pad['grupo']=='macae')&(tab_pad['ano']==2023)]['taxa_pad_100k'].iloc[0]:.1f}/100k")
    print(f"Taxa padronizada RJ-mun 2023: {tab_pad[(tab_pad['grupo']=='rj_mun')&(tab_pad['ano']==2023)]['taxa_pad_100k'].iloc[0]:.1f}/100k")
    print(f"\nIRR Macaé vs RJ-mun (modelo principal):")
    print(f"   {res_full['irr_macae_vs_rj_mun']:.3f} [IC95% {res_full['ic_lo']:.3f}–{res_full['ic_hi']:.3f}] (p={res_full['p_value']:.2e})")
    for grupo, (_, _, res) in jp_resultados.items():
        print(f"AAPC {grupo:8s}: {res['aapc']:+.2f}% [{res['aapc_ic_lo']:+.2f}; {res['aapc_ic_hi']:+.2f}]")

    print(f"\nConcluído. Outputs em:")
    print(f"  - {TAB_DIR}")
    print(f"  - {FIG_DIR}")


if __name__ == "__main__":
    main()
