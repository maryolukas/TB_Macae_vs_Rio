"""
03_descritivo.py — Análise descritiva

Pipeline:
1. Carrega tb_analitico.parquet (numerador) + populacoes.parquet (denominador POPSVS).
2. Normaliza códigos SINAN (.strip()) — atenção a espaços iniciais em SITUA_ENCE.
3. Gera Tabela 1 (sociodemográficas + clínicas por grupo Macaé vs RJ-mun).
4. Gera tabelas: casos por ano, taxas brutas com IC95% Poisson (Garwood-Fay),
   distribuição de forma clínica, status HIV, desfechos raw, vulnerabilidades.
5. Gera figuras (DPI 300): tendência temporal, taxas brutas, pirâmides etárias,
   forma clínica, missing rate.
6. Outputs em DUAS versões:
   - *_brutos.csv : números completos para análise interna
   - *_pub.csv    : com mask n<5 → "<5" conforme política de privacidade

Saídas em 05_resultados/tabelas/ e 05_resultados/figuras/.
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
from scipy import stats  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")

# =====================================================
# Estilo de figuras
# =====================================================
plt.rcParams.update({
    "font.size": 10,
    "font.family": "DejaVu Sans",
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COR_MACAE = "#C8102E"      # vermelho UFRJ
COR_RJ_MUN = "#003D7A"     # azul institucional
COR_RJ_OUTRO = "#888888"   # cinza benchmark

TAB_DIR = RESULTS_DIR / "tabelas"
FIG_DIR = RESULTS_DIR / "figuras"
TAB_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# Helpers estatísticos
# =====================================================
def taxa_poisson_ic95(casos: int, pop: int, per: int = 100_000) -> tuple[float, float, float]:
    """Taxa de incidência por 100k com IC95% pelo método exato Garwood-Fay.

    Para n=0, lower=0; upper = chi²(0.975, 2)/2 / pop * per.
    """
    if pop is None or pop == 0 or pd.isna(pop):
        return (float("nan"), float("nan"), float("nan"))
    taxa = casos / pop * per
    if casos == 0:
        lower = 0.0
        upper = stats.chi2.ppf(0.975, 2) / 2 / pop * per
    else:
        lower = stats.chi2.ppf(0.025, 2 * casos) / 2 / pop * per
        upper = stats.chi2.ppf(0.975, 2 * (casos + 1)) / 2 / pop * per
    return (taxa, lower, upper)


def fmt_n_pct(n: int, total: int, decimal: int = 1) -> str:
    """Formata "n (%)" com vírgula decimal brasileira e milhares com ponto."""
    if total == 0:
        return f"{n:,} (—)".replace(",", ".")
    pct = n / total * 100
    n_fmt = f"{n:,}".replace(",", ".")
    pct_fmt = f"{pct:.{decimal}f}".replace(".", ",")
    return f"{n_fmt} ({pct_fmt})"


def fmt_taxa(t: float, lo: float, hi: float, decimal: int = 1) -> str:
    """Formata 'taxa [IC95%]'."""
    if pd.isna(t):
        return "—"
    return (
        f"{t:.{decimal}f} [{lo:.{decimal}f}–{hi:.{decimal}f}]".replace(".", ",")
    )


def fmt_continua(serie: pd.Series, decimal: int = 1) -> tuple[str, str]:
    """Retorna (mediana [IQR], média (DP)) formatado em pt-BR."""
    s = serie.dropna()
    if len(s) == 0:
        return ("—", "—")
    med = s.median()
    q1, q3 = s.quantile([0.25, 0.75])
    mean = s.mean()
    sd = s.std()
    med_s = f"{med:.{decimal}f} [{q1:.{decimal}f}–{q3:.{decimal}f}]".replace(".", ",")
    mean_s = f"{mean:.{decimal}f} ({sd:.{decimal}f})".replace(".", ",")
    return (med_s, mean_s)


def aplicar_mask_pub(df: pd.DataFrame, col_n: str = "n", threshold: int = 5) -> pd.DataFrame:
    """Aplica mask n<5 para versão pública. Recebe DataFrame com coluna numérica `col_n`."""
    out = df.copy()
    if col_n in out.columns:
        out[col_n] = out[col_n].apply(
            lambda x: f"<{threshold}" if pd.notna(x) and 0 < x < threshold else x
        )
    return out


# =====================================================
# Carregamento dos dados
# =====================================================
def carregar_dados() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carrega dataset analítico e painel populacional."""
    print("[1/6] Carregando dados...")
    df = pd.read_parquet(DATA_PROC / "tb_analitico.parquet")
    pop = pd.read_parquet(DATA_PROC / "populacoes.parquet")

    # Normalizações importantes (espaços iniciais variam entre anos)
    for col in ["SITUA_ENCE", "FORMA", "CS_SEXO", "HIV", "TRATAMENTO", "CS_RACA",
                "CS_ESCOL_N", "POP_LIBER", "POP_RUA", "POP_SAUDE", "POP_IMIG"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
            # Substitui '' por NaN
            df[col] = df[col].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})

    print(f"  - tb_analitico: {len(df):,} casos × {len(df.columns)} colunas".replace(",", "."))
    print(f"  - populacoes:   {len(pop):,} linhas (POPSVS estratificado)".replace(",", "."))
    print(f"  - Macaé:        {(df['_municipio_grupo']=='macae').sum():,}".replace(",", "."))
    print(f"  - RJ-mun:       {(df['_municipio_grupo']=='rj_mun').sum():,}".replace(",", "."))
    print(f"  - RJ-outro:     {(df['_municipio_grupo']=='rj_outro').sum():,}".replace(",", "."))
    return df, pop


# =====================================================
# Tabela 1 — Características sociodemográficas e clínicas
# =====================================================
def construir_tabela1(df: pd.DataFrame) -> pd.DataFrame:
    """Constrói Tabela 1 comparando Macaé vs RJ-mun.

    Retorna DataFrame com colunas: caracteristica, categoria, macae, rj_mun, n_macae, n_rj.
    """
    print("[2/6] Construindo Tabela 1...")

    macae = df[df["_municipio_grupo"] == "macae"]
    rj = df[df["_municipio_grupo"] == "rj_mun"]
    n_m, n_r = len(macae), len(rj)

    linhas: list[dict] = []

    def add(carac: str, cat: str, n_macae=None, n_rj=None, val_macae: str | None = None, val_rj: str | None = None):
        linhas.append({
            "caracteristica": carac,
            "categoria": cat,
            "macae": val_macae if val_macae is not None else fmt_n_pct(n_macae, n_m),
            "rj_mun": val_rj if val_rj is not None else fmt_n_pct(n_rj, n_r),
            "n_macae_raw": n_macae if n_macae is not None else "",
            "n_rj_raw": n_rj if n_rj is not None else "",
        })

    # ---- Total ----
    add("Total de casos", "", val_macae=f"{n_m:,}".replace(",", "."), val_rj=f"{n_r:,}".replace(",", "."))

    # ---- Sexo ----
    for cod, label in [("M", "Masculino"), ("F", "Feminino"), ("I", "Ignorado")]:
        nm = (macae["CS_SEXO"] == cod).sum()
        nr = (rj["CS_SEXO"] == cod).sum()
        add("Sexo, n (%)", label, n_macae=int(nm), n_rj=int(nr))

    # ---- Idade ----
    med_m, mean_m = fmt_continua(macae["_idade_anos"], decimal=1)
    med_r, mean_r = fmt_continua(rj["_idade_anos"], decimal=1)
    add("Idade (anos)", "Mediana [IQR]", val_macae=med_m, val_rj=med_r)
    add("Idade (anos)", "Média (DP)", val_macae=mean_m, val_rj=mean_r)

    # ---- Faixa etária ----
    faixas = ["<15", "15-24", "25-34", "35-44", "45-54", "55-64", "65+", "ignorado"]
    for f in faixas:
        nm = (macae["_faixa_etaria"] == f).sum()
        nr = (rj["_faixa_etaria"] == f).sum()
        add("Faixa etária, n (%)", f, n_macae=int(nm), n_rj=int(nr))

    # ---- Raça/cor ----
    raca_map = {"1": "Branca", "2": "Preta", "3": "Amarela", "4": "Parda",
                "5": "Indígena", "9": "Ignorado"}
    for cod, label in raca_map.items():
        nm = (macae["CS_RACA"] == cod).sum()
        nr = (rj["CS_RACA"] == cod).sum()
        add("Raça/cor, n (%)", label, n_macae=int(nm), n_rj=int(nr))
    # Dados ausentes (NaN)
    nm_na = macae["CS_RACA"].isna().sum()
    nr_na = rj["CS_RACA"].isna().sum()
    add("Raça/cor, n (%)", "Dados ausentes", n_macae=int(nm_na), n_rj=int(nr_na))

    # ---- Escolaridade (agrupada) ----
    escol_map = {
        "Analfabeto/Fund. incompleto": ["0", "1", "2", "3"],
        "Fundamental completo": ["4"],
        "Médio (inc + completo)": ["5", "6"],
        "Superior (inc + completo)": ["7", "8"],
        "Não se aplica (criança)": ["10"],
        "Ignorado": ["9"],
    }
    for label, codes in escol_map.items():
        nm = macae["CS_ESCOL_N"].isin(codes).sum()
        nr = rj["CS_ESCOL_N"].isin(codes).sum()
        add("Escolaridade, n (%)", label, n_macae=int(nm), n_rj=int(nr))
    nm_na = macae["CS_ESCOL_N"].isna().sum()
    nr_na = rj["CS_ESCOL_N"].isna().sum()
    add("Escolaridade, n (%)", "Dados ausentes", n_macae=int(nm_na), n_rj=int(nr_na))

    # ---- Forma clínica ----
    forma_map = {"1": "Pulmonar", "2": "Extrapulmonar", "3": "Pulmonar + Extra"}
    for cod, label in forma_map.items():
        nm = (macae["FORMA"] == cod).sum()
        nr = (rj["FORMA"] == cod).sum()
        add("Forma clínica, n (%)", label, n_macae=int(nm), n_rj=int(nr))

    # ---- Tipo de tratamento ----
    trat_map = {"1": "Caso novo", "2": "Recidiva", "3": "Reingr. p/ abandono",
                "4": "Não sabe", "5": "Transferência", "6": "Pós-óbito",
                "7": "Mudança Dx", "8": "TB-MDR"}
    for cod, label in trat_map.items():
        nm = (macae["TRATAMENTO"] == cod).sum()
        nr = (rj["TRATAMENTO"] == cod).sum()
        add("Tipo de entrada, n (%)", label, n_macae=int(nm), n_rj=int(nr))

    # ---- HIV ----
    hiv_map = {"1": "Positivo", "2": "Negativo", "3": "Em andamento",
               "4": "Não realizado", "9": "Ignorado"}
    for cod, label in hiv_map.items():
        nm = (macae["HIV"] == cod).sum()
        nr = (rj["HIV"] == cod).sum()
        add("HIV, n (%)", label, n_macae=int(nm), n_rj=int(nr))
    nm_na = macae["HIV"].isna().sum()
    nr_na = rj["HIV"].isna().sum()
    add("HIV, n (%)", "Dados ausentes", n_macae=int(nm_na), n_rj=int(nr_na))

    # ---- Populações vulneráveis ----
    for col, label in [("POP_LIBER", "Privados de liberdade"),
                       ("POP_RUA", "Situação de rua"),
                       ("POP_SAUDE", "Profissional de saúde"),
                       ("POP_IMIG", "Imigrante")]:
        if col in macae.columns:
            nm = (macae[col] == "1").sum()
            nr = (rj[col] == "1").sum()
            add("Vulnerabilidades, n (%)", label, n_macae=int(nm), n_rj=int(nr))

    # ---- Diagnóstico ----
    for col, label in [("BACILOSC_E", "Baciloscopia 1ª amostra positiva"),
                       ("CULTURA_ES", "Cultura escarro positiva"),
                       ("TEST_MOLEC", "TRM-TB positivo")]:
        if col in macae.columns:
            nm = (macae[col].astype(str).str.strip() == "1").sum()
            nr = (rj[col].astype(str).str.strip() == "1").sum()
            add("Diagnóstico, n (%)", label, n_macae=int(nm), n_rj=int(nr))

    return pd.DataFrame(linhas)


# =====================================================
# Casos por ano e taxas brutas
# =====================================================
def tabela_casos_por_ano(df: pd.DataFrame) -> pd.DataFrame:
    """Matriz ano × grupo (casos novos)."""
    print("[3/6] Casos por ano e taxas brutas...")
    ct = (
        df.groupby(["_ano_notif", "_municipio_grupo"], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(index=ANOS_ESTUDO, fill_value=0)
        .rename_axis(index="ano", columns=None)
        .reset_index()
    )
    # Ordem das colunas
    cols = ["ano"] + [c for c in ["macae", "rj_mun", "rj_outro"] if c in ct.columns]
    ct = ct[cols]
    ct["total_RJ"] = ct[[c for c in cols if c != "ano"]].sum(axis=1)
    return ct


def tabela_taxas_brutas(df: pd.DataFrame, pop_total: pd.DataFrame) -> pd.DataFrame:
    """Taxa bruta por 100k por ano por grupo, com IC95% Poisson (Garwood-Fay)."""
    casos = (
        df.groupby(["_ano_notif", "_municipio_grupo"], observed=True)
        .size()
        .rename("casos")
        .reset_index()
        .rename(columns={"_ano_notif": "ano", "_municipio_grupo": "grupo"})
    )
    pop = (
        pop_total.groupby(["ano", "grupo"], observed=True)["populacao"]
        .sum()
        .reset_index()
    )
    df_taxa = casos.merge(pop, on=["ano", "grupo"], how="left")

    df_taxa["taxa_100k"], df_taxa["ic_lo"], df_taxa["ic_hi"] = zip(
        *df_taxa.apply(lambda r: taxa_poisson_ic95(int(r["casos"]), int(r["populacao"])), axis=1)
    )
    df_taxa["taxa_fmt"] = df_taxa.apply(
        lambda r: fmt_taxa(r["taxa_100k"], r["ic_lo"], r["ic_hi"]), axis=1
    )
    df_taxa = df_taxa.sort_values(["grupo", "ano"]).reset_index(drop=True)
    return df_taxa


# =====================================================
# Distribuições secundárias
# =====================================================
def tabela_forma_clinica(df: pd.DataFrame) -> pd.DataFrame:
    """Distribuição de forma clínica por grupo."""
    forma_map = {"1": "Pulmonar", "2": "Extrapulmonar", "3": "Pulmonar + Extra"}
    df = df.copy()
    df["forma_label"] = df["FORMA"].map(forma_map).fillna("Outros/Ign")
    ct = (
        df.groupby(["_municipio_grupo", "forma_label"], observed=True)
        .size()
        .unstack(fill_value=0)
    )
    ct["Total"] = ct.sum(axis=1)
    for col in ct.columns:
        if col != "Total":
            ct[f"{col}_%"] = (ct[col] / ct["Total"] * 100).round(1)
    return ct.reset_index()


def tabela_hiv_status(df: pd.DataFrame) -> pd.DataFrame:
    """Status HIV — incluindo missing como categoria explícita."""
    hiv_map = {"1": "Positivo", "2": "Negativo", "3": "Em andamento",
               "4": "Não realizado", "9": "Ignorado"}
    df = df.copy()
    df["hiv_label"] = df["HIV"].map(hiv_map).fillna("Dados ausentes")
    ct = (
        df.groupby(["_municipio_grupo", "hiv_label"], observed=True)
        .size()
        .unstack(fill_value=0)
    )
    ct["Total"] = ct.sum(axis=1)
    # % de HIV+ restringindo a "Positivo + Negativo" (excluindo Ign/Não realizado/Dados ausentes)
    if "Positivo" in ct.columns and "Negativo" in ct.columns:
        ct["%_HIV+_entre_testados"] = (
            ct["Positivo"] / (ct["Positivo"] + ct["Negativo"]) * 100
        ).round(1)
    return ct.reset_index()


def tabela_desfechos_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Distribuição de SITUA_ENCE conforme dicionário oficial PNCT.

    Códigos validados duplamente:
      (a) Cross-check vs SIM-DO confirmou "3" = Óbito por TB.
      (b) Mediana de dias DT_NOTIFIC→DT_ENCERRA bate com interpretação clínica
          de todos os 10 códigos (cód 1=193 dias≈6 meses tratamento; cód 3=13 dias;
          cód 10=89 dias).
    """
    label_map = {
        "0": "0 — Em tratamento (sem encerramento)",
        "1": "1 — Cura",
        "2": "2 — Abandono",
        "3": "3 — Óbito por TB",
        "4": "4 — Óbito por outras causas",
        "5": "5 — Transferência",
        "6": "6 — Mudança de diagnóstico",
        "7": "7 — TB-DR / TB-MR",
        "8": "8 — Mudança de esquema",
        "9": "9 — Falência",
        "10": "10 — Abandono primário",
    }
    sub = df.copy()
    sub["_sit_norm"] = sub["SITUA_ENCE"].astype(str).str.strip()
    sub["_sit_label"] = sub["_sit_norm"].map(label_map).fillna(
        sub["_sit_norm"].apply(lambda x: f"{x} — [não documentado]")
    )

    ct = (
        sub.groupby(["_municipio_grupo", "_sit_label"], observed=True)
        .size()
        .unstack(fill_value=0)
    )
    ct["Total"] = ct.sum(axis=1)
    # Percentuais por grupo
    pct = ct.iloc[:, :-1].div(ct["Total"], axis=0) * 100
    pct.columns = [f"{c} (%)" for c in pct.columns]
    out = pd.concat([ct, pct.round(2)], axis=1)
    return out.reset_index()


def tabela_obitos_dupla_fonte(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-check óbitos por TB: SIM-DO (CID A15-A19) vs SINAN (SITUA_ENCE=3).

    Carrega o resumo da validação `_validacao_situa_ence_anoaano.csv` se existir.
    """
    val_path = DATA_PROC / "_validacao_situa_ence_anoaano.csv"
    if not val_path.exists():
        return pd.DataFrame()
    val = pd.read_csv(val_path)
    sub = val[val["codigo"] == 3][["ano", "macae_sim", "macae_sinan",
                                    "macae_diff", "rj_sim", "rj_sinan", "rj_diff"]]
    sub = sub.rename(columns={
        "macae_sim": "Macaé SIM (A15-A19)",
        "macae_sinan": "Macaé SINAN (SITUA_ENCE=3)",
        "macae_diff": "Δ Macaé",
        "rj_sim": "RJ-mun SIM (A15-A19)",
        "rj_sinan": "RJ-mun SINAN (SITUA_ENCE=3)",
        "rj_diff": "Δ RJ-mun",
    })
    return sub.reset_index(drop=True)


def tabela_missing_rate(df: pd.DataFrame) -> pd.DataFrame:
    """Missing rate por variável-chave por grupo."""
    vars_chave = ["CS_SEXO", "_idade_anos", "CS_RACA", "CS_ESCOL_N", "FORMA",
                  "HIV", "AGRAVAIDS", "AGRAVALCOO", "AGRAVDIABE", "AGRAVDROGA",
                  "AGRAVTABAC", "BACILOSC_E", "CULTURA_ES", "TEST_MOLEC",
                  "POP_LIBER", "POP_RUA", "POP_SAUDE"]
    grupos = ["macae", "rj_mun", "rj_outro"]

    rows: list[dict] = []
    for var in vars_chave:
        if var not in df.columns:
            continue
        row = {"variavel": var}
        for g in grupos:
            sub = df[df["_municipio_grupo"] == g]
            if len(sub) == 0:
                row[f"{g}_missing_pct"] = float("nan")
                continue
            s = sub[var]
            if var == "_idade_anos":
                miss = s.isna().sum()
            else:
                # Inclui NaN + códigos de Ignorado ("9", "I", "")
                miss = s.isna().sum() + (s.astype(str).isin(["9", "I", ""])).sum()
            row[f"{g}_missing_pct"] = round(miss / len(sub) * 100, 1)
        rows.append(row)
    return pd.DataFrame(rows)


# =====================================================
# Figuras
# =====================================================
def fig_casos_por_ano(ct: pd.DataFrame) -> Path:
    """Figura 1: casos por ano em Macaé vs RJ-mun (dois eixos)."""
    fig, ax1 = plt.subplots(figsize=(8, 4.5))

    ax1.plot(ct["ano"], ct["macae"], "o-", color=COR_MACAE, label="Macaé", linewidth=2)
    ax1.set_xlabel("Ano de notificação")
    ax1.set_ylabel("Casos — Macaé", color=COR_MACAE)
    ax1.tick_params(axis="y", labelcolor=COR_MACAE)
    ax1.set_xticks(ANOS_ESTUDO)
    ax1.grid(True, alpha=0.3, linestyle="--")

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(ct["ano"], ct["rj_mun"], "s-", color=COR_RJ_MUN, label="RJ-município", linewidth=2)
    ax2.set_ylabel("Casos — RJ-município", color=COR_RJ_MUN)
    ax2.tick_params(axis="y", labelcolor=COR_RJ_MUN)

    fig.suptitle("Casos novos de tuberculose, 2014-2023", y=1.02, fontsize=12, weight="bold")
    fig.tight_layout()

    p = FIG_DIR / "01_casos_por_ano.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_taxas_brutas(df_taxa: pd.DataFrame) -> Path:
    """Figura 2: taxas brutas anuais com IC95%."""
    fig, ax = plt.subplots(figsize=(8, 5))

    for grupo, cor, label, marker in [
        ("macae", COR_MACAE, "Macaé", "o"),
        ("rj_mun", COR_RJ_MUN, "RJ-município", "s"),
        ("rj_outro", COR_RJ_OUTRO, "RJ-outros municípios", "^"),
    ]:
        sub = df_taxa[df_taxa["grupo"] == grupo].sort_values("ano")
        if sub.empty:
            continue
        ax.plot(sub["ano"], sub["taxa_100k"], marker + "-", color=cor, label=label, linewidth=2)
        ax.fill_between(sub["ano"], sub["ic_lo"], sub["ic_hi"], color=cor, alpha=0.15)

    ax.set_xlabel("Ano de notificação")
    ax.set_ylabel("Taxa bruta por 100.000 habitantes")
    ax.set_title("Taxa bruta de incidência de tuberculose, 2014-2023\n(IC 95% Poisson; denominador POPSVS)",
                 fontsize=12, weight="bold")
    ax.set_xticks(ANOS_ESTUDO)
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(loc="best", frameon=False)
    fig.tight_layout()

    p = FIG_DIR / "02_taxas_brutas_anuais.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_piramides(df: pd.DataFrame) -> Path:
    """Figura 3: pirâmides etárias (Macaé + RJ-mun) agregando 2014-2023."""
    faixas_ordem = ["<15", "15-24", "25-34", "35-44", "45-54", "55-64", "65+"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)

    for ax, grupo, cor, titulo in [
        (axes[0], "macae", COR_MACAE, "Macaé"),
        (axes[1], "rj_mun", COR_RJ_MUN, "RJ-município"),
    ]:
        sub = df[df["_municipio_grupo"] == grupo]
        n_total = len(sub)
        m = sub[sub["CS_SEXO"] == "M"].groupby("_faixa_etaria", observed=True).size().reindex(faixas_ordem, fill_value=0)
        f = sub[sub["CS_SEXO"] == "F"].groupby("_faixa_etaria", observed=True).size().reindex(faixas_ordem, fill_value=0)

        # % dentro do grupo
        m_pct = m / n_total * 100
        f_pct = f / n_total * 100

        y = np.arange(len(faixas_ordem))
        ax.barh(y, -m_pct.values, color=cor, alpha=0.85, label="Masculino", edgecolor="white")
        ax.barh(y, f_pct.values, color=cor, alpha=0.45, label="Feminino", edgecolor="white")

        ax.set_yticks(y)
        ax.set_yticklabels(faixas_ordem)
        ax.set_xlabel("% do total de casos")
        ax.set_title(f"{titulo} (n={n_total:,})".replace(",", "."), fontsize=11, weight="bold")
        ax.axvline(0, color="black", linewidth=0.5)
        ax.grid(True, alpha=0.3, linestyle="--", axis="x")

        # Anota M/F nos topos
        max_abs = max(m_pct.max(), f_pct.max())
        ax.set_xlim(-max_abs * 1.15, max_abs * 1.15)
        ax.text(-max_abs * 0.95, len(faixas_ordem) - 0.3, "M", fontsize=11, weight="bold", color=cor)
        ax.text(max_abs * 0.9, len(faixas_ordem) - 0.3, "F", fontsize=11, weight="bold", color=cor)

        # Formato eixo X em valores absolutos (esconder sinal negativo)
        ax.set_xticklabels([f"{abs(int(t))}" for t in ax.get_xticks()])

    fig.suptitle("Pirâmide etária — casos de tuberculose, 2014-2023", y=1.02,
                 fontsize=13, weight="bold")
    fig.tight_layout()

    p = FIG_DIR / "03_piramides_etarias.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_forma_clinica(df: pd.DataFrame) -> Path:
    """Figura 4: distribuição de forma clínica por grupo."""
    forma_map = {"1": "Pulmonar", "2": "Extrapulmonar", "3": "Pulm + Extra"}
    df = df.copy()
    df["forma_label"] = df["FORMA"].map(forma_map).fillna("Outros/Ign")

    grupos = ["macae", "rj_mun", "rj_outro"]
    labels = ["Macaé", "RJ-mun", "RJ-outro"]
    categorias = ["Pulmonar", "Extrapulmonar", "Pulm + Extra", "Outros/Ign"]
    cores = ["#1f77b4", "#ff7f0e", "#2ca02c", "#7f7f7f"]

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(grupos))
    width = 0.2
    for i, cat in enumerate(categorias):
        vals = []
        for g in grupos:
            sub = df[df["_municipio_grupo"] == g]
            n = (sub["forma_label"] == cat).sum()
            vals.append(n / len(sub) * 100 if len(sub) > 0 else 0)
        ax.bar(x + (i - 1.5) * width, vals, width, label=cat, color=cores[i], edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("% dos casos")
    ax.set_title("Distribuição da forma clínica de tuberculose, 2014-2023",
                 fontsize=12, weight="bold")
    ax.legend(loc="best", frameon=False)
    ax.grid(True, alpha=0.3, linestyle="--", axis="y")
    fig.tight_layout()

    p = FIG_DIR / "04_forma_clinica.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_missing_heatmap(tab_miss: pd.DataFrame) -> Path:
    """Figura 5: heatmap simples de missing rate por variável × grupo."""
    cols_grupos = [c for c in tab_miss.columns if c.endswith("_missing_pct")]
    grupos_label = [c.replace("_missing_pct", "") for c in cols_grupos]

    data = tab_miss.set_index("variavel")[cols_grupos].values
    fig, ax = plt.subplots(figsize=(6, max(4, len(tab_miss) * 0.3)))
    im = ax.imshow(data, cmap="OrRd", aspect="auto", vmin=0, vmax=50)

    ax.set_xticks(range(len(grupos_label)))
    ax.set_xticklabels(grupos_label, rotation=0)
    ax.set_yticks(range(len(tab_miss)))
    ax.set_yticklabels(tab_miss["variavel"].tolist())

    # Anota valores
    for i in range(len(tab_miss)):
        for j in range(len(grupos_label)):
            v = data[i, j]
            if pd.notna(v):
                ax.text(j, i, f"{v:.1f}", ha="center", va="center",
                        color="white" if v > 25 else "black", fontsize=8)

    cbar = fig.colorbar(im, ax=ax, shrink=0.7)
    cbar.set_label("% de dados ausentes", rotation=270, labelpad=15)
    ax.set_title("Dados ausentes (NaN + códigos 'Ignorado') por variável e grupo",
                 fontsize=11, weight="bold")
    fig.tight_layout()

    p = FIG_DIR / "05_missing_rate.png"
    fig.savefig(p)
    plt.close(fig)
    return p


# =====================================================
# Pipeline principal
# =====================================================
def main():
    print("\n" + "=" * 60)
    print("Análise descritiva — 03_descritivo.py")
    print("=" * 60)

    # 1. Carregar
    df, pop = carregar_dados()

    # Populações totais por ano × grupo (agrega sexo + idade)
    pop_total = (
        pop.groupby(["ano", "grupo"], observed=True)["populacao"]
        .sum()
        .reset_index()
    )
    pop_total.to_csv(TAB_DIR / "_populacao_total_por_grupo_ano.csv", index=False, encoding="utf-8")

    # 2. Tabela 1
    tab1 = construir_tabela1(df)
    tab1_pub = tab1.copy()
    # Mask <5 nas colunas n_raw + na string macae/rj_mun quando aplicável
    for idx, row in tab1.iterrows():
        for grupo_col, raw_col in [("macae", "n_macae_raw"), ("rj_mun", "n_rj_raw")]:
            raw = row[raw_col]
            if isinstance(raw, int) and 0 < raw < 5:
                tab1_pub.at[idx, grupo_col] = "<5"
    tab1.to_csv(TAB_DIR / "tabela1_brutos.csv", index=False, encoding="utf-8")
    tab1_pub.drop(columns=["n_macae_raw", "n_rj_raw"]).to_csv(
        TAB_DIR / "tabela1_publicacao.csv", index=False, encoding="utf-8"
    )
    print(f"  -> tabela1_brutos.csv + tabela1_publicacao.csv ({len(tab1)} linhas)")

    # 3. Casos por ano
    ct_ano = tabela_casos_por_ano(df)
    ct_ano.to_csv(TAB_DIR / "casos_por_ano_grupo.csv", index=False, encoding="utf-8")
    print(f"  -> casos_por_ano_grupo.csv ({len(ct_ano)} anos)")

    # 4. Taxas brutas
    df_taxa = tabela_taxas_brutas(df, pop)
    df_taxa.to_csv(TAB_DIR / "taxas_brutas_anuais.csv", index=False, encoding="utf-8")
    # Versão para publicação com mask
    df_taxa_pub = df_taxa.copy()
    df_taxa_pub.loc[df_taxa_pub["casos"] < 5, "casos"] = "<5"
    df_taxa_pub.loc[df_taxa_pub["casos"] == "<5", ["taxa_100k", "ic_lo", "ic_hi", "taxa_fmt"]] = "—"
    df_taxa_pub.to_csv(TAB_DIR / "taxas_brutas_anuais_pub.csv", index=False, encoding="utf-8")
    print(f"  -> taxas_brutas_anuais.csv ({len(df_taxa)} linhas)")

    # 5. Distribuições secundárias
    tab_forma = tabela_forma_clinica(df)
    tab_forma.to_csv(TAB_DIR / "distribuicao_forma_clinica.csv", index=False, encoding="utf-8")
    print(f"  -> distribuicao_forma_clinica.csv")

    tab_hiv = tabela_hiv_status(df)
    tab_hiv.to_csv(TAB_DIR / "hiv_status.csv", index=False, encoding="utf-8")
    print(f"  -> hiv_status.csv")

    tab_desf = tabela_desfechos_raw(df)
    tab_desf.to_csv(TAB_DIR / "desfechos_raw.csv", index=False, encoding="utf-8")
    print(f"  -> desfechos_raw.csv (rotulado; '3' validado vs SIM)")

    tab_obitos = tabela_obitos_dupla_fonte(df)
    if not tab_obitos.empty:
        tab_obitos.to_csv(TAB_DIR / "obitos_dupla_fonte_sim_sinan.csv",
                          index=False, encoding="utf-8")
        print(f"  -> obitos_dupla_fonte_sim_sinan.csv (cross-check SIM × SINAN)")

    tab_miss = tabela_missing_rate(df)
    tab_miss.to_csv(TAB_DIR / "missing_rate.csv", index=False, encoding="utf-8")
    print(f"  -> missing_rate.csv")

    # 6. Figuras
    print("[4/6] Gerando figuras...")
    p1 = fig_casos_por_ano(ct_ano)
    print(f"  -> {p1.name}")
    p2 = fig_taxas_brutas(df_taxa)
    print(f"  -> {p2.name}")
    p3 = fig_piramides(df)
    print(f"  -> {p3.name}")
    p4 = fig_forma_clinica(df)
    print(f"  -> {p4.name}")
    p5 = fig_missing_heatmap(tab_miss)
    print(f"  -> {p5.name}")

    # 7. Resumo executivo
    print("\n[5/6] Resumo executivo:")
    casos_m = (df["_municipio_grupo"] == "macae").sum()
    casos_r = (df["_municipio_grupo"] == "rj_mun").sum()
    pop_m_2023 = pop_total[(pop_total["grupo"] == "macae") & (pop_total["ano"] == 2023)]["populacao"].iloc[0]
    pop_r_2023 = pop_total[(pop_total["grupo"] == "rj_mun") & (pop_total["ano"] == 2023)]["populacao"].iloc[0]
    casos_m_2023 = ((df["_municipio_grupo"] == "macae") & (df["_ano_notif"] == 2023)).sum()
    casos_r_2023 = ((df["_municipio_grupo"] == "rj_mun") & (df["_ano_notif"] == 2023)).sum()
    t_m, lo_m, hi_m = taxa_poisson_ic95(int(casos_m_2023), int(pop_m_2023))
    t_r, lo_r, hi_r = taxa_poisson_ic95(int(casos_r_2023), int(pop_r_2023))
    print(f"  - Casos totais 2014-2023: Macaé={casos_m}, RJ-mun={casos_r:,}".replace(",", "."))
    print(f"  - Taxa bruta 2023 — Macaé:  {t_m:.1f}/100k [IC95% {lo_m:.1f}–{hi_m:.1f}]")
    print(f"  - Taxa bruta 2023 — RJ-mun: {t_r:.1f}/100k [IC95% {lo_r:.1f}–{hi_r:.1f}]")

    print(f"\n[6/6] Concluído. Outputs em:")
    print(f"  - {TAB_DIR}")
    print(f"  - {FIG_DIR}")


if __name__ == "__main__":
    main()
