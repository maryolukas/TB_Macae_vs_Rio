"""
12_gerar_figuras.py — Renderiza TODAS as figuras do estudo em matplotlib com um
padrão estético coeso de publicação, **parametrizado por idioma** (PT por padrão;
EN com `en`). Cada figura é salva em três formatos, sob a pasta do idioma:

  05_resultados/figuras/PT/SVG/Figura_N_*.svg   (e PDF/, PNG/)   -> português
  05_resultados/figuras/EN/SVG/Figura_N_*.svg   (e PDF/, PNG/)   -> inglês

SVG e PDF são vetoriais (qualidade de publicação); PNG (300 dpi) é rasterizado.

Uso:
  python 04_codigo/12_gerar_figuras.py        # PT (padrão)
  python 04_codigo/12_gerar_figuras.py en     # EN
  python 04_codigo/12_gerar_figuras.py en F5  # só a Figura 5 em EN

Diferenças PT/EN: todos os rótulos textuais (dicionário STRINGS[lang]) e o
**separador decimal** (vírgula em PT, ponto em EN). Os dados-fonte (CSV/parquet)
são neutros — só o texto muda.

  F1 casos/ano (Macaé eixo esq.; RJ-mun e demais eixo dir.)  <- casos_por_ano_grupo.csv
  F2 pirâmides etárias (2 painéis, M/F)                       <- tb_analitico.parquet *
  F3 forma clínica (barras agrupadas)                         <- distribuicao_forma_clinica.csv
  F4 taxas brutas (linha + banda IC95%)                       <- taxas_brutas_anuais_pub.csv
  F5 taxas padronizadas (linha + banda IC95%)                 <- taxas_padronizadas_who.csv
  F6 FOREST PLOT do IRR (metanálise: ponto+IC, ref. em 1)     <- irr_macae_vs_rj.csv
  F7 joinpoint (observado + ajuste log-linear, 3 grupos)      <- joinpoint_fit_*.csv
  F8 heatmap de faltantes (colormap + colorbar + valores)     <- missing_rate.csv

* F2 lê os microdados nível-indivíduo (`tb_analitico.parquet`), que ficam no pacote
  de ACESSO RESTRITO; no pacote público as figuras já vêm pré-geradas.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter

_args = [a for a in sys.argv[1:]]
LANG = "en" if any(a.lower() == "en" for a in _args) else "pt"
_only = [a.upper() for a in _args if a.upper().startswith("F") and a[1:].isdigit()]
ONLY = _only or None

ROOT = Path(__file__).resolve().parent.parent
TAB = ROOT / "05_resultados" / "tabelas"
PARQUET = ROOT / "03_dados" / "processados" / "tb_analitico.parquet"
_LANGDIR = "PT" if LANG == "pt" else "EN"
OUT_SVG = ROOT / "05_resultados" / "figuras" / _LANGDIR / "SVG"
OUT_PDF = ROOT / "05_resultados" / "figuras" / _LANGDIR / "PDF"
OUT_PNG = ROOT / "05_resultados" / "figuras" / _LANGDIR / "PNG"
for d in (OUT_SVG, OUT_PDF, OUT_PNG):
    d.mkdir(parents=True, exist_ok=True)

DEC = "," if LANG == "pt" else "."   # separador decimal dependente do idioma

# Fn -> sufixo do nome de arquivo (Figura_N_<sufixo>)
FIG_SUFFIX = {
    1: "casos_por_ano", 2: "piramides_etarias", 3: "forma_clinica", 4: "taxas_brutas",
    5: "taxas_padronizadas_who", 6: "forest_irr", 7: "joinpoint", 8: "heatmap_faltantes",
}

# ----------------------------------------------------------------------------- #
# Paleta e estilo coeso
# ----------------------------------------------------------------------------- #
MAC = "#C8102E"      # Macaé — vermelho carmim
RJ = "#13407A"       # Rio de Janeiro-município — azul-marinho
OUT = "#8A8F98"      # Demais RJ — cinza médio
INK = "#1A1A1A"      # texto principal
GRID = "#D8DCE2"     # gridlines
SOFT = "#5B6168"     # texto secundário
M_SEXO = "#34699A"   # masculino (pirâmide)
F_SEXO = "#B5546E"   # feminino (pirâmide)

FONT = "Arial" if "Arial" in {f.name for f in fm.fontManager.ttflist} else "DejaVu Sans"

plt.rcParams.update({
    "font.family": FONT,
    "font.size": 10.5,
    "text.color": INK,
    "axes.edgecolor": "#9AA0A6",
    "axes.linewidth": 0.9,
    "axes.labelcolor": INK,
    "axes.labelsize": 11,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.titlecolor": "#10243E",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": SOFT,
    "ytick.color": SOFT,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.5,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "axes.unicode_minus": False,
})

# ----------------------------------------------------------------------------- #
# Dicionário bilíngue de textos
# ----------------------------------------------------------------------------- #
STRINGS = {
    "pt": {
        "g_macae": "Macaé", "g_rjmun": "Rio de Janeiro-município", "g_rjoutro": "Demais RJ",
        "year_notif": "Ano de notificação",
        "pct_cases": "% dos casos",
        "f1_title": "Volume anual de casos de tuberculose por grupo",
        "f1_ylabel_mac": "Casos — Macaé",
        "f1_ylabel_rj": "Casos — RJ-município e demais RJ",
        "f1_leg_mac": "Macaé (eixo esq.)",
        "f1_leg_rjmun": "Rio de Janeiro-município (eixo dir.)",
        "f1_leg_rjoutro": "Demais RJ (eixo dir.)",
        "f2_male": "Masculino", "f2_female": "Feminino",
        "f2_ylabel": "Faixa etária (anos)",
        "f2_suptitle": "Estrutura etária por sexo (% dos casos; masculino à esquerda)",
        "f3_formas": ["Pulmonar", "Extrapulmonar", "Pulmonar +\nExtrapulmonar"],
        "f3_title": "Distribuição da forma clínica de tuberculose",
        "serie_ylabel": "Taxa por 100.000 habitantes",
        "f4_title": "Taxas brutas de incidência (IC95% Poisson)",
        "f5_title": "Taxas padronizadas por idade (OMS 2000–2025)",
        "f6_xlabel": "IRR (escala logarítmica) — Macaé vs Rio de Janeiro-município",
        "f6_title": "Forest plot do IRR — Macaé vs Rio de Janeiro-município",
        "f6_colhead": "IRR  [IC 95%]",
        "f6_labels": {
            "Bruto": "Bruto (sem ajuste)",
            "Ajustado por idade + sexo": "Ajustado: idade + sexo",
            "Ajustado por idade + sexo + ano": "Ajustado: idade + sexo + ano",
            "Ajustado, exclui PPL": "Exclui PPL",
            "Ajustado, só FINAIS (2014-2019)": "Apenas bases FINAIS (2014–2019)",
            "Ajustado, só TRATAMENTO=1 (caso novo)": "Apenas casos novos",
        },
        "f7_title": "Tendência temporal — regressão de Joinpoint (taxas padronizadas)",
        "f7_ylabel": "Taxa padronizada por 100.000 hab.",
        "f7_annot": "ponto de inflexão\nMacaé (2018)",
        "f7_obs": "observado", "f7_fit": "tendência (ajuste)",
        "f8_colhead": ["Macaé", "Rio de Janeiro-\nmunicípio", "Demais RJ"],
        "f8_cbar": "% de valores faltantes",
        "f8_title": "Proporção de valores faltantes por variável e grupo",
        "f8_varlabel": {
            "CS_SEXO": "Sexo", "_idade_anos": "Idade", "CS_RACA": "Raça/cor",
            "CS_ESCOL_N": "Escolaridade", "FORMA": "Forma clínica",
            "HIV": "Sorologia para HIV (resultado)", "AGRAVAIDS": "Coinfecção HIV/aids (campo)",
            "AGRAVALCOO": "Alcoolismo", "AGRAVDIABE": "Diabetes",
            "AGRAVDROGA": "Uso de drogas ilícitas", "AGRAVTABAC": "Tabagismo",
            "BACILOSC_E": "Baciloscopia de escarro", "CULTURA_ES": "Cultura de escarro",
            "TEST_MOLEC": "Teste rápido molecular (TRM-TB)",
            "POP_LIBER": "População privada de liberdade",
            "POP_RUA": "População em situação de rua", "POP_SAUDE": "Profissional de saúde",
        },
    },
    "en": {
        "g_macae": "Macaé", "g_rjmun": "Rio de Janeiro municipality", "g_rjoutro": "Other RJ municipalities",
        "year_notif": "Year of notification",
        "pct_cases": "% of cases",
        "f1_title": "Annual volume of tuberculosis cases by group",
        "f1_ylabel_mac": "Cases — Macaé",
        "f1_ylabel_rj": "Cases — RJ municipality and other RJ",
        "f1_leg_mac": "Macaé (left axis)",
        "f1_leg_rjmun": "Rio de Janeiro municipality (right axis)",
        "f1_leg_rjoutro": "Other RJ municipalities (right axis)",
        "f2_male": "Male", "f2_female": "Female",
        "f2_ylabel": "Age group (years)",
        "f2_suptitle": "Age structure by sex (% of cases; males on the left)",
        "f3_formas": ["Pulmonary", "Extrapulmonary", "Pulmonary +\nextrapulmonary"],
        "f3_title": "Distribution of the clinical form of tuberculosis",
        "serie_ylabel": "Rate per 100,000 population",
        "f4_title": "Crude incidence rates (95% CI, Poisson)",
        "f5_title": "Age-standardized rates (WHO 2000–2025)",
        "f6_xlabel": "IRR (log scale) — Macaé vs Rio de Janeiro municipality",
        "f6_title": "Forest plot of the IRR — Macaé vs Rio de Janeiro municipality",
        "f6_colhead": "IRR  [95% CI]",
        "f6_labels": {
            "Bruto": "Crude (unadjusted)",
            "Ajustado por idade + sexo": "Adjusted: age + sex",
            "Ajustado por idade + sexo + ano": "Adjusted: age + sex + year",
            "Ajustado, exclui PPL": "Excluding incarcerated",
            "Ajustado, só FINAIS (2014-2019)": "Final databases only (2014–2019)",
            "Ajustado, só TRATAMENTO=1 (caso novo)": "New cases only",
        },
        "f7_title": "Temporal trend — Joinpoint regression (standardized rates)",
        "f7_ylabel": "Standardized rate per 100,000 population",
        "f7_annot": "joinpoint\nMacaé (2018)",
        "f7_obs": "observed", "f7_fit": "trend (fit)",
        "f8_colhead": ["Macaé", "Rio de Janeiro\nmunicipality", "Other RJ"],
        "f8_cbar": "% of missing values",
        "f8_title": "Proportion of missing values by variable and group",
        "f8_varlabel": {
            "CS_SEXO": "Sex", "_idade_anos": "Age", "CS_RACA": "Race/skin color",
            "CS_ESCOL_N": "Education", "FORMA": "Clinical form",
            "HIV": "HIV serology (result)", "AGRAVAIDS": "HIV/AIDS co-infection (field)",
            "AGRAVALCOO": "Alcoholism", "AGRAVDIABE": "Diabetes",
            "AGRAVDROGA": "Illicit drug use", "AGRAVTABAC": "Smoking",
            "BACILOSC_E": "Sputum smear microscopy", "CULTURA_ES": "Sputum culture",
            "TEST_MOLEC": "Rapid molecular test (Xpert MTB/RIF)",
            "POP_LIBER": "Incarcerated population",
            "POP_RUA": "Homeless population", "POP_SAUDE": "Healthcare worker",
        },
    },
}
STR = STRINGS[LANG]

GRUPOS = [("macae", STR["g_macae"], MAC), ("rj_mun", STR["g_rjmun"], RJ),
          ("rj_outro", STR["g_rjoutro"], OUT)]


def _num(x, d=3):
    return f"{x:.{d}f}".replace(".", DEC)


def save(fig, name):
    n = int(name[1:])
    base = f"Figura_{n}_{FIG_SUFFIX[n]}"
    fig.savefig(OUT_SVG / f"{base}.svg", format="svg", bbox_inches="tight")
    fig.savefig(OUT_PDF / f"{base}.pdf", format="pdf", bbox_inches="tight")
    fig.savefig(OUT_PNG / f"{base}.png", format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  {base}: svg+pdf+png OK", flush=True)


def style_axes(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, width=0.8)


# ----------------------------------------------------------------------------- #
# F1 — casos por ano (eixo duplo)
# ----------------------------------------------------------------------------- #
def fig_F1():
    d = pd.read_csv(TAB / "casos_por_ano_grupo.csv")
    anos = d["ano"].astype(int).tolist()
    fig, axL = plt.subplots(figsize=(7.2, 4.0))
    axR = axL.twinx()
    axR.spines["top"].set_visible(False)

    lL, = axL.plot(anos, d["macae"], color=MAC, lw=2.0, marker="o", ms=5.5,
                   mec="white", mew=0.8, label=STR["f1_leg_mac"], zorder=5)
    lR1, = axR.plot(anos, d["rj_mun"], color=RJ, lw=2.0, marker="s", ms=5.0,
                    mec="white", mew=0.8, label=STR["f1_leg_rjmun"], zorder=4)
    lR2, = axR.plot(anos, d["rj_outro"], color=OUT, lw=2.0, marker="^", ms=5.0,
                    mec="white", mew=0.8, label=STR["f1_leg_rjoutro"], zorder=3)

    axL.set_title(STR["f1_title"])
    axL.set_xlabel(STR["year_notif"])
    axL.set_ylabel(STR["f1_ylabel_mac"], color=MAC)
    axR.set_ylabel(STR["f1_ylabel_rj"], color=RJ)
    axL.tick_params(axis="y", colors=MAC)
    axR.tick_params(axis="y", colors=RJ)
    axL.set_xticks(anos)
    axL.grid(axis="y", color=GRID, linewidth=0.8)
    axL.set_axisbelow(True)
    axL.set_ylim(0, max(d["macae"]) * 1.25)
    axR.set_ylim(0, max(d["rj_outro"].max(), d["rj_mun"].max()) * 1.18)
    axL.legend(handles=[lL, lR1, lR2], loc="upper center",
               bbox_to_anchor=(0.5, -0.16), ncol=3, columnspacing=1.3, handletextpad=0.5)
    fig.tight_layout()
    save(fig, "F1")


# ----------------------------------------------------------------------------- #
# F2 — pirâmides etárias (2 painéis)
# ----------------------------------------------------------------------------- #
BANDAS = ["<15", "15-24", "25-34", "35-44", "45-54", "55-64", "65+"]


def _faixa(idade):
    if idade < 15: return "<15"
    if idade < 25: return "15-24"
    if idade < 35: return "25-34"
    if idade < 45: return "35-44"
    if idade < 55: return "45-54"
    if idade < 65: return "55-64"
    return "65+"


def _dados_piramide():
    df = pd.read_parquet(PARQUET, columns=["_idade_anos", "CS_SEXO", "_municipio_grupo"])
    df = df[df["CS_SEXO"].astype(str).str.strip().isin(["M", "F"])]
    df = df[df["_idade_anos"].notna()]
    df["b"] = df["_idade_anos"].apply(_faixa)
    out = {}
    for g in ["macae", "rj_mun"]:
        sub = df[df["_municipio_grupo"] == g]
        tot = len(sub)
        m = [len(sub[(sub.b == bd) & (sub.CS_SEXO.str.strip() == "M")]) / tot * 100 for bd in BANDAS]
        f = [len(sub[(sub.b == bd) & (sub.CS_SEXO.str.strip() == "F")]) / tot * 100 for bd in BANDAS]
        out[g] = (m, f)
    return out


def fig_F2():
    d = _dados_piramide()
    y = np.arange(len(BANDAS))
    xmax = max(max(max(d[g][0]), max(d[g][1])) for g in d) * 1.15
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 4.2), sharey=True)
    titulos = {"macae": STR["g_macae"], "rj_mun": STR["g_rjmun"]}
    for ax, g in zip(axes, ["macae", "rj_mun"]):
        m, f = d[g]
        ax.barh(y, [-v for v in m], color=M_SEXO, height=0.78, label=STR["f2_male"], zorder=3)
        ax.barh(y, f, color=F_SEXO, height=0.78, label=STR["f2_female"], zorder=3)
        ax.axvline(0, color="#9AA0A6", lw=0.9)
        ax.set_xlim(-xmax, xmax)
        ax.set_title(titulos[g], fontsize=11.5)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(v):.0f}"))
        ax.grid(axis="x", color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=3, width=0.8)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel(STR["pct_cases"])
        for spine in ("left", "right"):
            ax.spines[spine].set_visible(False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(BANDAS)
    axes[0].set_ylabel(STR["f2_ylabel"])
    handles = [Patch(facecolor=M_SEXO, label=STR["f2_male"]), Patch(facecolor=F_SEXO, label=STR["f2_female"])]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.045),
               ncol=2, columnspacing=2.0)
    fig.suptitle(STR["f2_suptitle"],
                 fontsize=12.5, fontweight="bold", color="#10243E", y=1.02)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    save(fig, "F2")


# ----------------------------------------------------------------------------- #
# F3 — forma clínica (barras agrupadas)
# ----------------------------------------------------------------------------- #
def fig_F3():
    d = pd.read_csv(TAB / "distribuicao_forma_clinica.csv").set_index("_municipio_grupo")
    cps = ["Pulmonar_%", "Extrapulmonar_%", "Pulmonar + Extra_%"]
    labels = STR["f3_formas"]
    x = np.arange(len(cps))
    w = 0.26
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for i, (key, lab, col) in enumerate(GRUPOS):
        vals = [float(d.loc[key, cp]) for cp in cps]
        bars = ax.bar(x + (i - 1) * w, vals, width=w, color=col, label=lab,
                      edgecolor="white", linewidth=0.6, zorder=3)
        ax.bar_label(bars, labels=[_num(v, 1) for v in vals], padding=2, fontsize=8.2, color=SOFT)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(STR["pct_cases"])
    ax.set_ylim(0, 100)
    style_axes(ax)
    ax.legend(loc="upper right")
    ax.set_title(STR["f3_title"])
    fig.tight_layout()
    save(fig, "F3")


# ----------------------------------------------------------------------------- #
# F4 / F5 — séries de taxas (linha + banda IC95%)
# ----------------------------------------------------------------------------- #
def _serie_taxas(df, valcol, titulo, name):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    anos = sorted(df["ano"].unique())
    for key, lab, col in GRUPOS:
        sub = df[df["grupo"] == key].sort_values("ano")
        ax.fill_between(sub["ano"], sub["ic_lo"], sub["ic_hi"], color=col, alpha=0.13, zorder=2)
        ax.plot(sub["ano"], sub[valcol], color=col, lw=2.0, marker="o", ms=5,
                mec="white", mew=0.8, label=lab, zorder=4)
    ax.set_xlabel(STR["year_notif"])
    ax.set_ylabel(STR["serie_ylabel"])
    ax.set_xticks(anos)
    ax.set_ylim(bottom=0)
    style_axes(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, columnspacing=1.6)
    ax.set_title(titulo)
    fig.tight_layout()
    save(fig, name)


def fig_F4():
    df = pd.read_csv(TAB / "taxas_brutas_anuais_pub.csv")
    _serie_taxas(df, "taxa_100k", STR["f4_title"], "F4")


def fig_F5():
    df = pd.read_csv(TAB / "taxas_padronizadas_who.csv")
    _serie_taxas(df, "taxa_pad_100k", STR["f5_title"], "F5")


# ----------------------------------------------------------------------------- #
# F6 — FOREST PLOT do IRR
# ----------------------------------------------------------------------------- #
def fig_F6():
    d = pd.read_csv(TAB / "irr_macae_vs_rj.csv").set_index("modelo")
    spec = [
        ("Bruto", False, "main"),
        ("Ajustado por idade + sexo", False, "main"),
        ("Ajustado por idade + sexo + ano", True, "main"),
        ("Ajustado, exclui PPL", False, "sens"),
        ("Ajustado, só FINAIS (2014-2019)", False, "sens"),
        ("Ajustado, só TRATAMENTO=1 (caso novo)", False, "sens"),
    ]
    rows = []
    for key, principal, grp in spec:
        if key in d.index:
            r = d.loc[key]
            lab = STR["f6_labels"][key]
            rows.append((lab, float(r["irr"]), float(r["ic_lo"]), float(r["ic_hi"]),
                         float(r["p_value"]), principal, grp))
    n = len(rows)
    ys = list(range(n, 0, -1))

    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    fig.subplots_adjust(left=0.34, right=0.80, top=0.86, bottom=0.16)

    ax.axvline(1.0, color="#9AA0A6", lw=1.1, ls="--", zorder=1)

    for (lab, irr, lo, hi, p, principal, grp), y in zip(rows, ys):
        color = MAC if principal else "#22324A"
        ax.plot([lo, hi], [y, y], color=color, lw=1.8, zorder=3, solid_capstyle="round")
        for xx in (lo, hi):
            ax.plot([xx, xx], [y - 0.13, y + 0.13], color=color, lw=1.6, zorder=3)
        if principal:
            ax.plot(irr, y, marker="D", ms=11, color=MAC, mec="white", mew=1.0, zorder=5)
        else:
            ax.plot(irr, y, marker="s", ms=8, color=color, mec="white", mew=0.8, zorder=5)
        ax.text(1.045, y, f"{_num(irr)}  [{_num(lo)}–{_num(hi)}]", transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontsize=9.0,
                fontweight="bold" if principal else "normal", color=INK)

    n_main = sum(1 for r in rows if r[6] == "main")
    div_y = ys[n_main] + 0.5 if n_main < n else None
    if div_y is not None:
        ax.axhline(div_y, color=GRID, lw=1.0, zorder=0)

    ax.set_yticks(ys)
    ax.set_yticklabels([lab for (lab, _, _, _, _, _pr, _g) in rows])
    for tick, (lab, _i, _l, _h, _p, principal, _g) in zip(ax.get_yticklabels(), rows):
        if principal:
            tick.set_fontweight("bold")
            tick.set_color(MAC)

    ax.set_xscale("log")
    xticks = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    ax.xaxis.set_major_locator(FixedLocator(xticks))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", DEC)))
    ax.set_xlim(0.42, 1.13)
    ax.set_ylim(0.4, n + 0.6)
    ax.set_xlabel(STR["f6_xlabel"])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.7, zorder=0)
    ax.set_axisbelow(True)

    ax.text(1.045, n + 0.45, STR["f6_colhead"], transform=ax.get_yaxis_transform(),
            va="center", ha="left", fontsize=9.2, fontweight="bold", color="#10243E")
    ax.set_title(STR["f6_title"], y=1.05)
    save(fig, "F6")


# ----------------------------------------------------------------------------- #
# F7 — joinpoint
# ----------------------------------------------------------------------------- #
def fig_F7():
    data = {g: pd.read_csv(TAB / f"joinpoint_fit_{g}.csv") for g, _, _ in GRUPOS}
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    anos = data["macae"]["ano"].astype(int).tolist()
    for key, lab, col in GRUPOS:
        df = data[key]
        ax.plot(df["ano"], df["taxa_obs"], ls="none", marker="o", ms=5.5, color=col,
                mec="white", mew=0.7, alpha=0.85, zorder=4)
        ax.plot(df["ano"], df["taxa_fit"], color=col, lw=2.2, zorder=3, label=lab)
    jp = 2018
    mac = data["macae"]
    yjp = float(mac.loc[mac["ano"] == jp, "taxa_fit"].iloc[0]) if (mac["ano"] == jp).any() else None
    if yjp is not None:
        ax.axvline(jp, color=MAC, ls=":", lw=1.2, alpha=0.6, zorder=2)
        ax.annotate(STR["f7_annot"], xy=(jp, yjp), xytext=(jp + 0.2, yjp - 18),
                    fontsize=8.3, color=MAC, ha="left",
                    arrowprops=dict(arrowstyle="-", color=MAC, lw=0.9, alpha=0.7))
    ax.set_xlabel(STR["year_notif"])
    ax.set_ylabel(STR["f7_ylabel"])
    ax.set_xticks(anos)
    ax.set_ylim(bottom=0)
    style_axes(ax)
    leg_extra = [Line2D([0], [0], marker="o", color="#9AA0A6", ls="none", ms=5.5,
                        mec="white", label=STR["f7_obs"]),
                 Line2D([0], [0], color="#9AA0A6", lw=2.2, label=STR["f7_fit"])]
    leg1 = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, columnspacing=1.6)
    ax.add_artist(leg1)
    ax.legend(handles=leg_extra, loc="upper left", fontsize=8.6)
    ax.set_title(STR["f7_title"])
    fig.tight_layout()
    save(fig, "F7")


# ----------------------------------------------------------------------------- #
# F8 — heatmap de faltantes
# ----------------------------------------------------------------------------- #
def fig_F8():
    df = pd.read_csv(TAB / "missing_rate.csv")
    var_label = STR["f8_varlabel"]
    df["lab"] = df["variavel"].map(lambda v: var_label.get(v, v))
    cols = ["macae_missing_pct", "rj_mun_missing_pct", "rj_outro_missing_pct"]
    colhead = STR["f8_colhead"]
    M = df[cols].to_numpy(dtype=float)
    nrows = M.shape[0]

    fig, ax = plt.subplots(figsize=(6.6, 0.42 * nrows + 1.6))
    vmax = 50.0
    im = ax.imshow(M, cmap="OrRd", vmin=0, vmax=vmax, aspect="auto")

    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(colhead, fontsize=10)
    ax.set_yticks(range(nrows))
    ax.set_yticklabels(df["lab"], fontsize=9.3)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)

    ax.set_xticks(np.arange(-0.5, len(cols), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, nrows, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2.2)
    ax.tick_params(which="minor", length=0)

    for i in range(nrows):
        for j in range(len(cols)):
            v = M[i, j]
            txt = f"{v:.1f}".replace(".", DEC)
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.8,
                    color="white" if v > 28 else "#3A3A3A",
                    fontweight="bold" if v >= 30 else "normal")

    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cbar.set_label(STR["f8_cbar"], fontsize=9.5)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(length=2, labelsize=8.5)

    ax.set_title(STR["f8_title"], fontsize=12, pad=12)
    fig.tight_layout()
    save(fig, "F8")


FIGS = [fig_F1, fig_F2, fig_F3, fig_F4, fig_F5, fig_F6, fig_F7, fig_F8]


def main():
    print(f"Idioma: {LANG.upper()} | Fonte: {FONT} | separador decimal: '{DEC}' "
          f"-> 05_resultados/figuras/{_LANGDIR}", flush=True)
    for fn in FIGS:
        name = fn.__name__.replace("fig_", "")
        if ONLY and name not in ONLY:
            continue
        print(f"[{name}]", flush=True)
        fn()
    print("OK figuras geradas.", flush=True)


if __name__ == "__main__":
    main()
