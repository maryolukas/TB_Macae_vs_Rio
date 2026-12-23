"""
02b_populacoes.py — Consolidação do painel populacional.

Une os 10 POP{YY}.dbf (POPSVS — estimativas SVS/MS por município × sexo × idade)
em um único `03_dados/processados/populacoes.parquet` filtrado para o Estado RJ.

Colunas finais:
- cod_mun        (string 7-dig IBGE)
- ano            (int)
- sexo           ('M' / 'F')
- idade          (int, 0..80)
- populacao      (int)
- grupo          ('macae' | 'rj_mun' | 'rj_outro')

Também grava `populacoes_totais.parquet` agregado por município × ano (M+F, todas idades)
para sanity check rápido.
"""

from __future__ import annotations

import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (  # noqa: E402
    ANOS_ESTUDO,
    DATA_PROC,
    DATA_RAW,
    MACAE_IBGE,
    RJ_MUN_IBGE,
    RJ_UF_PREFIX,
    ler_dbf,
)

import pandas as pd  # noqa: E402


SEXO_MAP = {"1": "M", "2": "F"}


def classificar(cod_mun: str) -> str:
    s = str(cod_mun)
    if s == MACAE_IBGE:
        return "macae"
    if s == RJ_MUN_IBGE:
        return "rj_mun"
    if s.startswith(RJ_UF_PREFIX):
        return "rj_outro"
    return "fora_rj"


def main() -> None:
    print("=" * 72)
    print(" 02b_populacoes.py — Painel populacional (POPSVS)")
    print("=" * 72)

    dfs = []
    for ano in ANOS_ESTUDO:
        yy = f"{ano % 100:02d}"
        # Filename varies between lowercase/uppercase due to source
        candidatos = list(DATA_RAW.glob(f"[Pp][Oo][Pp]{yy}.dbf"))
        if not candidatos:
            print(f"  [{ano}] arquivo POP{yy}.dbf ausente — pulando.")
            continue
        path = candidatos[0]
        df = ler_dbf(path)
        print(f"  [{ano}] {path.name}: {len(df):,} linhas")
        # Normalizar colunas
        df = df.rename(columns={"COD_MUN": "cod_mun", "ANO": "ano",
                                 "SEXO": "sexo", "IDADE": "idade", "POP": "populacao"})
        df["cod_mun"] = df["cod_mun"].astype(str)
        df["ano"] = pd.to_numeric(df["ano"], errors="coerce").astype("Int64")
        df["sexo"] = df["sexo"].astype(str).map(SEXO_MAP).fillna("?")
        df["idade"] = pd.to_numeric(df["idade"], errors="coerce").astype("Int64")
        df["populacao"] = pd.to_numeric(df["populacao"], errors="coerce").astype("Int64")
        dfs.append(df)

    if not dfs:
        print("ERRO: nenhum POPSVS encontrado.")
        sys.exit(1)

    panel = pd.concat(dfs, ignore_index=True)
    print(f"\n  Total bruto Brasil: {len(panel):,} linhas")

    # Restringir ao RJ
    rj = panel[panel["cod_mun"].astype(str).str.startswith(RJ_UF_PREFIX)].copy()
    rj["grupo"] = rj["cod_mun"].apply(classificar)
    print(f"  RJ ({len(rj):,} linhas; {rj['cod_mun'].nunique()} municípios)")

    out_full = DATA_PROC / "populacoes.parquet"
    rj.to_parquet(out_full, index=False)
    print(f"\n  ✓ {out_full.name}: {len(rj):,} linhas × {rj.shape[1]} colunas, "
          f"{out_full.stat().st_size/1e6:.2f} MB")

    # Agregado para sanity check
    totais = (
        rj.groupby(["grupo", "cod_mun", "ano"], as_index=False)["populacao"]
        .sum()
        .pivot(index=["grupo", "cod_mun"], columns="ano", values="populacao")
    )
    out_tot = DATA_PROC / "populacoes_totais.parquet"
    totais.to_parquet(out_tot)
    print(f"  ✓ {out_tot.name}: {totais.shape[0]} municípios × {totais.shape[1]} anos")

    # Tabela legível
    print("\n  Macaé + RJ-mun, totais por ano:")
    foco = rj[rj["grupo"].isin(["macae", "rj_mun"])]
    pivot = (foco.groupby(["grupo", "ano"], as_index=False)["populacao"]
                  .sum().pivot(index="ano", columns="grupo", values="populacao"))
    for ano, linha in pivot.iterrows():
        print(f"    {int(ano)}: macae={int(linha['macae']):>8,} | "
              f"rj_mun={int(linha['rj_mun']):>9,}")


if __name__ == "__main__":
    main()
