"""
_validar_situa_ence.py — Cross-check SITUA_ENCE × SIM-DO para confirmar
o código de óbito por TB no SINAN-TB.

Resultado (2026-05-27): VALIDADO. SITUA_ENCE.strip()=="3" → Óbito por TB
(corr Macaé 0,71 / RJ-mun 0,80 vs SIM A15-A19; Σ|Δ| = 755 em 10 anos —
melhor candidato dentre 8 testados). O DICIONARIO sempre esteve correto.
Confirmação cruzada adicional via tempo mediano de tratamento (DT_NOTIFIC→DT_ENCERRA).

Critério: para cada código candidato C, calcular Σ_anos |sinan_C(ano) - sim_TB(ano)|
em RJ-mun + Macaé. O código mais próximo do SIM é o "Óbito TB" verdadeiro.

Saída: tabela comparativa + recomendação.
"""

import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (  # noqa: E402
    ANOS_ESTUDO,
    DATA_PROC,
    DATA_RAW,
    MACAE_SINAN,
    RJ_MUN_SINAN,
    ler_dbf,
)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# CID-10 A15-A19 = Tuberculose
CID_TB = ("A15", "A16", "A17", "A18", "A19")


def obitos_sim_tb_por_ano() -> pd.DataFrame:
    """Carrega óbitos por TB do SIM-DO RJ por ano × município (Macaé + RJ-mun)."""
    rows = []
    for ano in ANOS_ESTUDO:
        path = DATA_RAW / f"DORJ{ano}.dbf"
        if not path.exists():
            print(f"  [SKIP] {path.name} não existe")
            continue
        df = ler_dbf(path)
        # Filtrar por causa básica TB
        tb_mask = df["CAUSABAS"].astype(str).str.startswith(CID_TB)
        sub = df[tb_mask].copy()
        sub["CODMUNRES"] = sub["CODMUNRES"].astype(str).str.strip()

        n_macae = (sub["CODMUNRES"] == MACAE_SINAN).sum()
        n_rj = (sub["CODMUNRES"] == RJ_MUN_SINAN).sum()
        rows.append({"ano": ano, "sim_macae": int(n_macae), "sim_rj_mun": int(n_rj)})
        print(f"  SIM {ano}: Macaé={n_macae:3d}  RJ-mun={n_rj:4d}")
    return pd.DataFrame(rows)


def situa_ence_por_ano(df: pd.DataFrame, grupo: str, codigo: str) -> dict[int, int]:
    """Conta SITUA_ENCE normalizado == código, por ano, no grupo."""
    sub = df[df["_municipio_grupo"] == grupo].copy()
    sub["_sit"] = sub["SITUA_ENCE"].astype(str).str.strip()
    out = sub[sub["_sit"] == codigo].groupby("_ano_notif").size().to_dict()
    return {ano: int(out.get(ano, 0)) for ano in ANOS_ESTUDO}


def main():
    print("=" * 70)
    print("VALIDAÇÃO DE SITUA_ENCE × SIM-DO (CID A15-A19)")
    print("=" * 70)

    # 1. Óbitos TB do SIM
    print("\n[1] Extraindo óbitos por TB do SIM-DO RJ 2014-2023...")
    sim = obitos_sim_tb_por_ano()

    # 2. SINAN-TB
    print("\n[2] Carregando SINAN-TB...")
    sinan = pd.read_parquet(DATA_PROC / "tb_analitico.parquet")

    # 3. Para cada código candidato de SITUA_ENCE, comparar com SIM
    candidatos = ["1", "2", "3", "4", "7", "8", "9", "10"]
    print(f"\n[3] Comparando {len(candidatos)} códigos candidatos × SIM (Macaé + RJ-mun)...")

    resultados = []
    for cod in candidatos:
        macae_anual = situa_ence_por_ano(sinan, "macae", cod)
        rj_anual = situa_ence_por_ano(sinan, "rj_mun", cod)

        # Métricas vs SIM
        for _, srow in sim.iterrows():
            ano = srow["ano"]
            resultados.append({
                "codigo": cod,
                "ano": ano,
                "macae_sinan": macae_anual[ano],
                "macae_sim": srow["sim_macae"],
                "macae_diff": macae_anual[ano] - srow["sim_macae"],
                "rj_sinan": rj_anual[ano],
                "rj_sim": srow["sim_rj_mun"],
                "rj_diff": rj_anual[ano] - srow["sim_rj_mun"],
            })

    df_res = pd.DataFrame(resultados)

    # 4. Sumário por código: soma de |diferença| ao longo dos 10 anos
    print("\n[4] Sumário — soma de |SINAN(cod) − SIM(TB)| por código:")
    print(f"\n{'Código':>6} | {'Macaé Σ|Δ|':>12} | {'RJ-mun Σ|Δ|':>14} | {'Total Σ|Δ|':>12} | {'Macaé corr':>11} | {'RJ-mun corr':>12}")
    print("-" * 90)

    resumo = []
    for cod in candidatos:
        sub = df_res[df_res["codigo"] == cod]
        sum_macae = sub["macae_diff"].abs().sum()
        sum_rj = sub["rj_diff"].abs().sum()
        corr_macae = np.corrcoef(sub["macae_sinan"], sub["macae_sim"])[0, 1] if sub["macae_sinan"].std() > 0 else np.nan
        corr_rj = np.corrcoef(sub["rj_sinan"], sub["rj_sim"])[0, 1] if sub["rj_sinan"].std() > 0 else np.nan
        print(f"{cod:>6} | {sum_macae:>12d} | {sum_rj:>14d} | {sum_macae + sum_rj:>12d} | {corr_macae:>11.3f} | {corr_rj:>12.3f}")
        resumo.append({
            "codigo": cod,
            "soma_abs_diff_macae": int(sum_macae),
            "soma_abs_diff_rj": int(sum_rj),
            "soma_total": int(sum_macae + sum_rj),
            "corr_macae": round(corr_macae, 3) if not np.isnan(corr_macae) else None,
            "corr_rj": round(corr_rj, 3) if not np.isnan(corr_rj) else None,
        })

    print("\n[5] Detalhe ano-a-ano por código:")
    for cod in candidatos:
        sub = df_res[df_res["codigo"] == cod]
        print(f"\n  Código '{cod}':")
        print(f"  {'Ano':>4} | {'Macaé SINAN':>11} | {'Macaé SIM':>9} | {'RJ SINAN':>9} | {'RJ SIM':>7}")
        for _, r in sub.iterrows():
            print(f"  {int(r['ano']):>4} | {r['macae_sinan']:>11} | {r['macae_sim']:>9} | "
                  f"{r['rj_sinan']:>9} | {r['rj_sim']:>7}")

    # 6. Salvar e recomendar
    pd.DataFrame(resumo).to_csv(
        DATA_PROC / "_validacao_situa_ence_resumo.csv", index=False, encoding="utf-8"
    )
    df_res.to_csv(
        DATA_PROC / "_validacao_situa_ence_anoaano.csv", index=False, encoding="utf-8"
    )

    # Identificar candidato com menor soma absoluta de diferenças E maior correlação
    df_resumo = pd.DataFrame(resumo)
    melhor = df_resumo.sort_values(["soma_total", "corr_rj"], ascending=[True, False]).iloc[0]
    print("\n" + "=" * 70)
    print(f"RECOMENDAÇÃO: código mais próximo de SIM-TB é '{melhor['codigo']}'")
    print(f"  Σ|Δ| total = {melhor['soma_total']:,}  | corr RJ = {melhor['corr_rj']}  | corr Macaé = {melhor['corr_macae']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
