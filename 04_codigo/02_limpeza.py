"""
02_limpeza.py — Limpeza, harmonização e geração do dataset analítico.

Pipeline:
1. Lê todos os TUBEBR{YY}.dbf de 03_dados/raw/.
2. Filtra residência no Estado RJ (prefixo 33) — mantém Macaé, RJ-mun, outros RJ.
3. Adiciona colunas derivadas: `municipio_grupo`, `ano_notif`, `_arquivo_origem`.
4. Tipa colunas críticas (datas → datetime, idade decodificada).
5. Deduplica por chave composta.
6. Salva 03_dados/processados/tb_analitico.parquet.

Política:
- NÃO descartar colunas raras — manter union de todas as colunas (Fases 4+ decide).
- Linhas com ID_MN_RESI faltante OU fora do RJ são descartadas com contagem registrada.
- Idade é decodificada de NU_IDADE_N (formato DATASUS: prefixo unidade + 2 dígitos).

Saídas:
- 03_dados/processados/tb_analitico.parquet  ← dataset principal
- 03_dados/processados/tb_analitico_macae.parquet
- 03_dados/processados/tb_analitico_rj.parquet
- 03_dados/processados/_fluxograma.json  ← contagens etapa a etapa (CONSORT-style)
"""

from __future__ import annotations

import json
import sys
import time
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
    RJ_UF_PREFIX,
    ler_dbf,
)

import pandas as pd  # noqa: E402


# =====================================================
# Decodificação NU_IDADE_N
# =====================================================
def decodificar_idade(valor) -> float | None:
    """Decodifica NU_IDADE_N do SINAN para anos.

    Formato DATASUS NU_IDADE_N (4 chars): prefixo + valor zero-padded
        1xxx = horas; 2xxx = dias; 3xxx = meses; 4xxx = anos; 5xxx = >100a
    Exemplos: '4030' = 30 anos, '3006' = 6 meses ≈ 0.5 anos, '4099' = 99 anos.

    DBF do SINAN traz como float (4059.0). Normalizamos para inteiro de 4 dígitos.
    """
    if valor is None or (isinstance(valor, float) and pd.isna(valor)):
        return None
    # Normaliza float → int → string padded para 4 chars
    try:
        n_int = int(float(valor))
    except (ValueError, TypeError):
        s = str(valor).strip()
        if s in ("", "nan", "None"):
            return None
        n_int = None
        try:
            n_int = int(s)
        except ValueError:
            return None
    s = str(n_int).zfill(4) if n_int is not None else str(valor).strip()
    if len(s) != 4 or not s.isdigit():
        # fallback final
        try:
            n = int(float(valor))
            if 0 <= n <= 120:
                return float(n)
        except (ValueError, TypeError):
            pass
        return None
    prefixo, valor_str = s[0], s[1:]
    try:
        n = int(valor_str)
    except ValueError:
        return None
    if prefixo == "1":   # horas
        return round(n / (24 * 365.25), 4)
    if prefixo == "2":   # dias
        return round(n / 365.25, 4)
    if prefixo == "3":   # meses
        return round(n / 12, 4)
    if prefixo == "4":   # anos
        return float(n)
    if prefixo == "5":   # 100+
        return float(100 + n)
    return None


def faixa_etaria(idade: float | None) -> str:
    """Faixa etária padrão (compatível com pirâmides epidemiológicas)."""
    if idade is None or pd.isna(idade):
        return "ignorado"
    if idade < 15:
        return "<15"
    if idade < 25:
        return "15-24"
    if idade < 35:
        return "25-34"
    if idade < 45:
        return "35-44"
    if idade < 55:
        return "45-54"
    if idade < 65:
        return "55-64"
    return "65+"


def classificar_municipio(id_mn_resi: str) -> str:
    """Mapeia ID_MN_RESI para grupo do estudo."""
    s = str(id_mn_resi).strip()
    if s == MACAE_SINAN:
        return "macae"
    if s == RJ_MUN_SINAN:
        return "rj_mun"
    if s.startswith(RJ_UF_PREFIX):
        return "rj_outro"
    return "fora_rj"


# =====================================================
# Pipeline principal
# =====================================================
def carregar_ano(ano: int) -> pd.DataFrame | None:
    yy = f"{ano % 100:02d}"
    dbf = DATA_RAW / f"TUBEBR{yy}.dbf"
    parquet = DATA_RAW / f"TUBEBR{yy}.parquet"

    if parquet.exists():
        print(f"  [{ano}] lendo {parquet.name}")
        df = pd.read_parquet(parquet)
    elif dbf.exists():
        print(f"  [{ano}] lendo {dbf.name}")
        df = ler_dbf(dbf)
    else:
        print(f"  [{ano}] arquivo TUBEBR{yy} ausente — pulando.")
        return None

    df["_arquivo_origem"] = f"TUBEBR{yy}"
    df["_ano_extracao"] = ano
    return df


def harmonizar_concat(dfs: list[pd.DataFrame]) -> pd.DataFrame:
    """Concatena DFs de anos diferentes, fazendo union de colunas."""
    if not dfs:
        return pd.DataFrame()
    # Coletar todas as colunas em ordem de aparição
    todas = []
    seen = set()
    for d in dfs:
        for c in d.columns:
            if c not in seen:
                seen.add(c)
                todas.append(c)
    # Garantir mesma ordem em todos
    return pd.concat([d.reindex(columns=todas) for d in dfs], ignore_index=True, sort=False)


def main() -> None:
    print("=" * 72)
    print(" 02_limpeza.py — Limpeza e dataset analítico")
    print("=" * 72)

    DATA_PROC.mkdir(parents=True, exist_ok=True)

    fluxo: dict = {"etapas": []}
    t0 = time.time()

    print("\n[1/6] Carregando arquivos TUBE 2014-2023...")
    dfs: list[pd.DataFrame] = []
    for ano in ANOS_ESTUDO:
        d = carregar_ano(ano)
        if d is not None:
            dfs.append(d)
            print(f"        {ano}: {len(d):>7,} linhas, {d.shape[1]} colunas")

    if not dfs:
        print("ERRO: nenhum arquivo encontrado em 03_dados/raw/. Rode 01_extracao.py primeiro.")
        sys.exit(1)

    df = harmonizar_concat(dfs)
    print(f"\n        Concatenado: {len(df):,} linhas × {df.shape[1]} colunas")
    fluxo["etapas"].append({"etapa": "concat_bruto", "n": int(len(df))})

    # =====================================================
    # 2) Identificar e validar coluna de residência
    # =====================================================
    print("\n[2/6] Filtrando por município de residência (ID_MN_RESI)...")
    col_res = None
    for c in ("ID_MN_RESI", "ID_MUN_RES", "CO_MUN_RES"):
        if c in df.columns:
            col_res = c
            break
    if col_res is None:
        raise RuntimeError("Coluna de residência não encontrada. Colunas: " + ", ".join(df.columns))
    print(f"        Coluna de residência: {col_res}")

    n_total = len(df)
    n_resi_nulo = int(df[col_res].isna().sum() + (df[col_res].astype(str).str.strip() == "").sum())
    print(f"        Sem residência: {n_resi_nulo:,} ({n_resi_nulo/n_total:.1%})")
    fluxo["etapas"].append({"etapa": "residencia_nula", "n_excluidos": n_resi_nulo})

    df = df[df[col_res].notna() & (df[col_res].astype(str).str.strip() != "")]
    df["_municipio_grupo"] = df[col_res].astype(str).map(classificar_municipio)

    cont = df["_municipio_grupo"].value_counts(dropna=False).to_dict()
    print(f"        Distribuição: {cont}")
    fluxo["etapas"].append({"etapa": "classificacao_municipio", "distribuicao": {k: int(v) for k, v in cont.items()}})

    # =====================================================
    # 3) Filtrar somente Estado RJ (Macaé + RJ-mun + outros RJ)
    # =====================================================
    print("\n[3/6] Restringindo ao Estado RJ (Macaé + RJ-mun + outros RJ)...")
    n_antes = len(df)
    df = df[df["_municipio_grupo"].isin(["macae", "rj_mun", "rj_outro"])]
    n_depois = len(df)
    print(f"        {n_antes:,} → {n_depois:,} (-{n_antes - n_depois:,} fora do RJ)")
    fluxo["etapas"].append({"etapa": "filtro_rj", "n_antes": int(n_antes), "n_depois": int(n_depois)})

    # =====================================================
    # 4) Tipagem e derivações
    # =====================================================
    print("\n[4/6] Tipando colunas e derivando variáveis...")

    # Datas — DATASUS usa "YYYYMMDD" como string ou objeto date
    for col in ("DT_NOTIFIC", "DT_DIAG", "DT_INIC_TR", "DT_ENCERRA", "DT_SIN_PRI"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    # Ano de notificação (preferir NU_ANO da fonte; fallback para DT_NOTIFIC)
    if "NU_ANO" in df.columns:
        df["_ano_notif"] = pd.to_numeric(df["NU_ANO"], errors="coerce").astype("Int64")
    elif "DT_NOTIFIC" in df.columns:
        df["_ano_notif"] = df["DT_NOTIFIC"].dt.year.astype("Int64")
    else:
        df["_ano_notif"] = df["_ano_extracao"].astype("Int64")

    # Idade decodificada
    if "NU_IDADE_N" in df.columns:
        df["_idade_anos"] = df["NU_IDADE_N"].apply(decodificar_idade)
        df["_faixa_etaria"] = df["_idade_anos"].apply(faixa_etaria)
        n_idade_ok = int(df["_idade_anos"].notna().sum())
        print(f"        Idade decodificada: {n_idade_ok:,}/{len(df):,} ({n_idade_ok/len(df):.1%})")

    # Filtro janela temporal 2014-2023 (TUBE23 traz notificações tardias 2024-26)
    n_antes = len(df)
    df = df[df["_ano_notif"].between(min(ANOS_ESTUDO), max(ANOS_ESTUDO), inclusive="both")]
    n_fora = n_antes - len(df)
    print(f"        Janela {min(ANOS_ESTUDO)}-{max(ANOS_ESTUDO)}: {n_antes:,} → {len(df):,} (-{n_fora:,} fora da janela)")
    fluxo["etapas"].append({"etapa": "janela_temporal", "n_antes": int(n_antes), "n_depois": int(len(df))})

    # =====================================================
    # 5) Deduplicação
    # =====================================================
    print("\n[5/6] Deduplicando...")
    n_antes = len(df)

    # NU_NOTIFIC pode ou não existir; tentamos combinar campos disponíveis
    chaves_possiveis = [
        ["NU_NOTIFIC"],
        ["ID_MN_RESI", "DT_NOTIFIC", "NU_IDADE_N", "CS_SEXO"],
        ["ID_MN_RESI", "DT_NOTIFIC", "DT_DIAG", "CS_SEXO"],
    ]
    chave = None
    for c in chaves_possiveis:
        if all(col in df.columns for col in c):
            chave = c
            break
    if chave:
        df = df.drop_duplicates(subset=chave, keep="first")
        print(f"        Chave: {chave}")
        print(f"        {n_antes:,} → {len(df):,} (-{n_antes - len(df):,} duplicatas)")
        fluxo["etapas"].append({
            "etapa": "dedup",
            "chave": chave,
            "n_antes": int(n_antes),
            "n_depois": int(len(df)),
        })
    else:
        print("        AVISO: nenhuma chave de dedup disponível.")

    # =====================================================
    # 6) Salvamento
    # =====================================================
    print("\n[6/6] Salvando dataset analítico...")

    # Restaurar ordem útil: identificadores → derivadas → resto
    cols_priori = [
        "_municipio_grupo",
        "_ano_notif",
        "_ano_extracao",
        "_idade_anos",
        "_faixa_etaria",
        "_arquivo_origem",
    ]
    cols_priori = [c for c in cols_priori if c in df.columns]
    outras = [c for c in df.columns if c not in cols_priori]
    df = df[cols_priori + outras]

    # Converter colunas problemáticas (objects raros) para string
    for c in df.columns:
        if df[c].dtype == "object":
            try:
                df[c] = df[c].astype("string")
            except (TypeError, ValueError):
                df[c] = df[c].astype(str)

    out_principal = DATA_PROC / "tb_analitico.parquet"
    df.to_parquet(out_principal, index=False)
    print(f"        ✓ {out_principal.name}: {len(df):,} linhas × {df.shape[1]} colunas, "
          f"{out_principal.stat().st_size/1e6:.1f} MB")

    macae = df[df["_municipio_grupo"] == "macae"]
    rj = df[df["_municipio_grupo"] == "rj_mun"]
    out_macae = DATA_PROC / "tb_analitico_macae.parquet"
    out_rj = DATA_PROC / "tb_analitico_rj.parquet"
    macae.to_parquet(out_macae, index=False)
    rj.to_parquet(out_rj, index=False)
    print(f"        ✓ {out_macae.name}: {len(macae):,} linhas (Macaé)")
    print(f"        ✓ {out_rj.name}: {len(rj):,} linhas (RJ-município)")

    # Tabela ano × grupo para sanity check
    print("\n        Casos por ano × grupo:")
    pivot = df.pivot_table(
        index="_ano_notif", columns="_municipio_grupo",
        values="_arquivo_origem", aggfunc="count", fill_value=0,
    )
    for ano in sorted(pivot.index.dropna()):
        linha = pivot.loc[ano]
        print(f"          {int(ano)}: " + " | ".join(
            f"{g}={int(linha.get(g, 0)):>5,}" for g in ("macae", "rj_mun", "rj_outro")
        ))

    fluxo["totais_finais"] = {
        "macae": int(len(macae)),
        "rj_mun": int(len(rj)),
        "rj_outro": int(len(df) - len(macae) - len(rj)),
        "rj_total": int(len(df)),
    }
    fluxo_path = DATA_PROC / "_fluxograma.json"
    fluxo_path.write_text(json.dumps(fluxo, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n        ✓ {fluxo_path.name}")

    print(f"\nTempo total: {(time.time() - t0):.1f}s")
    print("\n=== Sanity check (valores esperados) ===")
    macae_ano = len(macae) / max(1, df["_ano_notif"].nunique())
    rj_ano = len(rj) / max(1, df["_ano_notif"].nunique())
    print(f"  Macaé:  média {macae_ano:.0f}/ano  (esperado ~100)")
    print(f"  RJ-mun: média {rj_ano:.0f}/ano  (esperado ~7.000)")


if __name__ == "__main__":
    main()
