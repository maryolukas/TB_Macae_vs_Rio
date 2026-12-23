"""
utils.py — Constantes e helpers compartilhados.

Importante:
- Códigos IBGE para SINAN usam **6 dígitos**; IBGE puro usa 7.
- Sempre filtrar por `ID_MN_RESI` (município de residência), nunca `ID_MUNICIP` (notificação).
- Após decompressão DBC → DBF, ler com dbfread + encoding='latin1'.
"""

from pathlib import Path
from typing import Iterator

import pandas as pd

# =====================================================
# CÓDIGOS GEOGRÁFICOS
# =====================================================
# Macaé: 330240 (SINAN, 6 díg.) / 3302403 (IBGE, 7 díg. com dígito verificador).
MACAE_SINAN = "330240"        # SINAN 6-dig
MACAE_IBGE = "3302403"        # IBGE 7-dig (com dígito verificador)
RJ_MUN_SINAN = "330455"       # SINAN 6-dig
RJ_MUN_IBGE = "3304557"       # IBGE 7-dig
RJ_UF_PREFIX = "33"           # Estado RJ — startswith (6 ou 7 dig)
RJ_UF_CODE = "33"

# POPTBR muda formato entre anos:
#   - 2014-2017 (aproximado): MUNIC_RES com 6 dígitos (formato SINAN)
#   - 2018-2025: MUNIC_RES com 7 dígitos (formato IBGE com DV)
# Helpers de POPTBR (em scripts) devem aceitar ambas as formas.

# =====================================================
# CAMINHOS DO PROJETO
# =====================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "03_dados" / "raw"
DATA_PROC = PROJECT_ROOT / "03_dados" / "processados"
RESULTS_DIR = PROJECT_ROOT / "05_resultados"

# Garantir que diretórios existem ao importar
for d in (DATA_RAW, DATA_PROC, RESULTS_DIR / "tabelas", RESULTS_DIR / "figuras"):
    d.mkdir(parents=True, exist_ok=True)

# =====================================================
# JANELA TEMPORAL DO ESTUDO
# =====================================================
ANO_INICIO = 2014
ANO_FIM = 2023
ANOS_ESTUDO = list(range(ANO_INICIO, ANO_FIM + 1))


# =====================================================
# HELPERS DBC/DBF
# =====================================================
def descomprimir_dbc(src: Path, dst: Path | None = None) -> Path:
    """Descomprime arquivo .dbc para .dbf usando datasus-dbc.

    Returns:
        Path do .dbf criado.
    """
    import datasus_dbc

    src = Path(src)
    if dst is None:
        dst = DATA_RAW / src.with_suffix(".dbf").name
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    datasus_dbc.decompress(str(src), str(dst))
    return dst


def ler_dbf(path: Path, encoding: str = "latin1") -> pd.DataFrame:
    """Lê .dbf via dbfread e converte para DataFrame.

    Args:
        path: arquivo .dbf
        encoding: encoding (DATASUS usa latin1)
    """
    from dbfread import DBF

    return pd.DataFrame(iter(DBF(str(path), encoding=encoding)))


def ler_dbc(path: Path) -> pd.DataFrame:
    """Pipeline completo: .dbc → .dbf → DataFrame."""
    dbf_path = descomprimir_dbc(path)
    return ler_dbf(dbf_path)


# =====================================================
# FILTROS GEOGRÁFICOS
# =====================================================
def filtrar_residencia(
    df: pd.DataFrame,
    cidade: str = "macae",
    col: str | None = None,
) -> pd.DataFrame:
    """Filtra DataFrame por município de RESIDÊNCIA (nunca notificação).

    Args:
        df: DataFrame com coluna de residência (geralmente ID_MN_RESI).
        cidade: 'macae' | 'rj' | 'rj_uf'.
        col: nome explícito da coluna (autodetecta se None).
    """
    if col is None:
        for c in ["ID_MN_RESI", "ID_MUN_RES", "CO_MUN_RES"]:
            if c in df.columns:
                col = c
                break
        if col is None:
            raise ValueError(
                f"Nenhuma coluna de residência reconhecida em {list(df.columns)}"
            )

    s = df[col].astype(str)
    if cidade == "macae":
        return df[s == MACAE_SINAN]
    elif cidade == "rj":
        return df[s == RJ_MUN_SINAN]
    elif cidade == "rj_uf":
        return df[s.str.startswith(RJ_UF_PREFIX)]
    else:
        raise ValueError(f"cidade inválida: {cidade!r}")


# =====================================================
# REGRA DE PRIVACIDADE: n < 5
# =====================================================
def mask_celulas_pequenas(df: pd.DataFrame, threshold: int = 5) -> pd.DataFrame:
    """Substitui valores < threshold por '<{threshold}' em DataFrames de contagem.

    Use ANTES de salvar resultados publicáveis. Risco de re-identificação em
    Macaé (pop. 246k — IBGE 2023).
    """
    out = df.copy()
    for c in out.select_dtypes(include="number").columns:
        out[c] = out[c].apply(
            lambda x: f"<{threshold}" if 0 < x < threshold else x
        )
    return out
