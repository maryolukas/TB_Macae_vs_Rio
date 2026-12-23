"""
01_extracao.py — Aquisição dos microdados públicos (DATASUS/IBGE).

Fontes baixadas:
1. SINAN-TB (TUBEBR{YY}.dbc) — primária, 2014-2023. Anos 14-21 em FINAIS, 22-23 em PRELIM.
2. SIM-DO (DORJ{AAAA}.dbc) — cross-check de óbitos por TB no RJ, 2014-2023.
3. IBGE POPTBR (POPTBR{YY}.zip) — totais municipais 2014-2023 (denominadores brutos, metodologia TCU).
4. IBGE POPSVS (POPSBR{YY}.zip) — estimativas estratificadas município × sexo × idade individual,
   metodologia SVS/MS. Padrão para análise epidemiológica e padronização etária.

Notas:
- Idempotente: arquivos já baixados/decomprimidos são pulados.
- Output: arquivos .dbf descomprimidos em 03_dados/raw/ (PySUS guarda .dbc original em ~/pysus/...).
- POPSVS é obtido via FTP direto (ftp.datasus.gov.br) — não exposto pelo módulo PySUS IBGEDATASUS.

Uso (a partir da raiz do pacote):
    python 04_codigo/01_extracao.py
"""

import asyncio
import sys
import time
from pathlib import Path
from typing import Iterable

# UTF-8 no stdout (Windows)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Permitir import de utils.py do mesmo diretório
sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ANOS_ESTUDO, DATA_RAW, descomprimir_dbc  # noqa: E402


# =====================================================
# Helpers
# =====================================================
def _achar_arquivo(content, name: str):
    """Localiza arquivo no content (case-insensitive)."""
    target = name.upper()
    for f in content:
        if getattr(f, "name", "").upper() == target:
            return f
    return None


def _detectar_situacao(target) -> str:
    """Detecta FINAIS vs PRELIM a partir do path do arquivo remoto."""
    path_attr = str(getattr(target, "path", "") or getattr(target, "parent", "") or "").upper()
    if "PRELIM" in path_attr:
        return "PRELIM"
    if "FINAIS" in path_attr:
        return "FINAIS"
    return "?"


async def _baixar_e_decomprimir(client, target, dbf_dest: Path) -> Path:
    """Baixa via PySUS + decomprime para .dbf no destino. Retorna path final."""
    local = await client.download(target)
    if isinstance(local, list):
        local = local[0]
    local_path = Path(getattr(local, "path", None) or str(local))

    if local_path.suffix.lower() == ".dbc":
        descomprimir_dbc(local_path, dbf_dest)
        return dbf_dest
    if local_path.suffix.lower() == ".parquet":
        # PySUS já converteu - salvar parquet equivalente
        import shutil
        parquet_dest = dbf_dest.with_suffix(".parquet")
        if not parquet_dest.exists():
            shutil.copy2(local_path, parquet_dest)
        return parquet_dest
    if local_path.suffix.lower() == ".zip":
        # POPTBR vem em zip - extrair
        import zipfile
        with zipfile.ZipFile(local_path) as z:
            z.extractall(dbf_dest.parent)
        return dbf_dest
    raise RuntimeError(f"Extensão inesperada: {local_path.suffix}")


# =====================================================
# 1) SINAN-TB
# =====================================================
async def download_sinan_tb(years: Iterable[int]) -> dict[int, dict]:
    from pysus.api import PySUSClient
    from pysus.api.ftp.databases import SINAN

    client = PySUSClient()
    ftp = await client.get_ftp()
    sinan = SINAN(client=ftp)

    print("[SINAN] Carregando catálogo...")
    content = await sinan.content
    tube_files = [f for f in content if "TUBE" in getattr(f, "name", "").upper()]
    print(f"[SINAN] {len(tube_files)} arquivos TUBE no catálogo.")

    resultado: dict[int, dict] = {}
    for year in years:
        yy = f"{year % 100:02d}"
        name = f"TUBEBR{yy}.dbc"
        dest = DATA_RAW / f"TUBEBR{yy}.dbf"

        if dest.exists():
            print(f"[SINAN] {year}: {dest.name} já existe ({dest.stat().st_size/1e6:.1f} MB), pulando.")
            resultado[year] = {"status": "skipped", "path": str(dest), "situacao": "?"}
            continue

        target = _achar_arquivo(tube_files, name)
        if target is None:
            print(f"[SINAN] {year}: {name} NÃO encontrado.")
            resultado[year] = {"status": "missing"}
            continue

        situacao = _detectar_situacao(target)
        print(f"[SINAN] {year}: baixando {name} ({situacao})...")
        t0 = time.time()
        try:
            final_path = await _baixar_e_decomprimir(client, target, dest)
            dt = time.time() - t0
            sz = final_path.stat().st_size / 1e6
            print(f"[SINAN] {year}: OK em {dt:.1f}s, {sz:.1f} MB → {final_path.name}")
            resultado[year] = {
                "status": "downloaded",
                "situacao": situacao,
                "path": str(final_path),
                "size_mb": round(sz, 1),
            }
        except Exception as e:
            print(f"[SINAN] {year}: ERRO {type(e).__name__}: {e}")
            resultado[year] = {"status": "error", "msg": f"{type(e).__name__}: {e}"}

    return resultado


# =====================================================
# 2) SIM-DO (Rio de Janeiro)
# =====================================================
async def download_sim_rj(years: Iterable[int]) -> dict[int, dict]:
    from pysus.api import PySUSClient
    from pysus.api.ftp.databases import SIM

    client = PySUSClient()
    ftp = await client.get_ftp()
    sim = SIM(client=ftp)

    print("[SIM] Carregando catálogo...")
    content = await sim.content
    rj_files = [f for f in content if f.name.upper().startswith("DORJ")]
    print(f"[SIM] {len(rj_files)} arquivos DORJ no catálogo.")

    resultado: dict[int, dict] = {}
    for year in years:
        # SIM usa 4 dígitos (DORJ{AAAA}.dbc)
        name_dbc = f"DORJ{year}.dbc"
        name_DBC = f"DORJ{year}.DBC"
        dest = DATA_RAW / f"DORJ{year}.dbf"

        if dest.exists():
            print(f"[SIM] {year}: {dest.name} já existe ({dest.stat().st_size/1e6:.1f} MB), pulando.")
            resultado[year] = {"status": "skipped", "path": str(dest)}
            continue

        target = _achar_arquivo(rj_files, name_dbc) or _achar_arquivo(rj_files, name_DBC)
        if target is None:
            print(f"[SIM] {year}: DORJ{year} NÃO encontrado.")
            resultado[year] = {"status": "missing"}
            continue

        print(f"[SIM] {year}: baixando {target.name}...")
        t0 = time.time()
        try:
            final_path = await _baixar_e_decomprimir(client, target, dest)
            dt = time.time() - t0
            sz = final_path.stat().st_size / 1e6
            print(f"[SIM] {year}: OK em {dt:.1f}s, {sz:.1f} MB → {final_path.name}")
            resultado[year] = {
                "status": "downloaded",
                "path": str(final_path),
                "size_mb": round(sz, 1),
            }
        except Exception as e:
            print(f"[SIM] {year}: ERRO {type(e).__name__}: {e}")
            resultado[year] = {"status": "error", "msg": f"{type(e).__name__}: {e}"}

    return resultado


# =====================================================
# 3) IBGE - POPTBR (totais municipais)
# =====================================================
async def download_ibge_pop(years: Iterable[int]) -> dict[int, dict]:
    from pysus.api import PySUSClient
    from pysus.api.ftp.databases import IBGEDATASUS

    client = PySUSClient()
    ftp = await client.get_ftp()
    ibge = IBGEDATASUS(client=ftp)

    print("[IBGE] Carregando catálogo...")
    content = await ibge.content
    pop_files = [f for f in content if f.name.upper().startswith("POPTBR")]
    print(f"[IBGE] {len(pop_files)} arquivos POPTBR no catálogo.")

    resultado: dict[int, dict] = {}
    for year in years:
        yy = f"{year % 100:02d}"
        name = f"POPTBR{yy}.zip"
        dest_marker = DATA_RAW / f"POPTBR{yy}.dbf"  # esperamos que zip extraia .dbf

        if dest_marker.exists():
            print(f"[IBGE] {year}: {dest_marker.name} já existe, pulando.")
            resultado[year] = {"status": "skipped", "path": str(dest_marker)}
            continue

        target = _achar_arquivo(pop_files, name)
        if target is None:
            print(f"[IBGE] {year}: {name} NÃO encontrado.")
            resultado[year] = {"status": "missing"}
            continue

        print(f"[IBGE] {year}: baixando {name}...")
        t0 = time.time()
        try:
            final_path = await _baixar_e_decomprimir(client, target, dest_marker)
            dt = time.time() - t0
            extracted = sorted(DATA_RAW.glob(f"POPTBR{yy}*"))
            print(f"[IBGE] {year}: OK em {dt:.1f}s → {[p.name for p in extracted]}")
            resultado[year] = {
                "status": "downloaded",
                "files": [str(p) for p in extracted],
            }
        except Exception as e:
            print(f"[IBGE] {year}: ERRO {type(e).__name__}: {e}")
            resultado[year] = {"status": "error", "msg": f"{type(e).__name__}: {e}"}

    return resultado


# =====================================================
# 4) IBGE POPSVS (estratificado por município × sexo × idade)
# =====================================================
def download_popsvs(years: Iterable[int]) -> dict[int, dict]:
    """Baixa POPSBR{YY}.zip do FTP direto do DATASUS (não exposto pelo PySUS).

    Path: /dissemin/publicos/IBGE/POPSVS/POPSBR{YY}.zip
    Conteúdo: 1 DBF interno (POP{YY}.dbf) com colunas
        [COD_MUN(IBGE 7-dig), ANO, SEXO(1=M, 2=F), IDADE(0..80+), POP]
    """
    import ftplib
    import zipfile

    resultado: dict[int, dict] = {}
    ftp_host = "ftp.datasus.gov.br"
    ftp_path = "/dissemin/publicos/IBGE/POPSVS"

    for year in years:
        yy = f"{year % 100:02d}"
        zip_name = f"POPSBR{yy}.zip"
        zip_dest = DATA_RAW / zip_name
        dbf_dest = DATA_RAW / f"POP{yy}.dbf"  # nome canônico do DBF interno

        if dbf_dest.exists():
            print(f"[POPSVS] {year}: {dbf_dest.name} já existe, pulando.")
            resultado[year] = {"status": "skipped", "path": str(dbf_dest)}
            continue

        print(f"[POPSVS] {year}: baixando {zip_name} via FTP...")
        t0 = time.time()
        try:
            if not zip_dest.exists():
                ftp = ftplib.FTP(ftp_host, timeout=60)
                ftp.login()
                ftp.cwd(ftp_path)
                with open(zip_dest, "wb") as f:
                    ftp.retrbinary(f"RETR {zip_name}", f.write)
                ftp.quit()

            # Extrair DBF (caso ainda não tenha sido)
            with zipfile.ZipFile(zip_dest) as z:
                z.extractall(DATA_RAW)
            extracted = list(DATA_RAW.glob(f"POP{yy}*.dbf"))
            dt = time.time() - t0
            sz = extracted[0].stat().st_size / 1e6 if extracted else 0
            print(f"[POPSVS] {year}: OK em {dt:.1f}s, {sz:.1f} MB → {[p.name for p in extracted]}")
            resultado[year] = {
                "status": "downloaded",
                "files": [str(p) for p in extracted],
            }
        except Exception as e:
            print(f"[POPSVS] {year}: ERRO {type(e).__name__}: {e}")
            resultado[year] = {"status": "error", "msg": f"{type(e).__name__}: {e}"}

    return resultado


# =====================================================
# Main
# =====================================================
async def main() -> None:
    print("=" * 72)
    print(" 01_extracao.py — Aquisição de microdados (DATASUS/IBGE)")
    print(f" Janela: {min(ANOS_ESTUDO)}-{max(ANOS_ESTUDO)} | Destino: {DATA_RAW}")
    print("=" * 72)

    t_total = time.time()

    print("\n>>> ETAPA 1/4: SINAN-TB (TUBEBR{YY}.dbc) 2014-2023")
    r_sinan = await download_sinan_tb(ANOS_ESTUDO)

    print("\n>>> ETAPA 2/4: SIM-DO (DORJ{AAAA}.dbc) 2014-2023")
    r_sim = await download_sim_rj(ANOS_ESTUDO)

    print("\n>>> ETAPA 3/4: IBGE POPTBR (POPTBR{YY}.zip) 2014-2023")
    r_ibge = await download_ibge_pop(ANOS_ESTUDO)

    print("\n>>> ETAPA 4/4: IBGE POPSVS (POPSBR{YY}.zip) 2014-2023 [município × sexo × idade]")
    r_popsvs = download_popsvs(ANOS_ESTUDO)

    print("\n" + "=" * 72)
    print(" RESUMO DA EXTRAÇÃO")
    print("=" * 72)
    for nome, r in [("SINAN-TB", r_sinan), ("SIM-DO RJ", r_sim),
                    ("IBGE POPTBR", r_ibge), ("IBGE POPSVS", r_popsvs)]:
        ok = sum(1 for v in r.values() if v.get("status") in ("downloaded", "skipped"))
        err = sum(1 for v in r.values() if v.get("status") == "error")
        miss = sum(1 for v in r.values() if v.get("status") == "missing")
        print(f"  {nome:14s}: {ok}/{len(r)} OK | erros={err} | missing={miss}")

    print(f"\nTempo total: {(time.time() - t_total):.1f}s")
    print(f"Próximo passo: rodar 04_codigo/02_limpeza.py")


if __name__ == "__main__":
    asyncio.run(main())
