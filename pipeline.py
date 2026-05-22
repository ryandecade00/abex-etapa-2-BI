"""
Pipeline de Tratamento de Dados - Contábil / Fiscal / Folha
Uso: python pipeline_dados.py
"""

import os
import re
import pandas as pd
from pathlib import Path
from datetime import datetime

# ──────────────────────────────────────────────
# CONFIGURAÇÃO
# ──────────────────────────────────────────────

PASTAS = {
    "contabil": Path("contabil"),
    "fiscal":   Path("fiscal"),
    "folha":    Path("folha"),
}

SAIDA = Path("output_tratado")
SAIDA.mkdir(exist_ok=True)

LOG_LINHAS: list[str] = []


def log(msg: str):
    print(msg)
    LOG_LINHAS.append(msg)


# ──────────────────────────────────────────────
# UTILITÁRIOS GERAIS
# ──────────────────────────────────────────────

def normalizar_colunas(df: pd.DataFrame) -> pd.DataFrame:
    """Remove espaços, acentos simples e padroniza nomes de colunas."""
    df.columns = (
        df.columns
        .str.strip()
        .str.upper()
        .str.replace(r"\s+", "_", regex=True)
        .str.replace(r"[^A-Z0-9_]", "", regex=True)
    )
    return df


def remover_duplicatas(df: pd.DataFrame, origem: str) -> pd.DataFrame:
    antes = len(df)
    df = df.drop_duplicates()
    removidos = antes - len(df)
    if removidos:
        log(f"  [DUPLICATAS] {origem}: {removidos} linha(s) removida(s)")
    return df


def tratar_vazios(df: pd.DataFrame, origem: str) -> pd.DataFrame:
    """
    Estratégia:
    - Colunas numéricas  → preenche com 0
    - Colunas de texto   → preenche com 'NAO_INFORMADO'
    - Colunas de data    → mantém NaT (sem inferência)
    """
    for col in df.columns:
        nulos = df[col].isna().sum()
        if nulos == 0:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(0)
            log(f"  [VAZIO] {origem} | {col}: {nulos} nulo(s) → 0")
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            log(f"  [VAZIO] {origem} | {col}: {nulos} data(s) nula(s) → mantidas como NaT")
        else:
            df[col] = df[col].fillna("NAO_INFORMADO")
            log(f"  [VAZIO] {origem} | {col}: {nulos} nulo(s) → 'NAO_INFORMADO'")
    return df


def padronizar_texto(df: pd.DataFrame) -> pd.DataFrame:
    """Strip + upper em colunas object."""
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip().str.upper()
    return df


def detectar_e_converter_datas(df: pd.DataFrame, origem: str) -> pd.DataFrame:
    """
    Tenta converter colunas cujos nomes sugerem datas.
    Formatos aceitos: DD/MM/YYYY, YYYY-MM-DD, DD-MM-YYYY, YYYYMMDD.
    """
    candidatas = [c for c in df.columns if re.search(r"DATA|DATE|DT_|_DT|VENC|COMP", c)]
    for col in candidatas:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            continue
        convertida = pd.to_datetime(
            df[col],
            dayfirst=True,
            errors="coerce",
            infer_datetime_format=True,
        )
        nulos_antes = df[col].isna().sum()
        nulos_depois = convertida.isna().sum()
        df[col] = convertida
        log(f"  [DATA] {origem} | {col}: convertida "
            f"({nulos_depois - nulos_antes} falha(s) de parse → NaT)")
    return df


def padronizar_cpf_cnpj(df: pd.DataFrame) -> pd.DataFrame:
    """Deixa somente dígitos em colunas de CPF/CNPJ."""
    candidatas = [c for c in df.columns if re.search(r"CPF|CNPJ|DOC", c)]
    for col in candidatas:
        df[col] = (
            df[col].astype(str)
            .str.replace(r"[^\d]", "", regex=True)
            .str.strip()
        )
    return df


def criar_coluna_origem(df: pd.DataFrame, modulo: str, arquivo: str) -> pd.DataFrame:
    df["_MODULO"] = modulo
    df["_ARQUIVO"] = arquivo
    return df


# ──────────────────────────────────────────────
# REGRAS POR MÓDULO
# ──────────────────────────────────────────────

def regras_contabil(df: pd.DataFrame, origem: str) -> pd.DataFrame:
    # Garante que valores monetários sejam numéricos
    monetarias = [c for c in df.columns if re.search(r"VALOR|DEBITO|CREDITO|SALDO", c)]
    for col in monetarias:
        df[col] = pd.to_numeric(
            df[col].astype(str).str.replace(r"[R$\.\s]", "", regex=True).str.replace(",", "."),
            errors="coerce",
        ).fillna(0)

    # Coluna auxiliar: saldo líquido (débito - crédito), se ambas existirem
    if "DEBITO" in df.columns and "CREDITO" in df.columns:
        df["_SALDO_LIQUIDO"] = df["DEBITO"] - df["CREDITO"]
        log(f"  [AUX] {origem}: coluna '_SALDO_LIQUIDO' criada")

    return df


def regras_fiscal(df: pd.DataFrame, origem: str) -> pd.DataFrame:
    # Padroniza CFOP para 4 dígitos
    if "CFOP" in df.columns:
        df["CFOP"] = (
            df["CFOP"].astype(str)
            .str.replace(r"[^\d]", "", regex=True)
            .str.zfill(4)
        )
        log(f"  [PADR] {origem}: CFOP padronizado para 4 dígitos")

    # CST / CSOSN → 3 dígitos
    for col in [c for c in df.columns if re.search(r"^CST|CSOSN", c)]:
        df[col] = df[col].astype(str).str.replace(r"[^\d]", "", regex=True).str.zfill(3)
        log(f"  [PADR] {origem}: {col} padronizado para 3 dígitos")

    # Coluna auxiliar: tipo de operação pelo primeiro dígito do CFOP
    if "CFOP" in df.columns:
        df["_TIPO_OP"] = df["CFOP"].str[0].map(
            {"1": "ENTRADA_INTRA", "2": "ENTRADA_INTER", "3": "ENTRADA_EXT",
             "5": "SAIDA_INTRA",   "6": "SAIDA_INTER",  "7": "SAIDA_EXT"}
        ).fillna("OUTRO")
        log(f"  [AUX] {origem}: coluna '_TIPO_OP' criada a partir do CFOP")

    return df


def regras_folha(df: pd.DataFrame, origem: str) -> pd.DataFrame:
    # Garante competência no formato YYYY-MM
    if "COMPETENCIA" in df.columns:
        df["COMPETENCIA"] = pd.to_datetime(
            df["COMPETENCIA"], dayfirst=True, errors="coerce"
        ).dt.to_period("M").astype(str)
        log(f"  [DATA] {origem}: COMPETENCIA normalizada para YYYY-MM")

    # Verifica se salário base é positivo
    if "SALARIO" in df.columns or "SALARIO_BASE" in df.columns:
        col_sal = "SALARIO" if "SALARIO" in df.columns else "SALARIO_BASE"
        negativos = (df[col_sal] < 0).sum()
        if negativos:
            log(f"  [INCONSIST] {origem} | {col_sal}: {negativos} valor(es) negativo(s) detectado(s)")
            df[col_sal] = df[col_sal].abs()

    # Padroniza categoria/cargo
    for col in [c for c in df.columns if re.search(r"CARGO|FUNCAO|CATEGORIA|DEPTO", c)]:
        df[col] = df[col].astype(str).str.strip().str.upper()

    return df


REGRAS = {
    "contabil": regras_contabil,
    "fiscal":   regras_fiscal,
    "folha":    regras_folha,
}


# ──────────────────────────────────────────────
# PROCESSAMENTO
# ──────────────────────────────────────────────

def processar_arquivo(caminho: Path, modulo: str) -> pd.DataFrame | None:
    nome = caminho.name
    log(f"\n{'─'*60}")
    log(f"Arquivo : {caminho}")

    try:
        xls = pd.ExcelFile(caminho)
        abas = xls.sheet_names
        frames = []

        for aba in abas:
            df = pd.read_excel(xls, sheet_name=aba, dtype=str)  # lê tudo como str primeiro
            log(f"  Aba '{aba}': {df.shape[0]} linhas × {df.shape[1]} colunas")

            # converte numéricos após leitura segura
            df = normalizar_colunas(df)
            df = remover_duplicatas(df, f"{nome}[{aba}]")
            df = padronizar_texto(df)
            df = detectar_e_converter_datas(df, f"{nome}[{aba}]")
            df = padronizar_cpf_cnpj(df)

            # converte colunas numéricas (exceto as já detectadas como datas)
            for col in df.columns:
                if pd.api.types.is_datetime64_any_dtype(df[col]):
                    continue
                tentativa = pd.to_numeric(df[col], errors="ignore")
                if tentativa.dtype != object:
                    df[col] = tentativa

            df = tratar_vazios(df, f"{nome}[{aba}]")
            df = REGRAS[modulo](df, f"{nome}[{aba}]")
            df = criar_coluna_origem(df, modulo, nome)
            df["_ABA"] = aba
            frames.append(df)

        return pd.concat(frames, ignore_index=True) if frames else None

    except Exception as e:
        log(f"  [ERRO] Não foi possível processar {nome}: {e}")
        return None


def processar_modulo(modulo: str, pasta: Path) -> pd.DataFrame | None:
    if not pasta.exists():
        log(f"\n[AVISO] Pasta '{pasta}' não encontrada — módulo '{modulo}' ignorado.")
        return None

    arquivos = list(pasta.glob("*.xlsx")) + list(pasta.glob("*.xls"))
    if not arquivos:
        log(f"\n[AVISO] Nenhum arquivo Excel em '{pasta}'.")
        return None

    log(f"\n{'='*60}")
    log(f"MÓDULO: {modulo.upper()} ({len(arquivos)} arquivo(s))")

    partes = [processar_arquivo(a, modulo) for a in arquivos]
    partes = [p for p in partes if p is not None]
    return pd.concat(partes, ignore_index=True) if partes else None


# ──────────────────────────────────────────────
# RELAÇÕES ENTRE MÓDULOS (pós-consolidação)
# ──────────────────────────────────────────────

def analisar_relacoes(dfs: dict[str, pd.DataFrame]):
    log(f"\n{'='*60}")
    log("ANÁLISE DE RELAÇÕES ENTRE MÓDULOS")

    contabil = dfs.get("contabil")
    fiscal   = dfs.get("fiscal")
    folha    = dfs.get("folha")

    # Relação fiscal ↔ contábil pelo CNPJ/CPF
    for a, b, nome_a, nome_b in [
        (fiscal, contabil, "fiscal", "contabil"),
        (folha,  contabil, "folha",  "contabil"),
    ]:
        if a is None or b is None:
            continue
        chaves_a = set(a.columns) & {"CPF", "CNPJ"}
        chaves_b = set(b.columns) & {"CPF", "CNPJ"}
        comum = chaves_a & chaves_b
        for chave in comum:
            so_a = set(a[chave].unique()) - set(b[chave].unique())
            so_b = set(b[chave].unique()) - set(a[chave].unique())
            log(f"  [{nome_a} ↔ {nome_b}] via {chave}: "
                f"{len(so_a)} chave(s) apenas em {nome_a}, "
                f"{len(so_b)} chave(s) apenas em {nome_b}")


# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────

def main():
    inicio = datetime.now()
    log(f"Início: {inicio:%Y-%m-%d %H:%M:%S}")

    resultados: dict[str, pd.DataFrame] = {}

    for modulo, pasta in PASTAS.items():
        df = processar_modulo(modulo, pasta)
        if df is not None:
            resultados[modulo] = df
            destino = SAIDA / f"{modulo}_tratado.xlsx"
            df.to_excel(destino, index=False)
            log(f"\n  ✔ Salvo: {destino} ({len(df)} linhas)")

    analisar_relacoes(resultados)

    # Salva log
    log_path = SAIDA / "pipeline_log.txt"
    log_path.write_text("\n".join(LOG_LINHAS), encoding="utf-8")

    fim = datetime.now()
    log(f"\nConcluído em {(fim - inicio).seconds}s — log salvo em {log_path}")


if __name__ == "__main__":
    main()