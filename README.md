# Tuberculose em Macaé vs. Município do Rio de Janeiro (2014–2023)

Pacote de reprodutibilidade — dados agregados, código e relatório técnico

Estudo ecológico descritivo de séries temporais comparando a incidência e a
tendência temporal da tuberculose entre o município de Macaé e o município
do Rio de Janeiro, com o restante do estado do Rio de Janeiro como referência,
no período de 2014 a 2023. Conduzido segundo as diretrizes STROBE e
RECORD para estudos observacionais com dados secundários.

| | |
|---|---|
| Discente | Máryo Lukas Araújo Lagares — ORCID [0009-0007-6583-7142](https://orcid.org/0009-0007-6583-7142) |
| Orientadora | Profa. Dra. Danielle Pereira Vieira Silveira — ORCID [0000-0002-8637-493X](https://orcid.org/0000-0002-8637-493X) |
| Programa | PINC — Programa de Iniciação Científica, UFRJ-Macaé |
| Pré-registro | OSF — DOI [10.17605/OSF.IO/JP69Z](https://doi.org/10.17605/OSF.IO/JP69Z) |
| Janela | 2014–2023 (10 anos) |
| Desenho | Ecológico descritivo de séries temporais, dois grupos + referência estadual |

---

## Como navegar este pacote

As pastas são numeradas na ordem de leitura do estudo — do planejamento ao
manuscrito. Para acompanhar o raciocínio de ponta a ponta, basta percorrê-las em
sequência:

| Pasta             | Conteúdo                                                                                  | Para que serve                                             |
| ----------------- | ----------------------------------------------------------------------------------------- | ---------------------------------------------------------- |
| `01_protocolo/`   | Protocolo pré-registrado (PDF) + checklist STROBE/RECORD                                  | O que foi planejado e registrado antes da análise      |
| `02_literatura/`  | Estratégia de busca, tabela de evidências, análise de lacunas                             | O estado da arte e a justificativa do estudo               |
| `03_dados/`       | Dicionário de variáveis, relatório de qualidade e denominadores populacionais (agregados) | As bases utilizadas e como foram tratadas                  |
| `04_codigo/`      | Scripts de extração, limpeza e análise + `requisitos.txt`                                 | Como a análise foi conduzida e como reproduzi-la           |
| `05_resultados/`  | Tabelas (`tabelas/`) e figuras (`figuras/`)                                               | Os resultados, prontos para conferência                    |
| `06_relatorio/`   | Relatório técnico em PDF e DOCX                                           | A leitura principal, com métodos e discussão completos |
| `07_referencias/` | Bibliografia comentada, BibTeX e estilo de citação                                        | As fontes citadas no relatório                             |
| `08_manuscrito/`  | Manuscrito destilado para submissão, em subpastas `PT/` e `EN/` (PDF/DOCX + material suplementar) | A versão destilada para submissão a periódico              |

> Por onde começar: abra `06_relatorio/Relatorio_IC_Tuberculose_Macae_RJ.pdf` para a
> leitura completa, ou veja a síntese de resultados ao final deste arquivo.

## Estrutura de arquivos

```
Projeto_TB_Macae_vs_Rio/
├── README.md                          ← este arquivo
├── 01_protocolo/
│   ├── PROTOCOLO_v1.0.pdf              ← protocolo pré-registrado
│   └── STROBE_RECORD_checklist.docx
├── 02_literatura/                     ← estratégia de busca, tabela de evidências, análise de lacunas
├── 03_dados/
│   └── processados/
│       ├── DICIONARIO.docx              ← dicionário de variáveis
│       ├── QUALIDADE.docx               ← fluxograma de seleção, missings, cross-check SIM × SINAN
│       ├── populacoes.parquet         ← denominadores POPSVS por sexo × faixa etária × ano × município
│       └── populacoes_totais.parquet  ← denominadores agregados por município × ano
├── 04_codigo/
│   ├── requisitos.txt               ← dependências Python
│   ├── utils.py                       ← constantes geográficas + helpers DATASUS/DBC
│   ├── 01_extracao.py                 ← baixa SINAN-TB + SIM-DO + IBGE do DATASUS
│   ├── 02_limpeza.py                  ← gera o dataset analítico
│   ├── 02b_populacoes.py              ← painel populacional (denominadores)
│   ├── 03_descritivo.py               ← Tabela 1, distribuições, taxas brutas (IC95% Poisson)
│   ├── 04_inferencial.py              ← padronização WHO, IRR Poisson GLM, sensibilidades
│   ├── 08_joinpoint_nci.py            ← regressão joinpoint (método NCI/Kim 2000, teste de permutação)
│   ├── 12_gerar_figuras.py            ← gera as figuras em PT e EN (matplotlib, vetorial)
│   └── _validar_situa_ence.py         ← validação cruzada dos códigos de desfecho (SITUA_ENCE × SIM-DO)
├── 05_resultados/
│   ├── tabelas/                       ← tabelas agregadas (mascaradas n<5)
│   └── figuras/                       ← figuras bilíngues
│       ├── PT/{SVG,PDF,PNG}/          ← Figura_1..8 (português)
│       └── EN/{SVG,PDF,PNG}/          ← Figura_1..8 (inglês)
├── 06_relatorio/
│   ├── Relatorio_IC_Tuberculose_Macae_RJ.pdf       ← relatório técnico (PDF, exportado do Word)
│   └── Relatorio_IC_Tuberculose_Macae_RJ.docx      ← idem (editável)
├── 07_referencias/
│   ├── REFERÊNCIAS.docx                 ← bibliografia comentada (com DOIs)
│   ├── referencias.bib                ← versão BibTeX (importável no Zotero)
│   └── vancouver.csl                  ← estilo de citação Vancouver
└── 08_manuscrito/                     ← manuscrito destilado para submissão (bilíngue)
    ├── PT/                            ← versão em português
    │   ├── Manuscrito_TB_Macae_RJ_PT.pdf / .docx
    │   └── Material_Suplementar_TB_Macae_RJ.pdf / .docx
    └── EN/                            ← versão em inglês
        ├── Manuscrito_TB_Macae_RJ_EN.pdf / .docx
        └── Supplementary_Material_TB_Macae_RJ.pdf / .docx
```

As figuras são fornecidas em duas línguas (`PT/` e `EN/`) e, em cada uma, em três formatos:
SVG/ e PDF/ (vetoriais, qualidade de publicação) e PNG/ (300 dpi, visualização rápida). São as
figuras do relatório técnico e do manuscrito; o texto interno (títulos, eixos, legendas) é localizado por
idioma (p. ex. OMS/WHO; "regressão de Joinpoint"/"Joinpoint regression").

## Fontes de dados

Todos os dados primários são de acesso público via DATASUS e IBGE:

- SINAN-TB — Sistema de Informação de Agravos de Notificação, agravo Tuberculose.
  Filtragem por município de residência (`ID_MN_RESI`), nunca por notificação.
- SIM-DO — Sistema de Informação sobre Mortalidade (declarações de óbito, RJ),
  usado em cross-check de óbitos por TB (CID A15–A19).
- IBGE / POPSVS — denominadores populacionais por sexo, faixa etária e ano.

Códigos geográficos (em `04_codigo/utils.py`):
Macaé = SINAN `330240` / IBGE `3302403`; RJ-município = SINAN `330455` / IBGE `3304557`.

## Reprodutibilidade

```powershell
# 1. Ambiente (Python 3.13)
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r 04_codigo/requisitos.txt

# 2. (Opcional) Regerar o dataset analítico a partir do DATASUS
python 04_codigo/01_extracao.py     # baixa os arquivos brutos do DATASUS/IBGE
python 04_codigo/02_limpeza.py      # produz o dataset analítico nível-caso
python 04_codigo/02b_populacoes.py  # consolida os denominadores populacionais

# 3. Análises (produzem as tabelas e figuras já incluídas)
python 04_codigo/03_descritivo.py
python 04_codigo/04_inferencial.py
python 04_codigo/08_joinpoint_nci.py
python 04_codigo/12_gerar_figuras.py        # figuras em PT (use "en" para inglês)
python 04_codigo/12_gerar_figuras.py en
```

> Caminhos: os scripts resolvem todos os diretórios de entrada e saída relativamente
> à raiz deste pacote (`03_dados/`, `05_resultados/`). Basta executá-los a partir da raiz,
> na ordem acima — nenhum ajuste manual de caminho é necessário.

## Política de privacidade e dados não incluídos

Este pacote segue uma regra estrita de proteção: toda célula de contagem com
n < 5 é mascarada como `<5` nas tabelas publicáveis (Macaé tem ~246 mil
habitantes; contagens pequenas poderiam reidentificar indivíduos).

Por coerência com essa política, não estão incluídos neste pacote público:

- os microdados nível-indivíduo (um registro por caso de TB, com idade, sexo,
  status HIV, desfecho e datas);
- as tabelas sem mascaramento (com contagens reais < 5).

Esses materiais de acesso restrito existem em um pacote separado, fora deste
bundle, disponível apenas à equipe do projeto, à orientação e ao CEP. Qualquer
pessoa pode regenerar os microdados do zero a partir das fontes públicas do
DATASUS executando `04_codigo/01_extracao.py` seguido de `04_codigo/02_limpeza.py`.

## Principais resultados (síntese)

- Incidência padronizada 2023: Macaé 60,1/100 mil vs. RJ-município 102,7/100 mil.
- Razão de incidência (IRR) Macaé vs. RJ-mun, Poisson GLM ajustado por idade,
  sexo e ano: 0,516 [IC95% 0,487–0,546] — Macaé com ~48% menor incidência,
  robusto em todas as análises de sensibilidade.
- Tendência (joinpoint): Macaé com queda 2014–2018 seguida de recuperação
  ascendente pós-2018; RJ-município com tendência ascendente linear.

Detalhes, intervalos de confiança e discussão completa no relatório técnico.

## Licença

Este pacote adota licença dupla (ver [`LICENSE.md`](./LICENSE.md)):

- CC BY 4.0 — textos, tabelas, figuras e demais conteúdos.
- MIT — código em `04_codigo/`.
