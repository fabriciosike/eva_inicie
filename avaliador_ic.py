#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Avaliador de projetos de Iniciação Científica (local, com Ollama).

Estratégia:
  1. Extrai do PDF a SEÇÃO correspondente a cada critério (por títulos);
     se não achar, cai para busca vetorial (Chroma) como plano B.
  2. Faz UMA chamada ao LLM por critério, com saída estruturada (JSON schema):
     o modelo só responde "o elemento X está presente? sim/não", dá uma
     nota de qualidade 0-3 e cita uma evidência literal.
  3. O Python calcula a nota (o LLM não faz conta) e verifica se a evidência
     citada realmente existe no trecho.

Uso:
    python avaliador_ic.py proj_2.pdf
    python avaliador_ic.py proj_2.pdf --modelo qwen2.5:7b --calibracao 1.1
    python avaliador_ic.py proj_2.pdf --titulo "Título exato do projeto"

Requisitos: langchain-community, langchain-text-splitters, langchain-ollama,
langchain-chroma, pydantic, pypdf, e o Ollama rodando com os modelos baixados
(llama3.2:3b ou outro, e nomic-embed-text).
"""

import argparse
import bisect
import hashlib
import json
import os
import re
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from pydantic import Field, create_model
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, SystemMessage

# ----------------------------------------------------------------------
# CONFIGURAÇÃO GERAL
# ----------------------------------------------------------------------
MODELO_LLM_PADRAO = os.getenv("MODELO_LLM", "llama3.2:3b")
MODELO_EMBED = "nomic-embed-text"
PASTA_DB = "./chroma_db"
FORCAR_CPU = False             # ligado por --cpu (vale também para o modelo de embeddings)
PASTA_CACHE = "./cache_llm"   # respostas do LLM já obtidas (mesmo prompt + modelo = não chama de novo)

# Nota = max * (PESO_COBERTURA * cobertura + PESO_QUALIDADE * qualidade/3)
PESO_COBERTURA = 0.7
PESO_QUALIDADE = 0.3

# Máximo de caracteres do trecho enviado ao LLM, por critério
MAX_CHARS = {1: 400, 2: 1800, 3: 2000, 4: 2400, 5: 4500, 6: 2400, 7: 2400}

# ----------------------------------------------------------------------
# CRITÉRIOS DO EDITAL (rubrica)
#   secao          -> chave em CABECALHOS (para extrair a seção do PDF)
#   elementos      -> checklist true/false que o LLM preenche
#   min_elementos  -> quantos elementos "true" bastam para cobertura de 100%
#                     (padrão: todos). Ajuste conforme o rigor desejado.
# ----------------------------------------------------------------------
CRITERIOS = [
    {
        "id": 1, "nome": "TÍTULO", "secao": "titulo", "max": 0.5,
        "query": "título do projeto tema",
        "instrucao": "O título é conciso e reflete o conteúdo do projeto.",
        "elementos": {
            "conciso": "O título é curto e direto (em geral até ~25 palavras).",
            "reflete_conteudo": "O título é coerente com o tema/objetivo descrito no início do projeto.",
            "indica_objeto_central": "O título deixa claro o objeto ou assunto central da pesquisa.",
        },
    },
    {
        "id": 2, "nome": "RESUMO", "secao": "resumo", "max": 0.5,
        "query": "resumo tema problema objetivo metodologia resultados esperados",
        "instrucao": ("O resumo contém os elementos essenciais para identificar o tema, o foco do problema, "
                      "o objetivo, a metodologia e os principais resultados esperados."),
        "elementos": {
            "tema": "O tema da pesquisa é identificável.",
            "problema": "O problema/foco/lacuna que motiva a pesquisa é indicado.",
            "objetivo": "O objetivo da pesquisa é declarado.",
            "metodologia": "A metodologia (ainda que resumida) é mencionada.",
            "resultados_esperados": "Os resultados esperados são mencionados.",
        },
    },
    {
        "id": 3, "nome": "OBJETIVO GERAL E ESPECÍFICOS", "secao": "objetivos", "max": 1.5,
        "query": "objetivo geral objetivos específicos",
        "instrucao": ("O objetivo geral e os específicos são concisos, compreensíveis, diretos, éticos, viáveis "
                      "e aplicados à área de formação do acadêmico, com vistas à formação do aluno como futuro pesquisador."),
        "elementos": {
            "objetivo_geral_claro": "Há um objetivo geral claramente formulado.",
            "especificos_listados": "Há objetivos específicos listados.",
            "verbos_de_acao": "Os objetivos usam verbos de ação claros e verificáveis (avaliar, comparar, medir...).",
            "especificos_desdobram_geral": "Os específicos desdobram/contribuem para o objetivo geral.",
            "viavel_para_ic": "Os objetivos parecem viáveis para um projeto de IC (escopo e prazo plausíveis).",
            "area_e_formacao": "Estão aplicados à área do acadêmico e favorecem a formação como pesquisador.",
        },
    },
    {
        "id": 4, "nome": "JUSTIFICATIVA", "secao": "justificativa", "max": 1.5,
        "query": "justificativa relevância impacto científico técnico inovação econômico social ambiental",
        "instrucao": ("A justificativa revela os impactos da pesquisa nos aspectos que se aplicam ao projeto "
                      "(científico, técnico, inovador, econômico, social e ambiental)."),
        "min_elementos": 3,  # o edital diz "os aspectos em que se aplicam": 3 de 6 já é cobertura plena
        "elementos": {
            "lacuna_ou_problema": "A justificativa apresenta o problema ou a lacuna que a pesquisa pretende preencher.",
            "impacto_cientifico": "Descreve impacto/contribuição científica.",
            "impacto_tecnico_inovacao": "Descreve impacto técnico ou caráter inovador.",
            "impacto_economico": "Descreve impacto econômico.",
            "impacto_social": "Descreve impacto social (inclui benefício clínico/à população).",
            "impacto_ambiental": "Descreve impacto ambiental.",
        },
    },
    {
        "id": 5, "nome": "MATERIAIS E MÉTODOS", "secao": "metodos", "max": 3.0,
        "query": "materiais e métodos desenho do estudo amostra procedimentos variáveis análise estatística coleta",
        "instrucao": ("Descreve elementos e fases do projeto conforme os aspectos éticos vigentes no país "
                      "(desenho de estudo, população e amostra, instrumentos, procedimentos, variáveis, "
                      "formulários de coleta e análise dos dados)."),
        "elementos": {
            "desenho_do_estudo": "O tipo/desenho do estudo é informado (ex.: in vitro, ensaio clínico, transversal).",
            "populacao_amostra": "Descreve população e amostra (ou corpos de prova/amostras experimentais e seu tamanho).",
            "instrumentos_formularios": "Descreve instrumentos, equipamentos ou formulários de coleta.",
            "procedimentos_fases": "Descreve procedimentos/fases de execução de forma reprodutível.",
            "variaveis": "Define as variáveis (ou desfechos) avaliadas.",
            "analise_dados": "Descreve como os dados serão analisados (ex.: testes estatísticos).",
            "aspectos_eticos": "Trata dos aspectos éticos (CEP/CEUA, TCLE, ou declara que não se aplica).",
        },
    },
    {
        "id": 6, "nome": "RESULTADOS ESPERADOS", "secao": "resultados", "max": 2.0,
        "query": "resultados esperados contribuições população-alvo aluno grupo de pesquisa curso instituição",
        "instrucao": ("Descreve os resultados esperados (para a população-alvo, para o aluno, para o grupo "
                      "de pesquisa, para o curso vinculado e para a instituição)."),
        "min_elementos": 4,  # 4 de 5 públicos = cobertura plena; ajuste para 5 se quiser rigor total
        "elementos": {
            "populacao_alvo": "Descreve resultados/benefícios para a população-alvo.",
            "aluno": "Descreve resultados/benefícios para a formação do aluno.",
            "grupo_de_pesquisa": "Descreve resultados/benefícios para o grupo de pesquisa.",
            "curso_vinculado": "Descreve resultados/benefícios para o curso vinculado.",
            "instituicao": "Descreve resultados/benefícios para a instituição.",
        },
    },
    {
        "id": 7, "nome": "VIABILIDADE", "secao": "viabilidade", "max": 1.0,
        "query": "viabilidade financiamento equipamentos materiais infraestrutura recursos instituição parceira revisão sistemática",
        "instrucao": ("Demonstra a viabilidade do projeto. Se financiado, indica fonte e tipo de financiamento; "
                      "se não, detalha equipamentos e materiais necessários considerando a infraestrutura e "
                      "outros recursos da instituição e de instituições parceiras. "
                      "IMPORTANTE: projetos de revisão sistemática, scoping review, revisão integrativa ou "
                      "outros estudos essencialmente bibliográficos/teóricos NÃO necessitam de equipamentos, "
                      "materiais físicos ou infraestrutura laboratorial; nesses casos, a viabilidade é "
                      "demonstrada pela disponibilidade de orientadores qualificados e acesso a bases de dados, "
                      "sendo suficiente que o texto indique o tipo de estudo e/ou mencione os orientadores."),
        "min_elementos": 1,  # 1 de 4 basta: revisões sistemáticas são viáveis pelo próprio tipo de estudo
        "elementos": {
            "financiamento_ou_declaracao": "Indica fonte e tipo de financiamento OU declara que não há financiamento.",
            "equipamentos_materiais": "Detalha os equipamentos e materiais necessários.",
            "infraestrutura_disponivel": "Indica a infraestrutura/recursos disponíveis na instituição ou em parceiras.",
            "viabilidade_revisao_teorica": (
                "O projeto é uma revisão sistemática, scoping review, revisão integrativa, revisão narrativa "
                "ou outro estudo puramente bibliográfico/teórico, o que torna a viabilidade implícita "
                "(não requer equipamentos ou infraestrutura física além de orientadores e acesso a bases de dados)."
            ),
        },
    },
]

# ----------------------------------------------------------------------
# CABEÇALHOS usados para recortar seções do PDF
# Um título é reconhecido no INÍCIO da linha (numeração opcional: "3.", "III.").
# Vale como título se: (a) o resto da linha é curto (até 40 caracteres), ou
# (b) está em MAIÚSCULAS seguido de ":" com texto na mesma linha
#     (ex.: "RESUMO: Este projeto avalia..."), ou é "Título: ..." em qualquer caixa.
# Ajuste conforme o modelo de projeto da sua instituição (rode com --diagnostico).
# ----------------------------------------------------------------------
CABECALHOS = {
    "titulo": [r"t[ií]tulo"],
    "resumo": [r"resumo"],
    "objetivos": [r"objetivos?"],
    "justificativa": [r"justificativa", r"relev[aâ]ncia"],
    "metodos": [r"materiais? e m[eé]todos?", r"metodologia"],
    "resultados": [r"resultados? esperados?", r"resultados? e impactos? esperados?",
                   r"impactos? esperados?"],
    "viabilidade": [r"viabilidade", r"infraestrutura", r"or[cç]amento",
                    r"recursos? dispon[ií]veis", r"financiamento"],
    # seções que só servem para marcar o FIM das anteriores
    "outro": [r"introdu[cç][aã]o", r"revis[aã]o (?:da )?literatura", r"referencial te[oó]rico",
              r"fundamenta[cç][aã]o te[oó]rica", r"hip[oó]teses?", r"cronograma",
              r"refer[eê]ncias", r"bibliografia", r"anexos?", r"ap[eê]ndices?",
              r"abstract", r"palavras[- ]chave", r"considera[cç][oõ]es finais"],
}
MAX_RESTO_TITULO = 40

PADROES = {
    chave: re.compile(
        r"^[ \t]*(?P<num>(?:\d+(?:\.\d+)*[\.\)\-–]?|[IVXLC]+[\.\)\-–])[ \t]*)?(?P<kw>%s)\b" % "|".join(alts),
        re.IGNORECASE,
    )
    for chave, alts in CABECALHOS.items()
}


def classificar_linha(linha: str):
    """Se a linha é um título de seção, retorna (chave, deslocamento_onde_comeca_o_corpo)."""
    if not linha.strip() or len(linha) > 200:
        return None
    for chave, padrao in PADROES.items():
        m = padrao.match(linha)
        if not m:
            continue
        resto = linha[m.end():]
        if m.group("num") and m.group("kw").isupper():
            # Ex.: "5. JUSTIFICATIVA (Revela os impactos ... ). Máximo de 1500 caracteres."
            # O corpo começa no "(" da instrução do edital (removida depois) ou no fim da linha.
            par = linha.find("(", m.end())
            return chave, (par if par != -1 else len(linha))
        mi = re.match(r"([^:\n]{0,40}):", resto)
        if mi:
            texto_apos = resto[mi.end():].strip()
            if not texto_apos:
                return chave, len(linha)                    # "RESUMO:" sozinho na linha
            if (m.group("kw") + mi.group(1)).isupper() or chave == "titulo":
                return chave, m.end() + mi.end()            # "RESUMO: texto..." / "Título: texto..."
            return None                                      # "Objetivo: ..." no meio de um parágrafo
        # título sem numeração: resto curto e SEM cara de frase ("Resultados esperados? Esta linha..." não é título)
        if len(resto.strip()) <= MAX_RESTO_TITULO and not re.search(r"[.?!]\s+\S", resto):
            return chave, len(linha)
        return None
    return None


# ----------------------------------------------------------------------
# UTILITÁRIOS
# ----------------------------------------------------------------------
def calcular_hash_pdf(caminho: str) -> str:
    h = hashlib.md5()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(65536), b""):
            h.update(bloco)
    return h.hexdigest()


def normalizar(txt: str) -> str:
    txt = re.sub(r"-\s*\n\s*", "", txt)          # junta palavras hifenizadas na quebra de linha
    txt = re.sub(r"\s+", " ", txt)
    return txt.lower().strip()


def limpar(txt: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", txt).strip()


# Instrução do edital impressa logo após o título da seção, ex.:
# "(Contém elementos essenciais ... esperados). Máximo de 2000 caracteres."
INSTRUCAO_EDITAL = re.compile(
    r"^\s*\(.*?\)\.?\s*(?:M[aá]ximo\s+de\s+\d+\s+caracteres\.?)?\s*", re.DOTALL | re.IGNORECASE
)

# Onde termina o PROJETO e começam os planos de trabalho (que não entram na avaliação).
# Ajuste se o seu modelo de documento for diferente.
CORTE_PROJETO = re.compile(r"^[ \t]*DADOS DO\s+\d+\s*\S{0,2}\s+PLANO DE TRABALHO", re.IGNORECASE | re.MULTILINE)


def remover_linhas_repetidas(textos, fracao=0.5, min_chars=20):
    """Remove cabeçalhos/rodapés que se repetem em metade ou mais das páginas."""
    if len(textos) < 3:
        return textos
    contagem = Counter()
    for t in textos:
        for linha in {x.strip() for x in t.split("\n") if x.strip()}:
            contagem[linha] += 1
    repetidas = {l for l, n in contagem.items() if n >= fracao * len(textos) and len(l) >= min_chars}
    if not repetidas:
        return textos
    return ["\n".join(l for l in t.split("\n") if l.strip() not in repetidas) for t in textos]


class Documento:
    """Texto do PDF + mapa posição -> página."""

    def __init__(self, caminho: str):
        self.paginas = PyPDFLoader(caminho).load()
        textos = [p.page_content.replace("\r", "") for p in self.paginas]
        textos = remover_linhas_repetidas(textos)   # cabeçalho do edital que se repete em toda página
        partes, self.inicios, pos = [], [], 0
        for txt in textos:
            self.inicios.append(pos)
            partes.append(txt)
            pos += len(txt) + 1
        self.texto_completo = "\n".join(partes)
        corte = CORTE_PROJETO.search(self.texto_completo)
        self.texto = self.texto_completo[: corte.start()] if corte else self.texto_completo
        self.cortado_em = corte.group(0).strip() if corte else None
        self.marcas = self._achar_cabecalhos()

    def pagina_de(self, pos: int) -> int:
        return max(1, bisect.bisect_right(self.inicios, pos))

    def _achar_cabecalhos(self):
        marcas, pos = [], 0
        for linha in self.texto.split("\n"):
            r = classificar_linha(linha)
            if r:
                chave, off = r
                marcas.append((pos, pos + off, chave))
            pos += len(linha) + 1
        return marcas

    def secao(self, chave: str):
        """Retorna (texto, pagina_inicial) da(s) seção(ões) com esse título, ou ('', 0)."""
        trechos, pagina, i = [], 0, 0
        while i < len(self.marcas):
            ini, fim_cab, k = self.marcas[i]
            if k != chave:
                i += 1
                continue
            j = i + 1
            while j < len(self.marcas) and self.marcas[j][2] == chave:
                j += 1  # títulos consecutivos da mesma seção (ex.: Objetivo geral / Específicos)
            fim = self.marcas[j][0] if j < len(self.marcas) else len(self.texto)
            corpo = limpar(self.texto[fim_cab:fim])
            corpo = INSTRUCAO_EDITAL.sub("", corpo, count=1).strip()
            if len(corpo) >= 20:
                trechos.append(corpo)
                pagina = pagina or self.pagina_de(ini)
            i = j
        return "\n\n".join(trechos), pagina

    def titulo_do_projeto(self) -> str:
        corpo, _ = self.secao("titulo")
        return " ".join(corpo.split())[:600] if corpo else ""

    def inicio_primeira_pagina(self, n: int = 1500) -> str:
        return self.paginas[0].page_content[:n]


# ----------------------------------------------------------------------
# BANCO VETORIAL (plano B) — criado só se alguma seção não for encontrada
# ----------------------------------------------------------------------
class BancoVetorial:
    def __init__(self, caminho_pdf: str, hash_pdf: str):
        self.caminho_pdf = caminho_pdf
        self.pasta = os.path.join(PASTA_DB, hash_pdf[:12])  # uma coleção por PDF
        self._vs = None

    def _construir(self, embeddings):
        paginas = PyPDFLoader(self.caminho_pdf).load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)
        chunks = [c for c in splitter.split_documents(paginas) if c.page_content.strip()]
        if not chunks:
            raise RuntimeError("Nenhum texto extraível do PDF (provavelmente escaneado/imagem). "
                               "Faça OCR (ex.: ocrmypdf) e rode de novo.")
        return Chroma.from_documents(documents=chunks, embedding=embeddings,
                                     persist_directory=self.pasta)

    def _obter(self):
        if self._vs is not None:
            return self._vs
        embeddings = OllamaEmbeddings(model=MODELO_EMBED, **({"num_gpu": 0} if FORCAR_CPU else {}))
        if os.path.isdir(self.pasta) and os.listdir(self.pasta):
            vs = Chroma(persist_directory=self.pasta, embedding_function=embeddings)
            if vs.get(limit=1)["ids"]:
                print("  [vetorial] carregando banco existente...")
                self._vs = vs
                return vs
            print("  [vetorial] banco existente está VAZIO; recriando...")
            del vs
            shutil.rmtree(self.pasta, ignore_errors=True)
        print("  [vetorial] criando banco a partir do PDF...")
        self._vs = self._construir(embeddings)
        return self._vs

    def buscar(self, query: str, k: int = 3):
        try:
            docs = self._obter().similarity_search(query, k=k)
        except RuntimeError as e:
            print(f"  [vetorial] {e}")
            return "", 0
        if not docs:
            return "", 0
        texto = "\n\n".join(d.page_content for d in docs)
        return texto, docs[0].metadata.get("page", 0) + 1


# ----------------------------------------------------------------------
# PROMPT + SCHEMA
# ----------------------------------------------------------------------
SISTEMA = (
    "Você é um avaliador criterioso e imparcial de projetos de Iniciação Científica. "
    "Avalie SOMENTE com base no trecho fornecido. Não presuma conteúdo ausente nem use "
    "conhecimento externo: se um elemento não aparece de forma explícita no trecho, marque false. "
    "O padrão esperado é o de um aluno de graduação em formação (não exija nível de doutorado), "
    "mas cada elemento só é true se estiver de fato presente. Responda apenas com JSON válido."
)


def criar_schema(elementos: dict):
    campos = {k: (bool, Field(description=d)) for k, d in elementos.items()}
    Elementos = create_model("Elementos", **campos)
    # A ordem dos campos importa: evidência -> elementos -> qualidade -> justificativa
    return create_model(
        "Saida",
        evidencia=(str, ...),
        elementos=(Elementos, ...),
        qualidade=(int, Field(..., ge=0, le=3)),
        justificativa=(str, ...),
    )


def montar_prompt(c: dict, trecho: str, pagina: int, extra: str = "") -> str:
    lista = "\n".join(f"- {k}: {d}" for k, d in c["elementos"].items())
    return f"""CRITÉRIO {c['id']} — {c['nome']} (vale {c['max']} pontos)
O que o edital pede: {c['instrucao']}

ELEMENTOS A VERIFICAR (true/false):
{lista}

QUALIDADE (inteiro de 0 a 3): 0 = ausente ou irrelevante; 1 = genérico ou vago; 2 = adequado; 3 = específico, coerente e tecnicamente sólido.
{extra}
TRECHO DO PROJETO (página {pagina}):
\"\"\"
{trecho}
\"\"\"

Preencha o JSON:
- "evidencia": trecho LITERAL copiado do texto (máximo 12 palavras) que sustenta sua avaliação ("" se não houver);
- "elementos": cada elemento como true ou false;
- "qualidade": inteiro de 0 a 3;
- "justificativa": UMA frase curta (máximo 20 palavras); se algo faltar, diga o que falta."""


# ----------------------------------------------------------------------
# AVALIAÇÃO DE UM CRITÉRIO
# ----------------------------------------------------------------------
def avaliar_criterio(llm, c, trecho, pagina, origem, extra, calibracao, usar_cache=True):
    registro = {
        "criterio_id": c["id"], "nome": c["nome"], "pontuacao_maxima": c["max"],
        "pagina": pagina, "origem_trecho": origem,
    }
    if not trecho.strip():
        registro.update({
            "pontuacao": 0.0, "percentual": 0.0, "cobertura": 0.0, "qualidade": 0,
            "elementos": {k: False for k in c["elementos"]},
            "evidencia": "", "evidencia_verificada": False,
            "justificativa": "Seção não encontrada no PDF.",
        })
        return registro

    Saida = criar_schema(c["elementos"])
    llm_estruturado = llm.bind(format=Saida.model_json_schema())
    mensagens = [SystemMessage(content=SISTEMA),
                 HumanMessage(content=montar_prompt(c, trecho, pagina, extra))]

    chave = hashlib.sha256(f"{llm.model}|{SISTEMA}|{mensagens[1].content}".encode("utf-8")).hexdigest()
    arq_cache = os.path.join(PASTA_CACHE, chave + ".json")
    saida, erro = None, None
    if usar_cache and os.path.exists(arq_cache):
        try:
            with open(arq_cache, encoding="utf-8") as f:
                saida = Saida.model_validate_json(f.read())
            registro["do_cache"] = True
        except Exception:  # noqa: BLE001
            saida = None
    for _ in range(0 if saida is not None else 2):  # 1 tentativa + 1 retry
        try:
            resp = llm_estruturado.invoke(mensagens)
            saida = Saida.model_validate_json(resp.content)
            os.makedirs(PASTA_CACHE, exist_ok=True)
            with open(arq_cache, "w", encoding="utf-8") as f:
                f.write(resp.content)
            break
        except Exception as e:  # noqa: BLE001
            erro = str(e)
    if saida is None:
        registro.update({
            "pontuacao": 0.0, "percentual": 0.0, "cobertura": 0.0, "qualidade": 0,
            "elementos": {k: False for k in c["elementos"]},
            "evidencia": "", "evidencia_verificada": False,
            "justificativa": f"Falha ao obter resposta válida do LLM: {erro}",
        })
        return registro

    elementos = saida.elementos.model_dump()
    n_true = sum(1 for v in elementos.values() if v)
    minimo = c.get("min_elementos", len(c["elementos"]))
    cobertura = min(1.0, n_true / minimo)
    qualidade = max(0, min(3, saida.qualidade))

    # Nota calculada pelo Python
    if cobertura == 0:
        frac = 0.0
    else:
        frac = PESO_COBERTURA * cobertura + PESO_QUALIDADE * (qualidade / 3)
    nota = round(min(c["max"], c["max"] * frac * calibracao), 2)

    # Confere se a evidência citada realmente existe no trecho
    ev = saida.evidencia.strip()
    evidencia_ok = len(ev) >= 10 and normalizar(ev)[:60] in normalizar(trecho)

    registro.update({
        "pontuacao": nota,
        "percentual": round(100 * nota / c["max"], 1),
        "cobertura": round(cobertura, 2),
        "qualidade": qualidade,
        "elementos": elementos,
        "evidencia": ev,
        "evidencia_verificada": evidencia_ok,
        "justificativa": saida.justificativa.strip(),
    })
    return registro


# ----------------------------------------------------------------------
# TÍTULO (extraído pelo LLM quando a detecção por seção não resolve) E DIAGNÓSTICO
# ----------------------------------------------------------------------
def extrair_titulo_llm(llm, texto: str) -> str:
    Saida = create_model("TituloSaida", titulo=(str, ...))
    prompt = ("Abaixo está o início de um projeto de pesquisa. Copie LITERALMENTE o título do projeto. "
              "Não inclua nome da instituição, curso, aluno, orientador, edital ou data. "
              "Se não houver título, retorne \"\".\n\n\"\"\"\n" + texto + "\n\"\"\"")
    try:
        resp = llm.bind(format=Saida.model_json_schema()).invoke([HumanMessage(content=prompt)])
        return Saida.model_validate_json(resp.content).titulo.strip()
    except Exception:  # noqa: BLE001
        return ""


def diagnostico(doc: "Documento"):
    print(f"Páginas: {len(doc.paginas)} | caracteres do projeto: {len(doc.texto.strip())}")
    print(f"Texto cortado em (planos de trabalho ignorados): {doc.cortado_em or '(sem corte)'}")
    for i, p in enumerate(doc.paginas[:2], 1):
        print(f"\n--- início da página {i} ({len(p.page_content)} caracteres) ---")
        print(p.page_content[:700])
    print("\n--- TÍTULOS DE SEÇÃO DETECTADOS ---")
    if not doc.marcas:
        print("  (nenhum)  -> os títulos do seu PDF não casam com CABECALHOS; cole aqui as linhas dos títulos.")
    for ini, _, chave in doc.marcas:
        fim = doc.texto.find("\n", ini)
        linha = doc.texto[ini: fim if fim != -1 else None]
        print(f"  pág {doc.pagina_de(ini):>2} [{chave:<13}] {linha[:80]!r}")
    print("\n--- SEÇÃO EXTRAÍDA POR CRITÉRIO ---")
    for c in CRITERIOS:
        corpo, pag = doc.secao(c["secao"])
        print(f"  {c['id']}. {c['nome']:<32} {'pág ' + str(pag) + ', ' + str(len(corpo)) + ' caracteres' if corpo else 'NÃO ENCONTRADA'}")


# ----------------------------------------------------------------------
# PRINCIPAL
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Avaliador de projetos de IC (Ollama local)")
    ap.add_argument("pdf", nargs="?", default="proj_2.pdf")
    ap.add_argument("--modelo", default=MODELO_LLM_PADRAO)
    ap.add_argument("--calibracao", type=float, default=1.0,
                    help="Fator multiplicativo aplicado às notas (ex.: 1.1)")
    ap.add_argument("--titulo", default=None, help="Título do projeto (se a detecção automática falhar)")
    ap.add_argument("--saida", default=None, help="Arquivo JSON de saída")
    ap.add_argument("--diagnostico", action="store_true",
                    help="Só mostra o texto extraído e os títulos de seção detectados (não chama o LLM)")
    ap.add_argument("--paralelo", type=int, default=1,
                    help="Critérios avaliados ao mesmo tempo (só ajuda com GPU e OLLAMA_NUM_PARALLEL>=N)")
    ap.add_argument("--threads", type=int, default=None,
                    help="Threads de CPU do Ollama (padrão: automático; teste o nº de núcleos FÍSICOS)")
    ap.add_argument("--sem-cache", action="store_true", help="Ignora as respostas salvas em ./cache_llm")
    ap.add_argument("--cpu", action="store_true",
                    help="Força tudo em CPU (LLM e embeddings), sem usar a GPU")
    ap.add_argument("--num-gpu", type=int, default=None,
                    help="Camadas do modelo na GPU (0 = só CPU; padrão: o Ollama decide). Útil para comparar tempos")
    ap.add_argument("--ctx", type=int, default=3072,
                    help="Janela de contexto (num_ctx). Menor = menos memória; o maior prompt usa ~2200 tokens")
    args = ap.parse_args()
    if args.cpu:
        args.num_gpu = 0
        globals()["FORCAR_CPU"] = True

    inicio_total = time.perf_counter()
    hash_pdf = calcular_hash_pdf(args.pdf)

    print("=" * 60)
    print(f"AVALIAÇÃO: {args.pdf}  |  modelo: {args.modelo}  |  calibração: {args.calibracao}")
    print("=" * 60)

    doc = Documento(args.pdf)

    if args.diagnostico:
        diagnostico(doc)
        return
    if len(doc.texto.strip()) < 200:
        print("[ERRO] Quase nenhum texto extraído do PDF (provavelmente escaneado). Faça OCR e tente de novo.")
        return

    banco = BancoVetorial(args.pdf, hash_pdf)

    # ---- Fase 1: contexto de cada critério (seção do PDF; senão, busca vetorial)
    contextos = {}
    for c in CRITERIOS:
        if c["id"] == 1:
            continue
        trecho, pagina = doc.secao(c["secao"])
        origem = "seção do PDF"
        if not trecho:
            print(f"[{c['id']}] {c['nome']}: seção não encontrada; usando busca vetorial")
            trecho, pagina = banco.buscar(c["query"], k=3)
            origem = "busca vetorial"
        contextos[c["id"]] = (trecho[: MAX_CHARS[c["id"]]], pagina, origem)

    sem_texto = [cid for cid, (t, _, _) in contextos.items() if not t.strip()]
    if len(sem_texto) >= 4:
        print(f"\n[ERRO] Não consegui obter texto para os critérios {sem_texto}. "
              "Rodar o LLM agora só geraria notas 0 sem sentido.\n"
              "Rode:  python avaliador_ic.py SEU.pdf --diagnostico  "
              "para ver o texto extraído e os títulos detectados.")
        return

    kw_llm = dict(model=args.modelo, temperature=0.0, seed=42,
                  num_ctx=args.ctx, num_predict=300, keep_alive="30m")
    if args.threads:
        kw_llm["num_thread"] = args.threads
    if args.num_gpu is not None:
        kw_llm["num_gpu"] = args.num_gpu
    llm = ChatOllama(**kw_llm)

    # ---- Título
    titulo = args.titulo
    if not titulo:
        cand = doc.titulo_do_projeto()
        if cand and len(cand.split()) <= 40:
            titulo = cand
        else:
            titulo = extrair_titulo_llm(llm, cand or doc.inicio_primeira_pagina())
    print(f"\nTítulo considerado: {titulo or '(não identificado — use --titulo)'}")
    resumo_txt, _ = doc.secao("resumo")
    obj_txt, _ = doc.secao("objetivos")
    contexto_titulo = (resumo_txt or obj_txt or contextos.get(2, ("",))[0])[:600]

    # ---- Fase 2: avaliação (1 chamada por critério)
    def executar(c):
        extra = ""
        if c["id"] == 1:
            trecho = f"TÍTULO: {titulo}" if titulo else ""
            pagina, origem = 1, ("informado" if args.titulo else "extraído do início do projeto")
            extra = (f"\nO título tem {len(titulo.split())} palavras.\n"
                     f"INÍCIO DO RESUMO/OBJETIVOS (para checar se o título reflete o conteúdo):\n"
                     f"{contexto_titulo or '[não encontrado]'}\n")
        else:
            trecho, pagina, origem = contextos[c["id"]]
        t0 = time.perf_counter()
        r = avaliar_criterio(llm, c, trecho, pagina, origem, extra, args.calibracao,
                             usar_cache=not args.sem_cache)
        r["tempo_s"] = round(time.perf_counter() - t0, 1)
        marca = ", do cache" if r.get("do_cache") else ""
        print(f"[{c['id']}/7] {c['nome']}: {r['pontuacao']:.2f}/{c['max']} ({r['tempo_s']}s{marca})", flush=True)
        return r

    print()
    inicio_ia = time.perf_counter()
    if args.paralelo > 1:
        with ThreadPoolExecutor(max_workers=args.paralelo) as ex:
            resultados = list(ex.map(executar, CRITERIOS))
    else:
        resultados = [executar(c) for c in CRITERIOS]
    tempo_ia = time.perf_counter() - inicio_ia

    # ---- Detalhes
    print("\n" + "=" * 60)
    print("RESULTADOS DETALHADOS")
    print("=" * 60)
    for r in resultados:
        print(f"\n--- CRITÉRIO {r['criterio_id']}: {r['nome']} (pág. {r['pagina']}, {r['origem_trecho']}) ---")
        faltando = [k for k, v in r["elementos"].items() if not v]
        print(f"Nota: {r['pontuacao']:.2f}/{r['pontuacao_maxima']}  |  cobertura: {r['cobertura']:.0%}  |  qualidade: {r['qualidade']}/3")
        print(f"Elementos ausentes: {', '.join(faltando) if faltando else 'nenhum'}")
        sel = "verificada" if r["evidencia_verificada"] else "NÃO verificada no trecho"
        print(f"Evidência ({sel}): {r['evidencia'] or '—'}")
        print(f"Justificativa: {r['justificativa']}")

    # ---- Resumo
    print("\n" + "=" * 60)
    print("RESUMO DA AVALIAÇÃO")
    print("=" * 60)
    print(f"{'Critério':<34} {'Nota':>6} {'Max':>6} {'%':>6}  Evid.")
    print("-" * 62)
    total, total_max = 0.0, 0.0
    for r in resultados:
        total += r["pontuacao"]
        total_max += r["pontuacao_maxima"]
        ok = "ok" if r["evidencia_verificada"] else "?"
        print(f"{str(r['criterio_id']) + '. ' + r['nome']:<34} {r['pontuacao']:>6.2f} "
              f"{r['pontuacao_maxima']:>6.1f} {r['percentual']:>5.0f}%  {ok}")
    print("-" * 62)
    print(f"{'TOTAL':<34} {total:>6.2f} {total_max:>6.1f}")

    # ---- Salvar JSON
    modelo_slug = re.sub(r"[^\w.-]+", "_", args.modelo)
    arquivo = args.saida or f"avaliacao_{hash_pdf[:8]}_{modelo_slug}.json"  # um arquivo por modelo, para comparar
    with open(arquivo, "w", encoding="utf-8") as f:
        json.dump({"pdf": args.pdf, "modelo": args.modelo, "calibracao": args.calibracao,
                   "titulo": titulo, "total": round(total, 2), "total_maximo": total_max,
                   "criterios": resultados}, f, indent=2, ensure_ascii=False)
    print(f"\nRelatório salvo em: {arquivo}")

    print("\n--- MÉTRICAS DE TEMPO ---")
    print(f"[TEMPO] LLM (7 chamadas): {tempo_ia:.1f} s ({tempo_ia / 60:.2f} min)")
    print(f"[TEMPO] Total script:     {time.perf_counter() - inicio_total:.1f} s")


if __name__ == "__main__":
    main()