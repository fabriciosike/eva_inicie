#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Avaliação em lote de projetos de IC.

Processa todos os PDFs encontrados na pasta --pasta (padrão: ./projetos)
usando a mesma lógica do avaliador_ic.py e salva um Excel consolidado com:
  - Aba "Notas"   : uma linha por PDF, colunas = cada critério + total
  - Aba "Detalhes": para cada PDF, um bloco com elementos true/false,
                    cobertura, qualidade, justificativa e evidência
  - Aba "Ranking" : projetos ordenados por nota total

Uso:
    python avaliar_lote.py
    python avaliar_lote.py --pasta projetos --modelo qwen2.5:7b --cpu
    python avaliar_lote.py --pasta projetos --saida resultados.xlsx --sem-cache

Requisitos: mesmos do avaliador_ic.py + openpyxl
    pip install openpyxl
"""

import argparse
import glob
import os
import re
import sys
import time
from datetime import datetime

import openpyxl
from openpyxl.styles import (Alignment, Border, Font, PatternFill, Side)
from openpyxl.utils import get_column_letter

# ---------------------------------------------------------------------------
# Importa as peças do avaliador principal (avaliador_ic.py deve estar no mesmo dir)
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import avaliador_ic as av   # noqa: E402

# ---------------------------------------------------------------------------
# Paleta de cores
# ---------------------------------------------------------------------------
COR_TITULO   = "1E3A5F"
COR_HEADER   = "2B6CB0"
COR_VERDE    = "22C55E"
COR_AMARELO  = "EAB308"
COR_VERMELHO = "EF4444"
COR_CINZA    = "F1F5F9"
COR_BRANCO   = "FFFFFF"
FONTE_BRANCA = Font(name="Calibri", bold=True, color=COR_BRANCO, size=11)
FONTE_NORMAL = Font(name="Calibri", size=10)
FONTE_NEGRITO = Font(name="Calibri", bold=True, size=10)
BORDA_LEVE = Border(
    left=Side(style="thin", color="CBD5E1"),
    right=Side(style="thin", color="CBD5E1"),
    top=Side(style="thin", color="CBD5E1"),
    bottom=Side(style="thin", color="CBD5E1"),
)


def _fill(hex_color: str) -> PatternFill:
    return PatternFill(fill_type="solid", fgColor=hex_color)


def _cor_nota(pct: float) -> str:
    if pct >= 85:
        return COR_VERDE
    if pct >= 60:
        return COR_AMARELO
    return COR_VERMELHO


# ---------------------------------------------------------------------------
# Avalia um único PDF (mesmo fluxo do avaliador_ic.py main())
# ---------------------------------------------------------------------------
def avaliar_pdf(caminho_pdf: str, args) -> dict | None:
    """Retorna o dict de resultados ou None em caso de erro fatal."""
    nome = os.path.basename(caminho_pdf)
    print(f"\n{'='*60}")
    print(f"PDF: {nome}")
    print(f"{'='*60}")

    try:
        hash_pdf = av.calcular_hash_pdf(caminho_pdf)
        doc = av.Documento(caminho_pdf)
    except Exception as e:
        print(f"  [ERRO] Não foi possível abrir o PDF: {e}")
        return None

    if len(doc.texto.strip()) < 200:
        print("  [ERRO] Quase nenhum texto extraído (PDF escaneado?). Pulando.")
        return None

    banco = av.BancoVetorial(caminho_pdf, hash_pdf)

    # --- contextos ---
    contextos = {}
    for c in av.CRITERIOS:
        if c["id"] == 1:
            continue
        trecho, pagina = doc.secao(c["secao"])
        origem = "seção do PDF"
        if not trecho:
            trecho, pagina = banco.buscar(c["query"], k=3)
            origem = "busca vetorial"
        contextos[c["id"]] = (trecho[: av.MAX_CHARS[c["id"]]], pagina, origem)

    sem_texto = [cid for cid, (t, _, _) in contextos.items() if not t.strip()]
    if len(sem_texto) >= 4:
        print(f"  [AVISO] Sem texto em {len(sem_texto)} critérios; nota possivelmente muito baixa.")

    # --- LLM ---
    kw_llm = dict(
        model=args.modelo,
        temperature=0.0,
        seed=42,
        num_ctx=args.ctx,
        num_predict=300,
        keep_alive="30m",
    )
    if args.threads:
        kw_llm["num_thread"] = args.threads
    if args.num_gpu is not None:
        kw_llm["num_gpu"] = args.num_gpu
    llm = av.ChatOllama(**kw_llm)

    # --- Título ---
    titulo = None
    cand = doc.titulo_do_projeto()
    if cand and len(cand.split()) <= 40:
        titulo = cand
    else:
        titulo = av.extrair_titulo_llm(llm, cand or doc.inicio_primeira_pagina())

    resumo_txt, _ = doc.secao("resumo")
    obj_txt, _ = doc.secao("objetivos")
    contexto_titulo = (resumo_txt or obj_txt or contextos.get(2, ("",))[0])[:600]

    # --- avalia critério a critério ---
    def executar(c):
        extra = ""
        if c["id"] == 1:
            trecho = f"TÍTULO: {titulo}" if titulo else ""
            pagina, origem = 1, "extraído do início do projeto"
            extra = (
                f"\nO título tem {len(titulo.split()) if titulo else 0} palavras.\n"
                f"INÍCIO DO RESUMO/OBJETIVOS (para checar se o título reflete o conteúdo):\n"
                f"{contexto_titulo or '[não encontrado]'}\n"
            )
        else:
            trecho, pagina, origem = contextos[c["id"]]
        r = av.avaliar_criterio(
            llm, c, trecho, pagina, origem, extra,
            args.calibracao, usar_cache=not args.sem_cache,
        )
        marca = ", do cache" if r.get("do_cache") else ""
        print(f"  [{c['id']}/7] {c['nome']}: {r['pontuacao']:.2f}/{c['max']}{marca}", flush=True)
        return r

    resultados = [executar(c) for c in av.CRITERIOS]
    total = sum(r["pontuacao"] for r in resultados)

    return {
        "pdf": caminho_pdf,
        "nome": nome,
        "modelo": args.modelo,
        "calibracao": args.calibracao,
        "titulo": titulo or "(não identificado)",
        "total": round(total, 2),
        "total_maximo": 10.0,
        "criterios": resultados,
    }


# ---------------------------------------------------------------------------
# Gera o Excel
# ---------------------------------------------------------------------------
def gerar_excel(todos_resultados: list, caminho_saida: str):
    wb = openpyxl.Workbook()
    criterios_meta = av.CRITERIOS

    # -----------------------------------------------------------------------
    # ABA 1 — NOTAS
    # -----------------------------------------------------------------------
    ws_notas = wb.active
    ws_notas.title = "Notas"

    headers_notas = (
        ["Arquivo", "Título do Projeto"]
        + [f"C{c['id']} — {c['nome']}\n(max {c['max']})" for c in criterios_meta]
        + ["TOTAL\n(max 10,0)", "% Total"]
    )
    ws_notas.append(headers_notas)
    row_h = ws_notas.max_row
    for col_i, header in enumerate(headers_notas, 1):
        cell = ws_notas.cell(row=row_h, column=col_i)
        cell.fill = _fill(COR_HEADER)
        cell.font = FONTE_BRANCA
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = BORDA_LEVE
    ws_notas.row_dimensions[row_h].height = 50

    for idx, res in enumerate(todos_resultados):
        linha_bg = COR_CINZA if idx % 2 == 0 else COR_BRANCO
        notas_criterios = [r["pontuacao"] for r in res["criterios"]]
        pct_total = round(100 * res["total"] / res["total_maximo"], 1)
        row_data = (
            [res["nome"], res["titulo"]]
            + notas_criterios
            + [res["total"], pct_total / 100]
        )
        ws_notas.append(row_data)
        data_row = ws_notas.max_row
        ws_notas.row_dimensions[data_row].height = 30

        for col_i, val in enumerate(row_data, 1):
            cell = ws_notas.cell(row=data_row, column=col_i)
            cell.font = FONTE_NORMAL
            cell.border = BORDA_LEVE
            cell.alignment = Alignment(vertical="center", wrap_text=(col_i == 2))
            cell.fill = _fill(linha_bg)

            # Nota de critério → cor condicional
            if 3 <= col_i <= 2 + len(criterios_meta):
                c_meta = criterios_meta[col_i - 3]
                pct = round(100 * val / c_meta["max"], 1) if c_meta["max"] else 0
                cell.fill = _fill(_cor_nota(pct))
                cell.font = Font(name="Calibri", size=10,
                                 color="FFFFFF" if pct < 60 or pct >= 85 else "1C1917")
                cell.alignment = Alignment(horizontal="center", vertical="center")
            elif col_i == 2 + len(criterios_meta) + 1:  # TOTAL
                cell.font = FONTE_NEGRITO
                cell.alignment = Alignment(horizontal="center", vertical="center")
            elif col_i == 2 + len(criterios_meta) + 2:  # %
                cell.number_format = "0.0%"
                cell.fill = _fill(_cor_nota(pct_total))
                cell.font = Font(name="Calibri", bold=True, size=10,
                                 color="FFFFFF" if pct_total < 60 or pct_total >= 85 else "1C1917")
                cell.alignment = Alignment(horizontal="center", vertical="center")

    ws_notas.column_dimensions["A"].width = 30
    ws_notas.column_dimensions["B"].width = 52
    for col_i in range(3, 3 + len(criterios_meta) + 2):
        ws_notas.column_dimensions[get_column_letter(col_i)].width = 14
    ws_notas.freeze_panes = "C2"

    # -----------------------------------------------------------------------
    # ABA 2 — DETALHES
    # -----------------------------------------------------------------------
    ws_det = wb.create_sheet("Detalhes")
    det_headers = [
        "Arquivo", "Título", "Critério", "Nota", "Max", "% Nota",
        "Cobertura", "Qualidade", "Elementos OK", "Elementos ausentes",
        "Evidência verificada?", "Evidência", "Justificativa",
    ]
    ws_det.append(det_headers)
    for col_i, h in enumerate(det_headers, 1):
        cell = ws_det.cell(row=1, column=col_i)
        cell.fill = _fill(COR_HEADER)
        cell.font = FONTE_BRANCA
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = BORDA_LEVE
    ws_det.row_dimensions[1].height = 30

    for idx, res in enumerate(todos_resultados):
        for r in res["criterios"]:
            ok    = [k for k, v in r["elementos"].items() if v]
            falta = [k for k, v in r["elementos"].items() if not v]
            pct   = r.get("percentual", 0)
            row_data = [
                res["nome"],
                res["titulo"],
                f"C{r['criterio_id']} — {r['nome']}",
                r["pontuacao"],
                r["pontuacao_maxima"],
                pct / 100,
                r.get("cobertura", 0),
                r.get("qualidade", 0),
                ", ".join(ok) if ok else "—",
                ", ".join(falta) if falta else "nenhum",
                "Sim" if r.get("evidencia_verificada") else "Não",
                r.get("evidencia", ""),
                r.get("justificativa", ""),
            ]
            ws_det.append(row_data)
            row_r = ws_det.max_row
            linha_bg = COR_CINZA if idx % 2 == 0 else COR_BRANCO
            for col_i, val in enumerate(row_data, 1):
                cell = ws_det.cell(row=row_r, column=col_i)
                cell.font = FONTE_NORMAL
                cell.border = BORDA_LEVE
                cell.fill = _fill(linha_bg)
                cell.alignment = Alignment(vertical="center", wrap_text=True)
                if col_i == 6:
                    cell.number_format = "0.0%"
                    cell.fill = _fill(_cor_nota(pct))
                    cell.font = Font(name="Calibri", size=10,
                                     color="FFFFFF" if pct < 60 or pct >= 85 else "1C1917")
                    cell.alignment = Alignment(horizontal="center", vertical="center")

    ws_det.column_dimensions["A"].width = 28
    ws_det.column_dimensions["B"].width = 45
    ws_det.column_dimensions["C"].width = 30
    for col_l in ["D", "E", "F", "G", "H"]:
        ws_det.column_dimensions[col_l].width = 12
    ws_det.column_dimensions["I"].width = 35
    ws_det.column_dimensions["J"].width = 35
    ws_det.column_dimensions["K"].width = 18
    ws_det.column_dimensions["L"].width = 35
    ws_det.column_dimensions["M"].width = 50
    ws_det.freeze_panes = "D2"

    # -----------------------------------------------------------------------
    # ABA 3 — RANKING
    # -----------------------------------------------------------------------
    ws_rank = wb.create_sheet("Ranking")
    rank_headers = ["Posição", "Arquivo", "Título", "Total (10,0)", "% Total"]
    ws_rank.append(rank_headers)
    for col_i, h in enumerate(rank_headers, 1):
        cell = ws_rank.cell(row=1, column=col_i)
        cell.fill = _fill(COR_TITULO)
        cell.font = FONTE_BRANCA
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = BORDA_LEVE
    ws_rank.row_dimensions[1].height = 28

    ordenados = sorted(todos_resultados, key=lambda x: x["total"], reverse=True)
    for pos, res in enumerate(ordenados, 1):
        pct = res["total"] / res["total_maximo"]
        row_data = [pos, res["nome"], res["titulo"], res["total"], pct]
        ws_rank.append(row_data)
        row_r = ws_rank.max_row
        medal_bg = {1: "FFD700", 2: "C0C0C0", 3: "CD7F32"}.get(pos,
                   COR_CINZA if pos % 2 == 0 else COR_BRANCO)
        for col_i, val in enumerate(row_data, 1):
            cell = ws_rank.cell(row=row_r, column=col_i)
            cell.fill = _fill(medal_bg)
            cell.font = Font(name="Calibri", bold=(pos <= 3), size=10,
                             color="1C1917")
            cell.border = BORDA_LEVE
            cell.alignment = Alignment(
                horizontal="center" if col_i != 3 else "left", vertical="center"
            )
            if col_i == 5:
                cell.number_format = "0.0%"

    ws_rank.column_dimensions["A"].width = 10
    ws_rank.column_dimensions["B"].width = 30
    ws_rank.column_dimensions["C"].width = 55
    ws_rank.column_dimensions["D"].width = 14
    ws_rank.column_dimensions["E"].width = 12

    wb.save(caminho_saida)
    print(f"\n✓ Excel salvo em: {os.path.abspath(caminho_saida)}")


# ---------------------------------------------------------------------------
# PRINCIPAL
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Avaliacao em lote de projetos IC -> Excel")
    ap.add_argument("--pasta", default="projetos",
                    help="Pasta com os PDFs a avaliar (padrão: ./projetos)")
    ap.add_argument("--modelo", default=av.MODELO_LLM_PADRAO,
                    help=f"Modelo Ollama (padrão: {av.MODELO_LLM_PADRAO})")
    ap.add_argument("--calibracao", type=float, default=1.0,
                    help="Fator multiplicativo aplicado às notas")
    ap.add_argument("--saida", default=None,
                    help="Caminho do Excel de saída (padrão: avaliacao_lote_<data>.xlsx)")
    ap.add_argument("--sem-cache", action="store_true",
                    help="Ignora respostas salvas em cache do LLM")
    ap.add_argument("--cpu", action="store_true",
                    help="Força tudo em CPU (sem GPU)")
    ap.add_argument("--num-gpu", type=int, default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--ctx", type=int, default=3072,
                    help="Janela de contexto do LLM (padrão: 3072)")
    args = ap.parse_args()

    if args.cpu:
        args.num_gpu = 0
        av.FORCAR_CPU = True

    # Descobre PDFs
    padrao = os.path.join(args.pasta, "*.pdf")
    pdfs = sorted(glob.glob(padrao))
    if not pdfs:
        pasta_abs = os.path.abspath(args.pasta)
        print(f"[ERRO] Nenhum PDF encontrado em: {pasta_abs}")
        print("  Crie a pasta 'projetos' e coloque os PDFs lá, ou use --pasta <caminho>.")
        sys.exit(1)

    print(f"Encontrados {len(pdfs)} PDFs em '{os.path.abspath(args.pasta)}'")
    print(f"Modelo: {args.modelo}  |  Calibração: {args.calibracao}  |  CPU: {args.cpu}")

    inicio = time.perf_counter()
    todos_resultados = []
    erros = []

    for i, pdf in enumerate(pdfs, 1):
        print(f"\n[{i}/{len(pdfs)}] Processando: {os.path.basename(pdf)}")
        t0 = time.perf_counter()
        res = avaliar_pdf(pdf, args)
        if res is None:
            erros.append(os.path.basename(pdf))
            continue
        res["tempo_s"] = round(time.perf_counter() - t0, 1)
        todos_resultados.append(res)
        print(f"  → Total: {res['total']:.2f}/10  ({res['tempo_s']:.0f}s)")

    if not todos_resultados:
        print("\n[ERRO] Nenhum PDF foi avaliado com sucesso.")
        sys.exit(1)

    # Gera Excel
    data_str = datetime.now().strftime("%Y%m%d_%H%M")
    saida = args.saida or f"avaliacao_lote_{data_str}.xlsx"
    gerar_excel(todos_resultados, saida)

    # Resumo final
    elapsed = time.perf_counter() - inicio
    print(f"\n{'='*60}")
    print(f"LOTE CONCLUÍDO")
    print(f"  PDFs avaliados : {len(todos_resultados)}")
    print(f"  PDFs com erro  : {len(erros)}")
    print(f"  Tempo total    : {elapsed:.0f}s ({elapsed/60:.1f} min)")
    if erros:
        print("  Erros em:")
        for e in erros:
            print(f"    - {e}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
