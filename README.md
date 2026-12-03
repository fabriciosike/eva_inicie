# EVA Inicie

Avaliador local de projetos de **iniciação científica e tecnológica**, baseado em RAG (Retrieval-Augmented Generation) e em modelos de linguagem executados no próprio computador com o [Ollama](https://ollama.com). Nenhum documento é enviado para a nuvem.

O sistema lê o PDF do projeto, extrai a seção de cada critério do edital, pede ao modelo que verifique **elementos objetivos** da rubrica e calcula a nota por uma **regra determinística** (o modelo não faz contas). Cada nota vem com elementos presentes e ausentes, evidência textual com página e justificativa, para que o avaliador humano possa conferir.

> **Ferramenta de apoio.** Em validação com 40 projetos, o sistema se mostrou adequado para apoio e triagem, mas não substitui o avaliador humano (veja [Desempenho observado](#desempenho-observado)).

## Arquivos

| Arquivo | Função |
|---|---|
| `avaliador_ic.py` | Avalia **um** PDF e salva o relatório em JSON |
| `avaliar_lote.py` | Avalia **todos** os PDFs de uma pasta e gera uma planilha Excel consolidada |

## Como funciona

```
PDF ─► limpeza ─► extração da seção por título ─► (plano B: busca vetorial) ─► LLM com saída
       (cabeçalhos,   de cada critério              ChromaDB + nomic-embed-text   estruturada (JSON Schema)
        planos de                                                                      │
        trabalho)                                                                      ▼
                          relatório ◄─ nota calculada pelo Python ◄─ verificação da evidência no texto
```

1. **Pré-processamento:** remove cabeçalhos e rodapés repetidos, junta palavras hifenizadas e corta o texto onde começam os planos de trabalho.
2. **Extração de seções:** localiza por expressões regulares os títulos (Título, Resumo, Objetivos, Justificativa, Materiais e Métodos, Resultados Esperados, Viabilidade) e usa a seção completa como contexto.
3. **Plano B (busca vetorial):** se uma seção não for encontrada, usa busca semântica (ChromaDB, chunks de 1200 caracteres, k = 3). Cada PDF tem sua própria coleção em `./chroma_db`.
4. **Avaliação por critério:** uma chamada ao LLM por critério, com saída restrita por JSON Schema (Pydantic): `evidencia`, `elementos` (true/false por item da rubrica), `qualidade` (0 a 3) e `justificativa`.
5. **Nota calculada em código:**

   ```
   cobertura = min(1, elementos_true / min_elementos)
   nota      = min(max, max × (0,7 × cobertura + 0,3 × qualidade/3) × calibracao)
   ```

   Se a cobertura é zero, a nota é zero.
6. **Verificação da evidência:** confere se a citação do modelo existe na seção analisada, o que ajuda a identificar respostas possivelmente alucinadas.

## Rubrica (10,0 pontos)

| # | Critério | Máx. | Elementos | Mínimo p/ cobertura plena |
|---|---|---|---|---|
| 1 | Título | 0,5 | 3 | 3 |
| 2 | Resumo | 0,5 | 5 | 5 |
| 3 | Objetivo geral e específicos | 1,5 | 6 | 6 |
| 4 | Justificativa | 1,5 | 6 | 3 |
| 5 | Materiais e métodos | 3,0 | 7 | 7 |
| 6 | Resultados esperados | 2,0 | 5 | 4 |
| 7 | Viabilidade | 1,0 | 4 | 1 |

Para usar outra rubrica, edite a lista `CRITERIOS` em `avaliador_ic.py`.

## Requisitos

- Python 3.10 ou superior
- [Ollama](https://ollama.com) instalado e em execução
- Modelos do Ollama:

  ```bash
  ollama pull llama3.2:3b
  ollama pull nomic-embed-text
  ```

- Dependências Python:

  ```bash
  pip install langchain-community langchain-text-splitters langchain-ollama langchain-chroma pydantic pypdf openpyxl
  ```

## Uso

### Um projeto

```bash
python avaliador_ic.py projeto.pdf
python avaliador_ic.py projeto.pdf --modelo qwen2.5:7b --calibracao 1.1
python avaliador_ic.py projeto.pdf --titulo "Título exato do projeto"
python avaliador_ic.py projeto.pdf --diagnostico   # mostra o texto extraído e as seções detectadas (não chama o LLM)
```

Gera `avaliacao_<hash-do-pdf>_<modelo>.json` (ou o caminho dado em `--saida`).

### Lote de projetos

Coloque os PDFs em uma pasta (padrão `./projetos`) e rode:

```bash
python avaliar_lote.py
python avaliar_lote.py --pasta projetos --modelo llama3.1:8b --saida resultados.xlsx
```

Gera um Excel com três abas:

- **Notas:** uma linha por projeto, com a nota de cada critério e o total
- **Detalhes:** elementos presentes e ausentes, cobertura, qualidade, evidência e justificativa
- **Ranking:** projetos ordenados pela nota total

### Opções principais

| Opção | Descrição |
|---|---|
| `--modelo` | Modelo do Ollama (padrão `llama3.2:3b`; também pela variável de ambiente `MODELO_LLM`) |
| `--calibracao` | Fator multiplicativo aplicado às notas (padrão 1,0) |
| `--saida` | Arquivo de saída |
| `--sem-cache` | Ignora as respostas salvas em `./cache_llm` |
| `--cpu` / `--num-gpu N` | Força CPU ou define as camadas do modelo na GPU |
| `--threads N` | Threads de CPU do Ollama |
| `--ctx N` | Janela de contexto (padrão 3072) |
| `--titulo`, `--diagnostico`, `--paralelo N` | Apenas em `avaliador_ic.py` |

### Cache e reprodutibilidade

As respostas do modelo ficam em `./cache_llm`, indexadas por modelo e prompt, então reexecuções com o mesmo texto são imediatas. A inferência usa `temperature=0` e `seed=42`.

## Adaptando a outro edital

- **Títulos das seções:** ajuste o dicionário `CABECALHOS`. Use `--diagnostico` para ver o que foi detectado.
- **Fim do projeto:** `CORTE_PROJETO` define onde começam os planos de trabalho, que ficam fora da avaliação.
- **Critérios, pesos e mínimos:** edite `CRITERIOS`, `PESO_COBERTURA`, `PESO_QUALIDADE` e `MAX_CHARS`.

## Desempenho observado

Validação com 40 projetos de um edital, comparando com um avaliador humano (mesma rubrica), usando `llama3.2:3b`:

- Nota total média: 8,44 (IA) contra 8,81 (humano); erro médio absoluto de 0,97 ponto
- Diferença de até 1,0 ponto em 65% dos projetos
- Melhor concordância em Objetivos e Viabilidade; pior em Materiais e Métodos (IA mais generosa) e em Justificativa e Resultados Esperados (IA mais rigorosa)
- Correlação baixa com o avaliador humano (Pearson 0,12; Spearman 0,26), em parte pelo efeito teto das notas altas
- Cerca de 65% das evidências citadas foram localizadas no texto

Recomenda-se usar o sistema como apoio e triagem, **sempre com revisão humana**.

## Limitações

- PDFs escaneados (imagem) precisam de OCR antes (por exemplo, `ocrmypdf`).
- A extração por títulos depende do modelo de documento do edital.
- Modelos pequenos (3B) têm dificuldade em julgar seções longas, como Materiais e Métodos.
- A validação usou um único edital e um único avaliador humano.

## Privacidade

Todo o processamento é local. Os PDFs dos projetos não fazem parte deste repositório (veja `.gitignore`).
