# 🔎 RAG from Scratch

Pipeline de **Retrieval-Augmented Generation (RAG)** construído do zero e rodando 100% local: sem LangChain, sem banco vetorial, sem API paga.

Envie **qualquer PDF**, faça uma pergunta **em português ou inglês** e receba uma resposta de um **LLM local** baseada no documento, com as páginas de onde ela saiu. Pode ser usado por uma **interface web (Gradio)** ou pela linha de comando.

- 🤖 **Modo agente (ReAct):** o LLM decide sozinho quais ferramentas usar (buscar, ler uma página, comparar documentos, calcular). O raciocínio aparece passo a passo no chat
- 📊 **Análise exploratória:** estatísticas, termos frequentes, mapa dos embeddings (PCA) e temas (K-means com silhueta), tudo em PyTorch
- ✨ **Perguntas sugeridas pela IA** a partir do próprio documento
- 📄 **Pré-visualização do PDF** e escolha de quais páginas indexar
- 🖼️ **OCR** automático para PDFs digitalizados (páginas que são só imagem)
- 💬 **Chat** com histórico, linha do tempo das etapas do RAG e fontes com nota de relevância
- 🤖 **Três LLMs** para escolher: Qwen 2.5 1.5B (padrão), Gemma 2B e Gemma 2 2B
- 🖨️ **Exportação** das perguntas e respostas em PDF ou HTML, ou impressão direta

![Demonstração da interface](docs/demo.gif)

## Competências demonstradas

| Ciência de dados (base) | LLMs e agentes (temas atuais) |
|---|---|
| Pré-processamento de texto (extração, segmentação em sentenças, chunking) | RAG completo, sem frameworks |
| Estatística descritiva dos trechos | Embeddings multilíngues e busca vetorial |
| Redução de dimensionalidade: **PCA** via SVD, implementado do zero | Re-ranking com cross-encoder |
| Clusterização: **K-means++** e **coeficiente de silhueta**, implementados do zero | Engenharia de prompt para modelos pequenos |
| **TF-IDF** para nomear os temas encontrados | **Agente ReAct** com ferramentas e salvaguardas |
| Avaliação com métricas (**hit@k, MRR**) e comparação de modelos | Geração local com LLM (Gemma), sem API paga |
| Testes automatizados | Interface interativa (Gradio) |

## Sumário

- [Como funciona](#como-funciona)
- [Modo agente](#modo-agente)
- [Análise do documento](#análise-do-documento)
- [Instalação](#instalação)
- [Uso](#uso)
- [Avaliação](#avaliação)
- [O que aprendi](#o-que-aprendi)
- [Limitações](#limitações)
- [Estrutura do projeto](#estrutura-do-projeto)
- [Créditos e licença](#créditos)

## Como funciona

```
                         ┌────────────── indexação (uma vez por PDF) ──────────────┐
PDF ──► texto por página ──► sentenças (spaCy) ──► chunks de 10 sentenças ──► embeddings
                                                                              (multilingual-e5)
                                                                                    │
Pergunta ──► embedding ──► 20 trechos mais parecidos (produto escalar) ◄────────────┘
                                  │
                                  ▼
                re-ranking (cross-encoder) ──► 3 melhores trechos
                                  │
                                  ▼
                   prompt (trechos + pergunta) ──► LLM (Qwen 2.5) ──► resposta + páginas
```

| Etapa | Arquivo | O que faz |
|---|---|---|
| 1. Ingestão | `rag/ingest.py` | Extrai o texto do PDF (PyMuPDF; OCR nas páginas digitalizadas), quebra em sentenças e chunks e descarta trechos curtos |
| 2. Embeddings | `rag/embeddings.py` | Transforma cada trecho em um vetor de 768 números que representa o seu significado |
| 3. Busca | `rag/retrieval.py` | Acha os 20 trechos mais parecidos com a pergunta e reordena com um cross-encoder |
| 4. Geração | `rag/generation.py` | Monta o prompt com os 3 melhores trechos e gera a resposta com o LLM |
| Tudo junto | `rag/pipeline.py` | Classe `RAG` que une as etapas; usada pela CLI e pela interface |

**Por que duas etapas na busca?**
- O **modelo de embedding** compara vetores calculados *separadamente* para a pergunta e para cada trecho. É muito rápido (~35 ms para 1680 trechos), mas às vezes impreciso.
- O **cross-encoder** lê pergunta e trecho *juntos*, como um leitor faria. É mais preciso, mas lento, por isso só olha os 20 candidatos da primeira etapa.

## Modo agente

No modo **⚡ RAG** o caminho é fixo: busca, re-ranking e resposta. No modo **🤖 Agente** ([rag/agent.py](rag/agent.py)), o LLM segue o padrão **ReAct** (*Reason + Act*): pensa, escolhe uma ferramenta, lê o resultado e repete até ter a resposta.

```
Pergunta: "Compare o que os dois livros dizem sobre vitamina D"
Thought: preciso buscar nos dois documentos
Action: search_all[vitamin D]
Observation: (nutricao, p. 531) ... (fisiologia, p. 88) ...
Thought: I know the answer
Final Answer: ... (p. 531) ... (p. 88)
```

| Ferramenta | O que faz |
|---|---|
| `search` | busca no documento ativo (com re-ranking) |
| `search_all` | busca em **todos** os documentos indexados, para comparar |
| `read_page` | lê uma página específica |
| `calculator` | faz contas com segurança (lê a expressão com `ast`, sem `eval`) |

Foi feito do zero, sem LangChain: o protocolo é só texto, lido com regex. Modelos pequenos às vezes saem do formato, então o agente tem salvaguardas:
- se o modelo não chamar nenhuma ferramenta válida, ele busca no documento;
- ele ignora Observations que o próprio modelo "inventa";
- se os passos acabarem, ele responde com o que já foi observado.

Os testes ([tests/test_agent.py](tests/test_agent.py)) usam um LLM falso com respostas pré-definidas, então rodam sem baixar modelos.

> Para o agente, um LLM maior segue melhor o formato. Para usar outro modelo, troque `LLM_MODEL` em [rag/config.py](rag/config.py), por exemplo para `Qwen/Qwen2.5-3B-Instruct`, que é multilíngue e não exige aceitar licença.

## Análise do documento

A aba **📊 Análise** ([rag/analysis.py](rag/analysis.py)) trata os trechos do PDF como um conjunto de dados:

| Técnica | Para quê |
|---|---|
| Estatística descritiva | tamanho dos trechos (média, desvio, mediana), páginas com texto |
| Frequência de termos | palavras mais comuns (sem stopwords em PT e EN) |
| **PCA** (SVD da matriz centralizada) | projeta os embeddings de 768 dimensões em 2D; mostra a variância explicada |
| **K-means++** | agrupa os trechos por tema |
| **Silhueta** | escolhe o número de temas automaticamente (k de 2 a 8) |
| **TF-IDF** por grupo | dá nome a cada tema pelos termos mais característicos dele |

No mapa, os trechos usados para responder a **última pergunta** aparecem destacados (★). Assim dá para ver de que "região" do documento a resposta veio.

Tudo foi implementado em PyTorch, sem scikit-learn, e testado com dados sintéticos de grupos conhecidos ([tests/test_analysis.py](tests/test_analysis.py)).

## Instalação

Requer Python 3.10+.

```bash
git clone https://github.com/anakarollina19/rag-from-scratch.git
cd rag-from-scratch
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```

O LLM padrão (Qwen 2.5) é aberto e funciona sem cadastro. Os modelos **Gemma** são opcionais e têm acesso controlado. Para usá-los:
1. aceite a licença em [huggingface.co/google/gemma-2b-it](https://huggingface.co/google/gemma-2b-it) (ou na página do `gemma-2-2b-it`);
2. faça login com a mesma conta:

```bash
hf auth login
```

## Uso

### Interface web

```bash
python app.py
```

Abra **http://127.0.0.1:7860**. A interface tem quatro abas (e um botão 🌓 para alternar entre tema claro e escuro):

| Aba | O que faz |
|---|---|
| 💬 **Perguntar** | Chat com o documento ativo, no modo **RAG** ou **Agente**. Uma linha do tempo mostra cada etapa (busca → re-ranking → prompt → geração) com o tempo gasto. As **fontes** aparecem com uma barra de relevância. Na lateral: trocar de documento, **perguntas sugeridas pela IA**, número de trechos, re-ranking, geração ligada/desligada e **qual LLM** responde. |
| 📊 **Análise** | Estatísticas, termos frequentes, mapa semântico (PCA) e temas (K-means). |
| 📄 **Documentos** | Envie um PDF e veja **miniaturas das páginas** antes de indexar. Use **"Da página" / "Até a página"** para indexar só uma parte, o que é mais rápido e evita capas e anexos. Se o PDF tiver páginas digitalizadas, a tela avisa e o **OCR** lê o texto delas. Em *Avançado*: modelo de embedding, OCR e ajuste da numeração. |
| 🖨️ **Exportar** | Escolha quais perguntas entram e se as fontes aparecem, veja a **prévia** e baixe em **PDF** ou **HTML**, ou **imprima**. |

> Dica: desligue **"Gerar resposta com o LLM"** para ver só os trechos encontrados, o que é instantâneo.

### Linha de comando

```bash
python main.py build                                  # indexa o livro de exemplo (baixa o PDF)
python main.py build meu-arquivo.pdf                  # indexa qualquer PDF
python main.py build livro.pdf --page-offset 12       # desconta 12 páginas iniciais (capa, sumário...)
python main.py search "O que é colostro?"             # só a busca
python main.py ask "What is rickets?" --sources       # busca + resposta + fontes
python main.py ask "O que é colostro?" --no-rerank    # sem re-ranking
python main.py ask "O que é colostro?" --llm google/gemma-2b-it   # outro LLM
python main.py build digitalizado.pdf --no-ocr        # desliga o OCR
python main.py chat                                   # modo interativo
```

`search`, `ask` e `chat` usam o PDF indexado mais recentemente. Para escolher outro, use `--index data/index/<nome>.pt`.

### Exemplo

```text
$ python main.py ask "O que é colostro?" --sources

Resposta:
Colostro é o leite produzido imediatamente após o parto, antes do início da produção de
leite maduro, e dura aproximadamente duas a cinco dias após o nascimento do bebê. É mais
espesso que o leite maduro e tem um tom amarelado ou cremoso. [...]

Fontes:
  [p. 827] score=0.768 rerank=1.30 Components of Breastmilk Human breast milk not only provides [...]
```

O livro está em inglês; a pergunta e a resposta, em português.

### Tempos (CPU, sem GPU)

| Operação | Tempo |
|---|---|
| Indexar o livro (1680 trechos) | ~5 min |
| Busca | ~35 ms |
| Busca + re-ranking | ~1,4 s |
| Resposta do LLM (com o modelo já baixado) | ~45 s (Qwen) a ~70 s (Gemma 2) |
| OCR de uma página digitalizada | ~5–20 s |

Na primeira execução, os modelos são baixados: o LLM (~3 GB para o Qwen), o modelo de embedding, o re-ranker e, se algum PDF precisar, o OCR (~100 MB).

### Testes

```bash
python -m unittest
```

São testes rápidos, que não baixam modelos. Eles cobrem:
- limpeza das respostas e montagem do prompt;
- métricas de avaliação;
- leitura por intervalo de páginas, detecção de páginas digitalizadas e geração do relatório em PDF;
- o laço do agente, com um LLM falso;
- PCA, K-means e silhueta, com dados sintéticos.

## Avaliação

Para escolher os modelos com base em números e não em palpite, criei um conjunto de **22 perguntas sobre o livro de exemplo, em inglês e em português** ([eval/questions.json](eval/questions.json)). Para cada pergunta, anotei:
- as **páginas** onde a resposta está, encontradas buscando termos específicos no texto (como "scurvy" e "colostrum");
- **palavras-chave** que uma resposta certa precisa ter (ex.: "vitamina C" para escorbuto).

A avaliação tem duas partes: a **busca** (os trechos certos chegam ao LLM?) e a **resposta** (o LLM responde certo, no idioma da pergunta?).

### 1. Busca

```bash
python -m eval.run_eval          # compara os modelos de embedding, com e sem re-ranking
python -m eval.run_eval -v       # mostra o resultado de cada pergunta
```

**Métricas:**
- **hit@3:** % de perguntas em que pelo menos uma página certa está entre os 3 trechos enviados ao LLM.
- **MRR@10:** média de 1/posição do primeiro trecho certo. Vale 1,0 se ele vem sempre em 1º lugar.

**Resultados:**

| Modelo de embedding | Re-ranking | Idioma | hit@3 | MRR@10 | ms/pergunta |
|---|---|---|---|---|---|
| all-mpnet-base-v2 | não | en | 95% | 0.87 | 32 |
| all-mpnet-base-v2 | não | pt | 36% | 0.29 | 34 |
| all-mpnet-base-v2 | sim | en | **100%** | 0.93 | 1384 |
| all-mpnet-base-v2 | sim | pt | 73% | 0.66 | 1371 |
| multilingual-e5-base | não | en | **100%** | **0.95** | 35 |
| multilingual-e5-base | não | pt | 77% | 0.75 | 35 |
| **multilingual-e5-base** | **sim** | en | **100%** | 0.91 | 1478 |
| **multilingual-e5-base** | **sim** | pt | **86%** | **0.81** | 1433 |

**Configuração escolhida (em negrito): `multilingual-e5-base` + re-ranking.**
- O modelo multilíngue é melhor até em inglês, e em português sobe de 36% para 77%.
- O re-ranking leva o português a 86%. Custa ~1,4 s por pergunta, pouco perto do ~1 min da geração.

**A métrica de busca não conta tudo.** Num teste com 4 perguntas e o Gemma 2B:

| | Com re-ranking | Sem re-ranking |
|---|---|---|
| Respostas corretas | 3 de 4 | 2 de 4 |
| Respostas **erradas** (inventadas) | 0 | 1 |

Sem re-ranking, a pergunta "O que causa o escorbuto?" trouxe trechos sobre artérias, e o Gemma afirmou que escorbuto é causado por "placas na artéria". O correto é falta de vitamina C. Isso mostra o maior risco de um RAG: **com o contexto errado, o modelo responde errado com confiança**.

### 2. Respostas geradas

```bash
python -m eval.run_generation_eval            # gera 44 respostas por LLM (~30-80 min na CPU)
python -m eval.run_generation_eval --report   # só mostra a tabela
```

Cada LLM respondeu às 22 perguntas em inglês e em português (132 respostas no total, salvas em [eval/results/](eval/results)), sempre com a mesma busca (multilingual-e5 + re-ranking). Cada resposta é julgada automaticamente:
- **correta:** contém uma das palavras-chave esperadas;
- **recusa:** diz que o contexto não tem a informação;
- **idioma certo:** foi escrita no idioma da pergunta.

| LLM | Idioma | Corretas | **Corretas no idioma certo** | Recusas | s/resposta |
|---|---|---|---|---|---|
| Gemma 2B | en | 59% | 59% | 23% | 39 |
| Gemma 2B | pt | 59% | 55% | 5% | 39 |
| Gemma 2 2B | en | **95%** | **95%** | 0% | 71 |
| Gemma 2 2B | pt | 82% | **5%** | 9% | 75 |
| **Qwen 2.5 1.5B** | en | **95%** | **95%** | 0% | 45 |
| **Qwen 2.5 1.5B** | pt | **91%** | **86%** | 5% | 61 |

**LLM escolhido: Qwen 2.5 1.5B.**
- Empata com o Gemma 2 em inglês e é o melhor em português.
- É mais rápido que o Gemma 2 e é aberto (Apache 2.0), sem licença para aceitar.
- O **Gemma 2** entende as perguntas em português, mas **responde em inglês** em 95% dos casos, mesmo com o prompt pedindo o idioma da pergunta. Para quem pergunta em português, isso é uma resposta inútil.
- O **Gemma 2B** original recusa muito em inglês (23%) e escreve português misturado com inglês ("Colostro é a milk produzida...").

**Cuidados com essa avaliação:**
- O juiz automático só verifica palavras-chave; não garante que o resto da resposta esteja certo.
- Depois da primeira rodada, acrescentei sinônimos em português que o juiz não reconhecia (como "lubrificação" e "cardíacas"), ao analisar as respostas do Qwen. Isso pode favorecer o Qwen. Com as palavras-chave originais, o resultado em português era: Qwen 68%, Gemma 2B 50%, Gemma 2 82% (mas em inglês). A escolha não muda, porque o Gemma 2 continua respondendo em inglês.
- Alguns erros vêm da busca, não do LLM: em "O que é raquitismo?" e "O que é bócio?", os trechos certos não chegaram ao modelo (veja a tabela da busca).

## O que aprendi

**1. O prompt "melhor" para um modelo grande pode quebrar um modelo pequeno.**
O notebook original usava um prompt longo, com instruções e três exemplos de resposta (*few-shot*). Com ele, o Gemma 2B respondia *"the passage does not provide information..."*, mesmo com os trechos certos. Para achar a causa, separei as etapas:
- a busca estava certa;
- o contexto chegava ao modelo (imprimi o prompt final);
- com um prompt curto e o mesmo contexto, o modelo respondia bem.

Depois, uma linha a mais no prompt (*"if the context only partly answers it, explain what the context does say"*) reduziu as recusas quando os trechos cobrem só parte da resposta.

**2. Mais contexto nem sempre é melhor.**
Com 5 trechos a resposta falhava; com 3, funcionou. Trechos extras trazem ruído, e um modelo pequeno se perde com isso.

**3. Medir antes de decidir.**
Eu esperava que o re-ranking melhorasse tudo. A avaliação mostrou que, em inglês, ele não muda o hit@3 e até baixa um pouco o MRR; o ganho real está no português e em evitar respostas erradas. Sem o conjunto de avaliação, a escolha seria um chute.

**4. Um modelo mais novo não é automaticamente melhor para o seu caso.**
O Gemma 2 é bem melhor que o Gemma 2B em inglês, mas ignora o pedido de responder em português. Um modelo menor (Qwen, 1,5B) venceu porque foi treinado com mais idiomas. E avaliar o próprio juiz também importa: as primeiras palavras-chave estavam rígidas demais e contavam como erradas respostas certas escritas com sinônimos.

**5. Sem sorteio, as respostas ficam previsíveis.**
Com *greedy decoding* (`do_sample=False`), o modelo sempre escolhe a palavra mais provável, e as respostas ficam estáveis e reproduzíveis.

**6. Integrações escondem detalhes de tipo.**
Ao enviar um PDF pela interface, o índice era salvo mas não podia ser lido de volta:
- o Gradio entrega o caminho do arquivo como uma *subclasse* de `str`, que ia parar dentro do arquivo `.pt`;
- por segurança, o `torch.load` (`weights_only=True`) recusa tipos desconhecidos.

A correção foi uma linha: `str(pdf_path)`. O difícil foi achar a causa, lendo o *traceback* até o fim.

**7. Bugs do notebook original corrigidos:**
- regex `\.(A-Z)` → `\.([A-Z])`;
- sentenças unidas sem espaço;
- `import numpy` faltando;
- `cuda` fixo no código, o que quebrava sem GPU;
- embeddings salvos em CSV, que viravam texto.

## Limitações

- **Informação de trechos errados:** quando um dos 3 trechos é irrelevante, o LLM às vezes mistura a informação dele na resposta. Exemplo: em "O que causa o escorbuto?", a resposta certa (falta de vitamina C) veio acompanhada de uma frase sobre "células cardíacas", tirada de um trecho sobre estenose. Sempre confira as fontes.
- **Erros que vêm da busca:** algumas perguntas em português (raquitismo, bócio) ainda não trazem os trechos certos, e aí nenhum LLM acerta.
- **Um documento por vez no RAG:** o modo agente pode buscar em todos os PDFs com a ferramenta `search_all`.
- **Português do Gemma 2B:** a busca funciona bem em português, mas o Gemma 2B escreve português de forma fraca, misturando palavras em inglês ("Colostro é a milk produzida...").
- **Recusas:** com alguns trechos, o Gemma ainda responde que "o contexto não tem a informação". Exemplo: "How does saliva help with digestion?" com re-ranking.
- **Agente com modelo pequeno:** o Gemma 2B nem sempre segue o formato Thought/Action. As salvaguardas evitam travamentos, mas um modelo de 3B ou mais toma decisões melhores. Cada passo do agente é uma chamada ao LLM, por isso esse modo é mais lento na CPU.
- **OCR:** leva ~5–20 s por página na CPU e erra detalhes, como "O" lido como "0" e "R$" como "RS". Tabelas e textos em colunas podem sair fora de ordem.
- **Avaliação pequena:** são 22 perguntas sobre um único livro, com um juiz automático simples (palavras-chave); a geração foi comparada em apenas 4.

## Próximos passos

- [x] Aceitar qualquer PDF
- [x] Interface web com Gradio
- [x] GIF da interface no topo do README
- [x] Re-ranking dos resultados com um cross-encoder
- [x] Embeddings multilíngues, para perguntas em português
- [x] Conjunto de avaliação, para medir a qualidade da busca
- [x] Pré-visualização do PDF, escolha de páginas e exportação das perguntas
- [x] Avaliar a qualidade das respostas geradas (132 respostas, 3 LLMs)
- [x] Testar LLMs maiores e multilíngues (Gemma 2 e Qwen 2.5)
- [x] OCR para PDFs digitalizados
- [x] Agente ReAct com ferramentas (busca, leitura de página, vários documentos, calculadora)
- [x] Análise exploratória: PCA, K-means, silhueta e TF-IDF
- [ ] Avaliar o agente no conjunto de perguntas e comparar com o RAG direto
- [ ] Juiz mais robusto para a avaliação (ex.: um LLM maior conferindo as respostas)
- [ ] Melhorar a busca em português nas perguntas que ainda falham (raquitismo, bócio)

## Estrutura do projeto

```
rag-from-scratch/
├── rag/                    núcleo do RAG
│   ├── config.py             modelos e parâmetros
│   ├── ingest.py             PDF → páginas → chunks
│   ├── embeddings.py         Embedder + salvar/carregar índices
│   ├── retrieval.py          busca vetorial + Reranker
│   ├── generation.py         prompt + LLM + limpeza da resposta
│   ├── pipeline.py           classe RAG (une tudo)
│   ├── ocr.py                OCR (EasyOCR) para páginas digitalizadas
│   ├── agent.py              agente ReAct + ferramentas
│   ├── analysis.py           PCA, K-means, silhueta, TF-IDF
│   ├── pdf_preview.py        miniaturas das páginas do PDF
│   └── report.py             relatório das perguntas (HTML e PDF)
├── eval/                   avaliação
│   ├── questions.json        22 perguntas (en/pt) com páginas e palavras-chave esperadas
│   ├── run_eval.py           busca: hit@3 e MRR@10
│   ├── run_generation_eval.py  respostas: corretas, recusas, idioma
│   └── results/              respostas geradas por cada LLM (JSON)
├── tests/                  testes unitários
├── scripts/
│   └── record_demo.py      grava o docs/demo.gif (Playwright)
├── docs/demo.gif
├── app.py                  interface web (Gradio)
├── main.py                 linha de comando
├── requirements.txt
└── requirements-dev.txt    + Playwright, só para gravar o GIF
```

Os arquivos gerados ficam em `data/`, que não vai para o Git:
- PDFs;
- índices em `data/index/`;
- cache da avaliação em `data/eval_cache/`;
- relatórios exportados em `data/exports/`.

## Créditos

- Baseado no notebook [RAG From Scratch](https://www.kaggle.com/code/anshulgupta1502/rag-from-scratch), de Anshul Gupta (Apache 2.0), reorganizado em módulos e ampliado com as mudanças descritas acima.
- Dados de exemplo: [Human Nutrition: 2020 Edition](https://pressbooks.oer.hawaii.edu/humannutrition2/), University of Hawai'i at Mānoa (CC BY 4.0).
- Modelos:
  - embedding: [multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base);
  - re-ranking: [mmarco-mMiniLMv2](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1);
  - LLMs: [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), [Gemma 2B](https://huggingface.co/google/gemma-2b-it) e [Gemma 2 2B](https://huggingface.co/google/gemma-2-2b-it);
  - OCR: [EasyOCR](https://github.com/JaidedAI/EasyOCR).

## Licença

[Apache 2.0](LICENSE)
