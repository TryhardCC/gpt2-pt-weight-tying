# Atividade 1: GPT-2 do zero em português

Disciplina de LLM da UFCG (prof. Leandro Marinho), trilha graduação. GPT-2 do livro
*Build a Large Language Model (From Scratch)* (Raschka), treinado do zero nas introduções de
trabalhos acadêmicos da UFCG, comparando o vanilla com **weight tying**.

## Arquivos

| Arquivo | O que tem |
|---|---|
| `model.py` | `GPTModel` dos caps. 3 e 4 do livro (atenção com máscara causal, LayerNorm, GELU, blocos) + flag `weight_tying` |
| `dados.py` | Tokenizador (interface do tiktoken), pré-tokenização com cache, janelas do `GPTDatasetV1`, embaralhamento com semente |
| `train.py` | Loop do Apêndice D: warmup + cosine decay, AdamW, gradient clipping, fp16 + GradScaler, checkpoint e retomada |
| `evaluate.py` | BPB de um checkpoint num arquivo de texto |
| `plot_curvas.py` | Gráfico das curvas a partir do CSV |
| `configs/*.yaml` | Um arquivo por experimento (`vanilla.yaml`, `weight_tying.yaml`) |
| `tokenizer/` | Tokenizador próprio (BPE de 16k) e o estudo de fertilidade |
| `logs/<experimento>/` | Logs versionados: `metricas.csv`, `treino.log`, `resumo.json`, `amostras.txt`, `curvas.png` |
| `colab/treino_vanilla.ipynb` | Notebook do Colab que roda tudo |
| `tests/test_gpt.py` | Testes rápidos (formatos, máscara causal, parâmetros, lr, loss inicial, retomada) |

## Comandos

Preparar o ambiente local (testes no Mac/CPU):

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
```

O corpus não vai para o git. Para os testes, deixe-o (ou um link para ele) em `./corpus`:

```bash
ln -s ~/pessoal/ufcg/llm-atividade1-gpt2/corpus corpus
```

Testes (uns 40 s na CPU):

```bash
.venv/bin/python -m pytest -v
```

Um treino (um comando por experimento; rodar de novo retoma do último checkpoint):

```bash
python train.py configs/vanilla.yaml --corpus_dir corpus --work_dir /caminho/para/checkpoints
```

```bash
python train.py configs/weight_tying.yaml --corpus_dir corpus --work_dir /caminho/para/checkpoints
```

Gráfico das curvas (um experimento ou a comparação):

```bash
python plot_curvas.py logs/vanilla/metricas.csv
```

```bash
python plot_curvas.py logs/vanilla/metricas.csv logs/weight_tying/metricas.csv --saida logs/comparacao.png
```

BPB de um checkpoint num arquivo de texto:

```bash
python evaluate.py /caminho/para/checkpoints/checkpoints/vanilla/final.pt corpus/val.txt
```

Hash do checkpoint final (vai para a tabela abaixo na entrega):

```bash
shasum -a 256 /caminho/para/checkpoints/checkpoints/vanilla/final.pt
```

## No Colab

1. Gere o zip do código (sempre que o código mudar):

   ```bash
   sh colab/empacotar.sh
   ```

2. Arraste `colab/llm-trabalho.zip` para a raiz do *Meu Drive* (conta pessoal do Colab).
3. No Colab: *Arquivo › Fazer upload de notebook* › `colab/treino_vanilla.ipynb`; escolha *T4 GPU* e
   *Executar tudo*. Se a sessão cair, execute tudo de novo: retoma do último checkpoint.

O notebook descompacta o código em `MyDrive/llm-trabalho`, baixa o corpus do Drive do professor
(guarda uma cópia do zip em `MyDrive/Atividade1_checkpoints`), pré-tokeniza uma vez e chama o
`train.py`. Os checkpoints ficam em `MyDrive/Atividade1_checkpoints/checkpoints/<experimento>/` e os
logs em `MyDrive/llm-trabalho/logs/<experimento>/`; copie essa pasta para `logs/` do repositório
para versioná-la.

## Configuração base

4 camadas, 4 cabeças, embedding 256, contexto 256, vocabulário 16.000, dropout 0,1, sem bias em Q/K/V.
Lote de 64 janelas de 256 tokens (16.384 tokens por passo), 1 época com janelas sem sobreposição
(~27,4M tokens, ~1.675 passos), semente 123.

| | Vanilla | Weight tying |
|---|---|---|
| Parâmetros totais | 11.414.016 | 7.318.016 (−16.000 × 256) |

Learning rate (Apêndice D): sobe linearmente de 1e-4 a 1e-3 nos primeiros 10% dos passos e
desce em cosseno até 1e-5. AdamW com weight decay 0,1.

## Decisões a justificar no relatório

- **Weight decay** só nos pesos das camadas `nn.Linear`. Biases, LayerNorm e embeddings ficam sem
  decay. Com weight tying, a matriz compartilhada também é o peso de `out_head` (uma `nn.Linear`),
  então recebe decay; no vanilla, `tok_emb` não recebe e `out_head` recebe.
- **Gradient clipping** em todos os passos (o Apêndice D só corta depois do warmup).
- **Precisão mista**: fp16 com `GradScaler`, porque a T4 não tem bf16. O `unscale_` vem antes do clipping.
- **Embaralhamento**: uma permutação das janelas com semente fixa; o lote do passo *p* são as posições
  *p·64 … p·64+63*. Por isso a posição no dataloader salva no checkpoint é só o número do passo.
- **Retomada**: o checkpoint guarda modelo, otimizador, GradScaler, passo, tempo e o estado do gerador
  aleatório (dropout). O teste `test_treino_curto_loss_cai_e_retomada_da_o_mesmo_resultado` interrompe um
  treino e confere que, retomado, ele chega aos mesmos pesos que sem interrupção.
- **BPB**: mesma conta do notebook do professor (bytes de cada token decodificado isoladamente,
  `<|endoftext|>` conta 1 byte).

## Checkpoints da entrega (SHA-256)

| Experimento | Arquivo | SHA-256 |
|---|---|---|
| vanilla | `final.pt` | _a preencher_ |
| weight_tying | `final.pt` | _a preencher_ |
