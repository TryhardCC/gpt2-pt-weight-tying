# Atividade 1: GPT-2 do zero em português

Disciplina de LLM da UFCG (prof. Leandro Marinho), trilha graduação. GPT-2 do livro
*Build a Large Language Model (From Scratch)* (Raschka), treinado do zero nas introduções de
trabalhos acadêmicos da UFCG, comparando o vanilla com **weight tying**.

Todo o código foi reescrito por mim do zero; os dois treinos oficiais, as amostras, as curvas e o
BPB saíram dele.

## Arquivos

| Arquivo | O que tem |
|---|---|
| `gpt.py` | Ponto de entrada: lê os argumentos e chama o modo (`train_tokenizer`, `tokenizer_stats`, `train_model`, `generate`, `evaluate`) |
| `config.py` | Hiperparâmetros (vocabulário, contexto, lote, dimensões, learning rate, semente) |
| `modelo.py` | LayerNorm, FeedForward, atenção multi-cabeça com máscara causal, bloco Transformer, modelo com `weight_tying` |
| `dataset.py` | Treino do tokenizador (BPE ByteLevel 16k), fertilidade e segmentação contra o gpt2 do tiktoken, tokenização com cache, janelas sem sobreposição e lotes |
| `treino.py` | AdamW (decay só nas lineares), warmup + cosseno, clipping, precisão mista bf16, validação, log CSV, backup e retomada |
| `generation.py` | Geração: greedy, temperatura, top-k, top-p |
| `evaluate.py` | BPB de um checkpoint num arquivo de texto (`python evaluate.py <checkpoint> <texto>`) |
| `plot_curves.py` | Curvas de loss e learning rate a partir dos CSVs, com resumo das métricas |
| `medidas_extras.py` | Medidas citadas no relatório: fp32 vs bf16 vs fp16 (ms/passo e memória) e tokens/s da geração |
| `relatorio/relatorio.md` | Relatório |
| `test_refatoracao.py` | Testes (formato, máscara causal, parâmetros, decay, LR, lotes, loss inicial, retomada) |

Resultados versionados:

| Caminho | O que tem |
|---|---|
| `logs/refatoracao/<experimento>/*.csv` | Log por passo: loss de treino, loss de validação (a cada 10%), LR, tokens/s, memória de pico, tempo |
| `logs/refatoracao/<experimento>/param_count.txt` | Número de parâmetros do modelo treinado |
| `resultados/tokenizador.txt` | Fertilidade na validação (nosso 16k vs gpt2) e segmentação de acentos, clíticos e conjugações |
| `resultados/medidas_extras.txt` | Saída do `medidas_extras.py` |
| `resultados/curvas.png` | Curvas dos dois experimentos |
| `resultados/amostras.md` | 3 prompts fixos × 2 modelos × greedy, temperatura 0,7, top-k 5, top-k 5 + top-p 0,9 |

## Comandos

Ambiente (Python 3.12, PyTorch 2.15, Mac com MPS):

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
```

O corpus não vai para o git; deixe `train.txt` e `val.txt` em `./corpus`.

Testes (uns 5 s na CPU):

```bash
.venv/bin/pytest test_refatoracao.py -v
```

Tokenizador (grava `model/tokenizer.json`):

```bash
.venv/bin/python gpt.py --mode train_tokenizer
```

Fertilidade e segmentação do tokenizador, comparando com o gpt2 do tiktoken:

```bash
.venv/bin/python gpt.py --mode tokenizer_stats > resultados/tokenizador.txt
```

Treino, um comando por experimento (~11 min cada no Mac):

```bash
.venv/bin/python gpt.py --mode train_model --log_dir logs/refatoracao/vanilla --backup_path backup/vanilla
```

```bash
.venv/bin/python gpt.py --mode train_model --weight_tying --log_dir logs/refatoracao/weight_tying --backup_path backup/weight_tying
```

Para retomar um treino interrompido, repita o comando com `--load_backup backup/<experimento>/backup_<data>.pt`.
O backup é salvo a cada 10% do treino; o de 100% é o modelo final.

BPB (troque `corpus/val.txt` pelo arquivo de teste quando ele for liberado):

```bash
.venv/bin/python evaluate.py backup/vanilla/backup_20261214-154131.pt corpus/val.txt
```

```bash
.venv/bin/python evaluate.py backup/weight_tying/backup_20261214-155341.pt corpus/val.txt
```

Geração:

```bash
.venv/bin/python gpt.py --mode generate --model_path backup/vanilla/backup_20261214-154131.pt --generation_initial_text "Nos últimos anos," --top_k 5 --top_p 0.9
```

Curvas:

```bash
.venv/bin/python plot_curves.py logs/refatoracao/vanilla/*.csv logs/refatoracao/weight_tying/*.csv
```

Medidas extras (precisão mista e velocidade de geração):

```bash
.venv/bin/python medidas_extras.py > resultados/medidas_extras.txt
```

Hash de um checkpoint:

```bash
shasum -a 256 backup/vanilla/backup_20261214-154131.pt
```

## Configuração

4 blocos, 4 cabeças, embedding 256, contexto 256, vocabulário 16.000, sem dropout, sem bias em Q/K/V
e na cabeça de saída. Embeddings iniciados com desvio 0,02. Lote de 64 janelas de 256 tokens
(16.384 tokens por passo), 1 época com janelas sem sobreposição em ordem embaralhada
(1.678 passos, 27,5M tokens), semente 123.

| | Vanilla | Weight tying |
|---|---|---|
| Parâmetros | 11.414.016 | 7.318.016 (−16.000 × 256) |

Learning rate: sobe linearmente de 1e-4 a 1e-3 nos primeiros 10% dos passos e desce em cosseno até
1e-5. AdamW com weight decay 0,1 só nos pesos das `nn.Linear`. Gradient clipping em 1,0.
Precisão mista com `torch.autocast` em bf16 (logits convertidos para fp32 antes da entropia cruzada).

## Tokenizador

BPE em nível de byte, 16.000 tokens, treinado só no `train.txt`. Saiu idêntico, byte a byte, ao
tokenizador de referência do professor (mesmo SHA-256 do `tokenizer.json`).

| Validação (1.152 documentos, 1.146.783 palavras) | Tokens | Fertilidade (tokens/palavra) |
|---|---|---|
| Nosso BPE 16k | 1.574.990 | 1,373 |
| gpt2 (tiktoken, 50.257) | 2.785.704 | 2,429 |

## Resultados (validação)

| | Vanilla | Weight tying |
|---|---|---|
| Loss de validação final | 4,019 | 4,162 |
| Perplexidade | 55,6 | 64,2 |
| BPB (`corpus/val.txt`, fp32) | 1,1603 | 1,2015 |
| Tempo de treino | 11,4 min | 11,0 min |
| Tokens/s (mediana) | 51.295 | 52.445 |
| Memória de pico (MPS) | 6.131 MB | 5.123 MB |

## Checkpoints da entrega (SHA-256)

Os checkpoints não vão para o git (o vanilla passa do limite de 100 MB do GitHub). Eles estão no
Google Drive: <https://drive.google.com/drive/folders/1TlDnl70C9vNOGZYGXHblB2LhgcN6oev1?usp=sharing>.
Depois de baixar, coloque cada um no caminho da tabela e confira o hash com `shasum -a 256 <arquivo>`.

| Experimento | Arquivo | SHA-256 |
|---|---|---|
| vanilla | `backup/vanilla/backup_20261214-154131.pt` | `92207a01b24f55cd4d7c28698caa369e7357b1dc35b24fb1f5ee1dc14f113785` |
| weight_tying | `backup/weight_tying/backup_20261214-155341.pt` | `277127658d43a94587ccaf295861c7181eb56a893c1d5cc102a33266046b2b2f` |
| tokenizador | `model/tokenizer.json` | `05cd1d878f679dd7dd67fda7b962705fa1f73525c89b10935d835da9493f8bdf` |
