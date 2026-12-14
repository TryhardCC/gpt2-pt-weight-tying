# Roteiro: do pseudocódigo ao código de verdade

Regras:
- Você escreve todo o código. Eu aponto o erro e explico em texto como resolver.
- Um passo = uma peça pequena + um teste que roda. Só avança quando o teste passa e você sabe explicar.
- O código novo fica em `refatoracao/gpt.py`. O código antigo (`model.py`, `train.py`...) não é tocado.

## Fase 0: preparar
- [ ] 0.1 Criar `refatoracao/gpt.py` e rodar um `import torch` nele.

## Fase 1: o modelo (sem treino ainda)
- [ ] 1.1 Embedding de token + embedding de posição. Teste: formato da saída.
- [ ] 1.2 LayerNorm (com eps, scale e shift). Teste: média 0 e desvio 1.
- [ ] 1.3 FFN (256 -> 1024 -> GELU -> 256). Teste: formato.
- [ ] 1.4 Atenção com 1 cabeça, sem máscara. Teste: formato.
- [ ] 1.5 Máscara causal. Teste: a posição t não vê t+1.
- [ ] 1.6 Várias cabeças (4).
- [ ] 1.7 Bloco Transformer (o seu `process_embedding`).
- [ ] 1.8 Modelo completo: 4 blocos + LayerNorm final + `out_head` (logits). Teste: ~11,4M parâmetros.
- [ ] 1.9 Flag de weight tying. Teste: ~7,3M parâmetros.

## Fase 2: os dados
- [ ] 2.1 Carregar o tokenizador da biblioteca e tokenizar o corpus.
- [ ] 2.2 Janelas: entrada `x` e alvo `y` (deslocado 1). Teste: `y` é `x` andando 1.
- [ ] 2.3 Lote de 64 janelas. Teste: loss inicial ~9,68.

## Fase 3: o treino
- [ ] 3.1 Passo de treino: forward, loss, backward, step. Teste: a loss cai num corpus minúsculo.
- [ ] 3.2 Learning rate com warmup + cosseno.
- [ ] 3.3 Gradient clipping e AdamW com decay só nas matrizes.
- [ ] 3.4 Loss de validação a cada 10%.
- [ ] 3.5 Log em CSV (loss, lr, tokens/s, memória de pico).
- [ ] 3.6 Checkpoint e retomada. Teste: retomar dá o mesmo resultado.
- [ ] 3.7 Precisão mista (bf16 no Mac).
- [ ] 3.8 Treino curto no Mac.

## Fase 4: a geração
- [ ] 4.1 Gulosa (argmax).
- [ ] 4.2 Temperatura.
- [ ] 4.3 Top-k.
- [ ] 4.4 Top-p.

## Fase 5: os experimentos
- [ ] 5.1 Treino vanilla completo.
- [ ] 5.2 Treino weight tying completo, mesma semente.
- [ ] 5.3 BPB, curvas, amostras dos 3 prompts.

## Fase 6: bônus
- [ ] 6.1 BPE do zero, jeito tradicional.
- [ ] 6.2 BPE do zero, juntando entre palavras.
