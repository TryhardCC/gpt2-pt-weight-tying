# Plano de estudo: 30 min por dia até a entrega (14/dez)

Regra de "pronto": um tema só está fechado quando o Lucas responde a pergunta do professor
**em voz alta, sem consultar nada**. Rodar o código não conta.

Formato de cada sessão (30 min):
- 5 min: revisão relâmpago do dia anterior (2 perguntas).
- 20 min: o tema do dia, sempre a partir do código real em `model.py` / `train.py`.
- 5 min: a pergunta do professor do dia. Se ele não souber responder, o tema volta no dia seguinte.

Onde estudar: sessão "Aulas: LLM do zero até o checkpoint".

## Semana 1: o modelo (o que deu errado no checkpoint)

| Dia | Tema | Mão na massa | Pergunta do professor |
|---|---|---|---|
| seg 30/11 | O GPT-2 de ponta a ponta: tokens, embeddings, 4 blocos Transformer, cabeça de saída | Seguir o caminho de um token em `GPTModel.forward` | O que é um bloco Transformer e quantos o seu modelo tem? |
| ter 1/12 | Atenção: query, key e value, pontuação, softmax (exemplo com 3 tokens) | Calcular uma atenção à mão, com números pequenos | O que a atenção faz com cada token? |
| qua 2/12 | Máscara causal e várias cabeças | Escrever a linha da máscara; trocar `n_heads` de 4 para 2 e rodar os testes | Por que a máscara é triangular? |
| qui 3/12 | O resto do bloco: feed-forward, atalho (residual), LayerNorm, dropout | Escrever o `TransformerBlock.forward` sozinho | Por que tem a soma `x + shortcut`? |
| sex 4/12 | **Revisão 1**: simulado oral só sobre o modelo | Explicar `model.py` de cima a baixo | Perguntas sorteadas dos dias 1 a 4 |

## Semana 2: o treino e as tarefas que faltam

| Dia | Tema | Mão na massa | Pergunta do professor |
|---|---|---|---|
| sáb 5/12 | Um passo de treino: loss, gradiente, learning rate, AdamW, weight decay | Seguir um passo dentro do loop de `train.py` | O que acontece num passo de treino? |
| dom 6/12 | Warmup, cosine decay, gradient clipping | Escrever `lr_no_passo` sozinho e conferir com o gráfico | O que é o warmup e por que usar? |
| seg 7/12 | Precisão mista, checkpoint e retomada, tokens/s e memória | Interromper e retomar um treino curto | O que acontece se o Colab cair no meio do treino? |
| ter 8/12 | Weight tying e contagem de parâmetros (com o resultado do 2º treino) | Contar os parâmetros à mão: 11,4M para 7,3M | O que muda nos parâmetros com weight tying? |
| qua 9/12 | Decodificação: temperatura, top-k, top-p | Gerar texto para os 3 prompts mudando cada um | Por que top-p gera textos diferentes de top-k? |
| qui 10/12 | Tokenizador BPE em detalhe | Segmentar à mão uma palavra escolhida na hora | Como o tokenizador segmenta esta palavra? |
| sex 11/12 | **Revisão 2**: simulado oral geral, com professor duro e alteração ao vivo | Uma alteração pequena no código, ao vivo | Qualquer uma |
| sáb 12/12 | Relatório: ler o rascunho, ajustar para a sua voz, entender cada número | Conferir cada número no log | De onde saiu este número? |
| dom 13/12 | Ensaio da apresentação de 10 min, `evaluate.py` e hash dos checkpoints | Rodar o `evaluate.py` e conferir o hash | Rode a avaliação agora. |

## O que a sessão manager entrega em paralelo (para o estudo ter material)

- até 7/12: precisão mista nos treinos, memória de pico no log e o treino do weight tying com a mesma semente e o mesmo orçamento;
- até 9/12: a decodificação (temperatura, top-k, top-p) com as amostras dos 3 prompts;
- até 11/12: rascunho do relatório, com declaração verdadeira de uso de IA;
- até 12/12: slides da apresentação.

Cada entrega só vira estudo no dia marcado acima. Se algum dia for pulado, o plano empurra um dia,
e as revisões (4/12 e 11/12) são as primeiras a ser encurtadas, nunca os temas novos.
