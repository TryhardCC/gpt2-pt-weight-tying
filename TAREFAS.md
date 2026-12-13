# Tarefas: Atividade 1 de LLM (entrega 14/dez)

Legenda: [x] feito · [ ] falta. Prioridade: **P1** exigido pelo enunciado · **P2** bônus · **P3** extra.

## Feito

- [x] Tokenizador próprio BPE 16k, fertilidade contra o gpt2 do tiktoken, segmentação de acentos, clíticos e conjugações (`tokenizer/resultados.md`)
- [x] Treino vanilla no Mac: loss val 4,66, ppl 105, BPB 1,34
- [x] Warmup + cosseno, gradient clipping, AdamW com decay só nos pesos
- [x] Checkpoint e retomada (com teste)

## P1: exigido pelo enunciado

- [ ] Refatoração própria do código (`refatoracao/`), passando nos testes equivalentes
- [ ] Precisão mista (`torch.autocast`): bf16 no MPS ou fp16 na T4. O vanilla atual rodou em fp32
- [ ] Memória de pico no log (hoje só aparece em CUDA; no Mac ficou vazia)
- [ ] Treino com weight tying (a modificação escolhida), mesma semente e mesmo orçamento do vanilla
- [ ] Refazer o vanilla nas mesmas condições do weight tying, se a precisão ou o dispositivo mudarem
- [ ] Decodificação: temperatura, top-k e top-p; comparar as saídas dos 3 prompts fixos
- [ ] Curvas de loss de treino e validação dos dois modelos
- [ ] README: um comando por experimento e o hash SHA-256 dos checkpoints finais
- [ ] Relatório de 4 a 6 páginas, com hipóteses antes dos experimentos e os artigos originais citados
- [ ] Apresentação de 10 minutos
- [ ] Estudo para a oral (`plano-estudo.md`)
- [ ] Depois do prazo: rodar `evaluate.py` no teste e pôr o BPB no relatório em até 48 h

## P2: bônus (até +1 ponto)

- [ ] BPE do zero, do jeito tradicional (junta só dentro da palavra), comparado com o da biblioteca
- [ ] BPE do zero, do jeito do Lucas (junta também entre palavras), comparado com os outros dois em fertilidade e BPB

## P3: extra

- [ ] Fine-tuning numa tarefa de classificação em português (cap. 6; também conta como bônus)
