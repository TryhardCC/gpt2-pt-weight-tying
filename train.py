"""Treina o GPT-2 por uma época do corpus com o loop do Apêndice D do livro.

Uso:
    python train.py configs/vanilla.yaml --corpus_dir <pasta com train.txt e val.txt> \
                                         --work_dir <pasta para cache e checkpoints>

Rodar o MESMO comando de novo retoma do último checkpoint (útil quando o Colab cai).

O que este script faz, em ordem:
  1. lê a configuração, fixa a semente e pré-tokeniza o corpus (uma vez, com cache em disco);
  2. cria o modelo, o AdamW e o GradScaler; se houver checkpoint, carrega tudo dele;
  3. loop de treino: warmup linear + cosine decay, precisão mista fp16, gradient clipping;
  4. a cada 10% do treino mede a loss de validação; a cada N passos salva checkpoint;
  5. no fim: BPB de validação, amostras dos 3 prompts fixos e o checkpoint final.

Saídas versionáveis (vão para o git): logs/<nome>/metricas.csv, treino.log, resumo.json, amostras.txt
Saídas pesadas (não vão para o git): <work_dir>/checkpoints/<nome>/ultimo.pt e final.pt
"""

import argparse
import csv
import json
import math
import os
import random
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
import yaml

from dados import GPTDatasetTokens, TokenizadorUFCG, ordem_das_janelas, pre_tokenizar, sha256_arquivo
from evaluate import bits_por_byte, escolher_dispositivo
from model import GPTModel, contar_parametros, generate_text_simple

PASTA_REPO = os.path.dirname(os.path.abspath(__file__))

# Prompts fixos da disciplina para as amostras geradas
PROMPTS = ["Nos últimos anos,", "Este trabalho tem como objetivo", "No contexto brasileiro,"]

COLUNAS_CSV = ["passo", "tokens_vistos", "lr", "loss_treino", "loss_val", "perplexidade_val",
               "tokens_por_s", "memoria_pico_mb", "tempo_parede_s"]


def carregar_config(caminho, corpus_dir):
    """Lê o YAML e resolve o caminho do tokenizador.
    "{corpus_dir}" no caminho vira a pasta do corpus; caminho relativo é relativo ao repositório."""
    with open(caminho, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    tok = cfg["tokenizer"].replace("{corpus_dir}", corpus_dir)
    if not os.path.isabs(tok):
        tok = os.path.join(PASTA_REPO, tok)
    cfg["tokenizer_resolvido"] = tok
    return cfg


def lr_no_passo(passo, total, warmup, lr_inicial, lr_pico, lr_min):
    """Learning rate do passo, como no Apêndice D.
    - warmup: sobe em linha reta de lr_inicial até lr_pico nos primeiros `warmup` passos;
    - depois: desce de lr_pico até lr_min seguindo meia onda do cosseno (de cos(0)=1 a cos(pi)=-1).
      0.5 * (1 + cos(pi * progresso)) vai de 1 a 0 conforme o progresso vai de 0 a 1."""
    if passo < warmup:
        return lr_inicial + passo * (lr_pico - lr_inicial) / warmup
    progresso = (passo - warmup) / (total - warmup)
    return lr_min + (lr_pico - lr_min) * 0.5 * (1 + math.cos(math.pi * progresso))


def criar_otimizador(model, lr, weight_decay):
    """AdamW com weight decay só nas matrizes de pesos das camadas lineares.
    Sem decay: biases, parâmetros do LayerNorm (scale e shift) e embeddings.
    Com weight tying, a matriz compartilhada também é o peso da camada linear out_head,
    então ela entra no grupo COM decay (cada parâmetro só pode estar em um grupo)."""
    ids_com_decay = {id(m.weight) for m in model.modules() if isinstance(m, nn.Linear)}
    com_decay = [p for p in model.parameters() if id(p) in ids_com_decay]
    sem_decay = [p for p in model.parameters() if id(p) not in ids_com_decay]
    grupos = [
        {"params": com_decay, "weight_decay": weight_decay},
        {"params": sem_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(grupos, lr=lr)


@torch.no_grad()
def avaliar_loss(model, dataset, batch_size, device, contexto_precisao):
    """Loss média (por token) sobre TODAS as janelas do conjunto de validação."""
    model.eval()
    soma, n_tokens = 0.0, 0
    for inicio in range(0, len(dataset), batch_size):
        x, y = dataset.lote(range(inicio, min(inicio + batch_size, len(dataset))))
        x, y = x.to(device), y.to(device)
        with contexto_precisao():
            logits = model(x)
        soma += torch.nn.functional.cross_entropy(
            logits.flatten(0, 1).float(), y.flatten(), reduction="sum").item()
        n_tokens += y.numel()
    model.train()
    return soma / n_tokens


def salvar_atomico(objeto, caminho):
    """Grava num arquivo temporário e só então renomeia. Se a sessão cair no meio da gravação,
    o checkpoint anterior continua inteiro."""
    torch.save(objeto, caminho + ".tmp")
    os.replace(caminho + ".tmp", caminho)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Treina o GPT-2 por uma época.")
    parser.add_argument("config", help="arquivo YAML do experimento, ex.: configs/vanilla.yaml")
    parser.add_argument("--corpus_dir", required=True, help="pasta com train.txt e val.txt")
    parser.add_argument("--work_dir", required=True, help="pasta para o cache de tokens e os checkpoints")
    parser.add_argument("--log_dir", default=None, help="padrão: logs/<nome> dentro do repositório")
    parser.add_argument("--device", default=None, help="cuda, mps ou cpu (padrão: o melhor disponível)")
    parser.add_argument("--parar_no_passo", type=int, default=None,
                        help="só para testes: interrompe depois deste passo, como se a sessão caísse")
    args = parser.parse_args(argv)

    cfg = carregar_config(args.config, args.corpus_dir)
    cfg_modelo, cfg_treino = cfg["modelo"], cfg["treino"]
    nome = cfg["nome"]

    # ---------------------------------------------------------------- pastas e log
    log_dir = args.log_dir or os.path.join(PASTA_REPO, "logs", nome)
    pasta_ckpt = os.path.join(args.work_dir, "checkpoints", nome)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(pasta_ckpt, exist_ok=True)
    caminho_ultimo = os.path.join(pasta_ckpt, "ultimo.pt")
    caminho_final = os.path.join(pasta_ckpt, "final.pt")
    caminho_csv = os.path.join(log_dir, "metricas.csv")

    def registrar(msg):
        print(msg, flush=True)
        with open(os.path.join(log_dir, "treino.log"), "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    # ---------------------------------------------------------------- semente e dispositivo
    seed = cfg_treino["seed"]
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    device = torch.device(args.device) if args.device else escolher_dispositivo()
    # Precisão mista: a T4 não tem bf16 rápido, então usamos fp16 + GradScaler (slides de otimização).
    # Fora da GPU NVIDIA (testes no Mac) treinamos em fp32 normal.
    usar_fp16 = cfg_treino["precisao"] == "fp16" and device.type == "cuda"

    def contexto_precisao():
        # autocast: as multiplicações de matrizes rodam em fp16; os pesos continuam em fp32
        return torch.autocast("cuda", dtype=torch.float16) if usar_fp16 else nullcontext()

    # ---------------------------------------------------------------- dados
    tokenizer = TokenizadorUFCG(cfg["tokenizer_resolvido"])
    cfg["tokenizer_sha256"] = sha256_arquivo(cfg["tokenizer_resolvido"])
    assert tokenizer.n_vocab == cfg_modelo["vocab_size"], \
        f"o tokenizador tem {tokenizer.n_vocab} tokens, mas a config diz {cfg_modelo['vocab_size']}"

    pasta_tokens = os.path.join(args.work_dir, "tokens")
    train_ids = pre_tokenizar(os.path.join(args.corpus_dir, "train.txt"), tokenizer, pasta_tokens)
    val_ids = pre_tokenizar(os.path.join(args.corpus_dir, "val.txt"), tokenizer, pasta_tokens)

    contexto = cfg_modelo["context_length"]
    batch_size = cfg_treino["batch_size"]
    # stride = contexto: janelas sem sobreposição, cada token de treino aparece uma vez na época
    train_ds = GPTDatasetTokens(train_ids, contexto, stride=contexto)
    val_ds = GPTDatasetTokens(val_ids, contexto, stride=contexto)

    passos_totais = len(train_ds) // batch_size     # 1 época; o último lote incompleto é descartado
    tokens_por_passo = batch_size * contexto
    warmup = int(cfg_treino["warmup_frac"] * passos_totais)
    n_aval = cfg_treino["avaliacoes"]
    passos_de_avaliacao = {round(passos_totais * k / n_aval) for k in range(1, n_aval + 1)}
    ordem = ordem_das_janelas(len(train_ds), seed)  # embaralhamento fixo da época

    # ---------------------------------------------------------------- modelo e otimizador
    model = GPTModel(cfg_modelo).to(device)
    optimizer = criar_otimizador(model, cfg_treino["lr_pico"], cfg_treino["weight_decay"])
    # O GradScaler multiplica a loss antes do backward para gradientes pequenos não virarem 0 em fp16.
    # Com enabled=False ele não faz nada, e o mesmo código serve para o treino em fp32.
    scaler = torch.amp.GradScaler("cuda", enabled=usar_fp16)

    # ---------------------------------------------------------------- retomada
    passo_inicial, tempo_anterior = 0, 0.0
    if os.path.exists(caminho_ultimo):
        ck = torch.load(caminho_ultimo, map_location="cpu", weights_only=False)
        if ck["config"]["tokenizer_sha256"] != cfg["tokenizer_sha256"]:
            raise SystemExit(f"O checkpoint em {caminho_ultimo} foi treinado com outro tokenizador. "
                             "Use outro nome de experimento ou apague a pasta do checkpoint.")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        # O "scheduler" é a função lr_no_passo: depende só do passo, então salvar o passo basta.
        passo_inicial = ck["passo"]
        tempo_anterior = ck["tempo_parede_s"]
        # Estado dos geradores aleatórios (o dropout usa): com ele, retomar dá o mesmo resultado
        torch.set_rng_state(ck["rng_cpu"])
        if device.type == "cuda" and ck.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all(ck["rng_cuda"])
        # Linhas do CSV escritas depois do checkpoint serão refeitas: descarta-as
        with open(caminho_csv, encoding="utf-8") as f:
            linhas = [l for l in csv.DictReader(f) if int(l["passo"]) <= passo_inicial]
        with open(caminho_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLUNAS_CSV)
            w.writeheader()
            w.writerows(linhas)
        registrar(f"\nRetomando do passo {passo_inicial} de {passos_totais} ({caminho_ultimo})")
    else:
        registrar(f"Experimento: {nome}")
        registrar(f"Parâmetros totais: {contar_parametros(model):,}")
        registrar(f"Config: {json.dumps(cfg, ensure_ascii=False)}")
        registrar(f"Dispositivo: {device} | fp16: {usar_fp16}")
        registrar(f"Tokens: treino {len(train_ids):,} | validação {len(val_ids):,}")
        registrar(f"Passos: {passos_totais:,} ({tokens_por_passo:,} tokens por passo, "
                  f"{passos_totais * tokens_por_passo:,} tokens na época) | warmup: {warmup}")
        # Loss de validação antes de treinar: deve ficar perto de ln(vocab) = ln(16000) ≈ 9,68
        loss_val = avaliar_loss(model, val_ds, batch_size, device, contexto_precisao)
        registrar(f"Loss de validação inicial: {loss_val:.3f} (esperado ≈ {math.log(cfg_modelo['vocab_size']):.2f})")
        with open(caminho_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLUNAS_CSV)
            w.writeheader()
            w.writerow({"passo": 0, "tokens_vistos": 0, "loss_val": f"{loss_val:.5f}",
                        "perplexidade_val": f"{math.exp(loss_val):.2f}", "tempo_parede_s": 0})

    # ---------------------------------------------------------------- loop de treino
    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    inicio_sessao = time.time()
    inicio_janela = time.time()                    # para medir tokens/s entre dois registros
    tokens_na_janela, soma_loss, n_loss = 0, 0.0, 0

    for passo in range(passo_inicial, passos_totais):
        lr = lr_no_passo(passo, passos_totais, warmup,
                         cfg_treino["lr_inicial"], cfg_treino["lr_pico"], cfg_treino["lr_min"])
        for grupo in optimizer.param_groups:
            grupo["lr"] = lr

        # Lote do passo: as janelas nas posições [passo*B, (passo+1)*B) da permutação da época
        indices = ordem[passo * batch_size:(passo + 1) * batch_size]
        x, y = train_ds.lote(indices)
        x, y = x.to(device), y.to(device)

        with contexto_precisao():
            logits = model(x)                                            # (b, T, vocab)
            loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten())

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()      # backward da loss escalada
        scaler.unscale_(optimizer)         # desfaz a escala ANTES do clipping (senão o limite muda)
        # Gradient clipping: se a norma de todos os gradientes juntos passar de 1.0, reduz o vetor
        # para norma 1.0 sem mudar a direção. (O Apêndice D só corta depois do warmup; aqui cortamos
        # sempre, o que é o mais comum e só protege contra picos.)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg_treino["grad_clip"])
        scaler.step(optimizer)             # pula o passo se apareceu inf/NaN nos gradientes
        scaler.update()                    # ajusta o fator de escala para o próximo passo

        soma_loss += loss.detach().float()
        n_loss += 1
        tokens_na_janela += tokens_por_passo
        feitos = passo + 1                 # passos concluídos até aqui

        # ------------------------------------------------ registro no CSV
        avaliar_agora = feitos in passos_de_avaliacao
        if feitos % cfg_treino["log_a_cada"] == 0 or avaliar_agora or feitos == passos_totais:
            if device.type == "cuda":
                torch.cuda.synchronize()   # espera a GPU terminar para o tempo medido ser real
            tokens_por_s = tokens_na_janela / (time.time() - inicio_janela)
            linha = {
                "passo": feitos,
                "tokens_vistos": feitos * tokens_por_passo,
                "lr": f"{lr:.3e}",
                "loss_treino": f"{(soma_loss / n_loss).item():.5f}",   # média desde o último registro
                "tokens_por_s": f"{tokens_por_s:.0f}",
                "memoria_pico_mb": f"{torch.cuda.max_memory_allocated() / 2**20:.0f}" if device.type == "cuda" else "",
                "tempo_parede_s": f"{tempo_anterior + time.time() - inicio_sessao:.1f}",
            }
            if avaliar_agora:
                loss_val = avaliar_loss(model, val_ds, batch_size, device, contexto_precisao)
                linha["loss_val"] = f"{loss_val:.5f}"
                linha["perplexidade_val"] = f"{math.exp(loss_val):.2f}"
                registrar(f"passo {feitos}/{passos_totais} | loss treino {linha['loss_treino']} | "
                          f"loss val {loss_val:.4f} | ppl val {math.exp(loss_val):.1f} | "
                          f"{tokens_por_s:,.0f} tokens/s")
            with open(caminho_csv, "a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=COLUNAS_CSV).writerow(linha)
            inicio_janela = time.time()    # o tempo da validação não entra no tokens/s
            tokens_na_janela, soma_loss, n_loss = 0, 0.0, 0

        # ------------------------------------------------ checkpoint
        if feitos % cfg_treino["checkpoint_a_cada"] == 0 or feitos == passos_totais:
            salvar_atomico({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "passo": feitos,                 # = posição no "dataloader" (lotes já usados)
                "tempo_parede_s": tempo_anterior + time.time() - inicio_sessao,
                "rng_cpu": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                "config": cfg,
            }, caminho_ultimo)
            registrar(f"checkpoint salvo no passo {feitos}")

        if args.parar_no_passo is not None and feitos >= args.parar_no_passo:
            registrar(f"parando no passo {feitos} (--parar_no_passo)")
            return

    # ---------------------------------------------------------------- fim: métricas finais
    ck = torch.load(caminho_ultimo, map_location="cpu", weights_only=False)
    tempo_total = ck["tempo_parede_s"]
    bpb = bits_por_byte(model, val_ids, tokenizer, contexto, device, batch_size)
    with open(caminho_csv, encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    loss_val_final = float(linhas[-1]["loss_val"])   # a última linha é a avaliação do passo final
    vazoes = [float(l["tokens_por_s"]) for l in linhas if l["tokens_por_s"]]
    memorias = [float(l["memoria_pico_mb"]) for l in linhas if l["memoria_pico_mb"]]
    resumo = {
        "experimento": nome,
        "parametros_totais": contar_parametros(model),
        "passos": passos_totais,
        "tokens_de_treino": passos_totais * tokens_por_passo,
        "loss_val_final": loss_val_final,
        "perplexidade_val_final": math.exp(loss_val_final),
        "bpb_val": bpb,
        "tokens_por_s_mediana": float(np.median(vazoes)) if vazoes else None,
        "memoria_pico_mb": max(memorias) if memorias else None,
        "tempo_parede_total_s": tempo_total,
        "tokenizer_sha256": cfg["tokenizer_sha256"],
    }
    with open(os.path.join(log_dir, "resumo.json"), "w", encoding="utf-8") as f:
        json.dump(resumo, f, indent=2, ensure_ascii=False)

    # Amostras com decodificação gulosa (temperatura/top-k/top-p vêm na tarefa de decodificação)
    model.eval()
    with open(os.path.join(log_dir, "amostras.txt"), "w", encoding="utf-8") as f:
        for prompt in PROMPTS:
            entrada = torch.tensor([tokenizer.encode(prompt)], device=device)
            saida = generate_text_simple(model, entrada, max_new_tokens=50, context_size=contexto)
            f.write(f"### {prompt}\n{tokenizer.decode(saida[0].tolist())}\n\n")

    # Checkpoint final só com o necessário para avaliar: é dele que sai o hash SHA-256 da entrega
    salvar_atomico({"model": model.state_dict(), "config": cfg, "passo": passos_totais}, caminho_final)
    registrar(f"\nFim. Loss val {loss_val_final:.4f} | ppl {math.exp(loss_val_final):.1f} | BPB val {bpb:.4f} | "
              f"tempo total {tempo_total / 60:.1f} min")
    registrar(f"Checkpoint final: {caminho_final}\nSHA-256: {sha256_arquivo(caminho_final)}")


if __name__ == "__main__":
    main()
