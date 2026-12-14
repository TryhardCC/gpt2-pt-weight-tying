# O treino: learning rate, otimizador, loss, validação e o laço principal.

import math

import torch
import torch.nn as nn

from config import (MAX_LEARNING_RATE, MIN_LEARNING_RATE, OPTIMIZER_CLIP, RANDOM_SEED,
                    START_LEARNING_RATE, WARMUP_FRAC, WEIGHT_DECAY)
from dataset import break_into_batches, load_tokenizer, load_tokens
from modelo import Model


def get_device():
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def learning_rate(step, total):
    warmup = total * WARMUP_FRAC
    if step < warmup:
        percent = step/warmup
        return START_LEARNING_RATE + percent*(MAX_LEARNING_RATE-START_LEARNING_RATE)
    else:
        percent = (step-warmup) / (total-warmup)
        mult = (1+math.cos(math.pi * percent))/2
        return MIN_LEARNING_RATE + (MAX_LEARNING_RATE - MIN_LEARNING_RATE) * mult


def create_optimizer(model):
    """AdamW com weight decay só nas matrizes das camadas lineares."""
    ids_with_decay = set()
    for module in model.modules():
        if isinstance(module, nn.Linear):
            ids_with_decay.add(id(module.weight))

    decay_on = []
    decay_off = []
    for parameter in model.parameters():
        if id(parameter) in ids_with_decay:
            decay_on.append(parameter)
        else:
            decay_off.append(parameter)

    return torch.optim.AdamW([
        {"params": decay_on, "weight_decay": WEIGHT_DECAY},
        {"params": decay_off, "weight_decay": 0.0},
    ])


def calculate_loss_on_batch(model, base_batch, target_batch, device, is_validation):
    if is_validation:
        model.eval()
    base_batch = base_batch.to(device)
    target_batch = target_batch.to(device)
    logits = model(base_batch)
    flattened_logits = logits.flatten(0, 1) #joins all windows from batch
    flattened_targets = target_batch.flatten() #same
    loss = torch.nn.functional.cross_entropy(flattened_logits, flattened_targets)
    return loss


def calculate_validation_loss(model, base_batches, target_batches, device):
    loss_sum = 0
    for i in range(len(base_batches)):
        with torch.no_grad():
            loss_sum += calculate_loss_on_batch(model, base_batches[i], target_batches[i], device, True).item()
    return loss_sum / len(base_batches)


def training_step(model, optimizer, base_batch, target_batch, lr, device):
    """Um passo: ajusta o learning rate, forward, loss, backward, clipping e passo do otimizador."""
    model.train()
    for group in optimizer.param_groups:
        group["lr"] = lr

    loss = calculate_loss_on_batch(model, base_batch, target_batch, device, False)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), OPTIMIZER_CLIP)
    optimizer.step()
    return loss


def train_model(model_path, corpus_path, validation_path, cache_dir, weight_tying):
    torch.manual_seed(RANDOM_SEED)
    device = get_device()

    tokenizer = load_tokenizer(model_path)
    base_batches, offset_batches = break_into_batches(load_tokens(tokenizer, corpus_path, cache_dir))
    validation_base_batches, validation_offset_batches = break_into_batches(load_tokens(tokenizer, validation_path, cache_dir))

    model = Model(weight_tying).to(device)
    optimizer = create_optimizer(model)

    print("initial validation loss:", calculate_validation_loss(model, validation_base_batches, validation_offset_batches, device))

    total = len(base_batches)
    for i in range(total):
        loss = training_step(model, optimizer, base_batches[i], offset_batches[i], learning_rate(i, total), device)

        print(f"\rtraining is at {(i+1)/total*100:.2f}% ({i+1}/{total}). loss is at {loss.item():.4f}", end="", flush=True)
        if (i + 1) % (total // 10) == 0 or i+1 == total:
            val_loss = calculate_validation_loss(model, validation_base_batches, validation_offset_batches, device)
            print(f"\rtraining is at {(i+1)/total*100:.2f}% ({i+1}/{total}). loss is at {loss.item():.4f}, validation loss is at {val_loss:.4f}\033[K")
