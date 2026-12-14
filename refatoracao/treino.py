import math

import torch
import torch.nn as nn

from config import (MAX_LEARNING_RATE, MIN_LEARNING_RATE, OPTIMIZER_CLIP, RANDOM_SEED,
                    START_LEARNING_RATE, WARMUP_FRAC, WEIGHT_DECAY, WINDOW_LENGTH, BATCH_SIZE)
from dataset import break_into_batches, load_tokenizer, load_tokens
from modelo import Model
import time
import os
import csv
import datetime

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
    with torch.autocast(device, dtype=torch.bfloat16): #mixed precision
        logits = model(base_batch).float()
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


def start_csv(dir_path):
    os.makedirs(dir_path, exist_ok=True)
    filename = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")+".csv"
    file = open(os.path.join(dir_path, filename), "w", newline="")
    writer = csv.writer(file)
    writer.writerow(["step", "loss_train", "loss_val", "learning_rate", "tokens_per_s", "peak_memory_mb", "time_s"])
    file.close()
    return os.path.join(dir_path, filename)

def log_csv(csv_path, step, loss_train, loss_val, learning_rate, tokens_per_s, peak_memory_mb, time_s):
    file = open(csv_path, "a", newline="")
    writer = csv.writer(file)
    writer.writerow([step, loss_train, loss_val, learning_rate, tokens_per_s, peak_memory_mb, time_s])
    file.close()

def load_backup(backup_path, device):
    backup = torch.load(backup_path)
    model = Model(backup["weight_tying"]).to(device)
    model.load_state_dict(backup["model"])
    optimizer = create_optimizer(model)
    optimizer.load_state_dict(backup["optimizer"])
    return model, optimizer, backup["step"]

def save_backup(backup_dir, backup_filename, model, optimizer, step):
    os.makedirs(backup_dir, exist_ok=True)
    backup_path = os.path.join(backup_dir, backup_filename)
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step + 1, "weight_tying": model.weight_tying}, backup_path+".tmp")
    os.replace(backup_path + ".tmp", backup_path)




def train_model(model_dir, corpus_path, validation_path, cache_dir, log_dir, backup_dir, load_backup_from_path, weight_tying):
    torch.manual_seed(RANDOM_SEED)
    device = get_device()
    log_path = start_csv(log_dir)

    tokenizer = load_tokenizer(model_dir)
    base_batches, offset_batches = break_into_batches(load_tokens(tokenizer, corpus_path, cache_dir))
    validation_base_batches, validation_offset_batches = break_into_batches(load_tokens(tokenizer, validation_path, cache_dir))

    model = Model(weight_tying).to(device)
    optimizer = create_optimizer(model)
    starting_step = 0
    if load_backup_from_path:
        model, optimizer, starting_step = load_backup(load_backup_from_path, device)
    
    param_count = sum(p.numel() for p in model.parameters())
    print("param count:", param_count)
    with open(os.path.join(log_dir, "param_count.txt"), "w") as f:
        f.write(f"{param_count}\n")
    current_backup_filename = "backup_"+datetime.datetime.now().strftime("%Y%m%d-%H%M%S")+".pt"

    start_time = time.time()
    peak_mem = torch.mps.driver_allocated_memory() / (2**20)
    init_val_loss = calculate_validation_loss(model, validation_base_batches, validation_offset_batches, device)
    print("initial validation loss:", init_val_loss)
    log_csv(log_path, 0, "", init_val_loss,"", "", "", "")

    total = len(base_batches)
    for step in range(starting_step, total):
        step_start = time.time()
        loss = training_step(model, optimizer, base_batches[step], offset_batches[step], learning_rate(step, total), device)
        print(f"\rtraining is at {(step+1)/total*100:.2f}% ({step+1}/{total}). loss is at {loss.item():.4f}", end="", flush=True)
        step_end = time.time()
        val_loss = ""
        if (step + 1) % (total // 10) == 0 or step+1 == total:
            val_loss = calculate_validation_loss(model, validation_base_batches, validation_offset_batches, device)
            save_backup(backup_dir, current_backup_filename, model, optimizer, step)
            print(f"\rtraining is at {(step+1)/total*100:.2f}% ({step+1}/{total}). loss is at {loss.item():.4f}, validation loss is at {val_loss:.4f}\033[K. backup saved at {os.path.join(backup_dir, current_backup_filename)}")

        tps = (WINDOW_LENGTH * BATCH_SIZE) / (step_end - step_start)
        peak_mem = max(peak_mem, torch.mps.driver_allocated_memory()/ (2**20))
        log_csv(log_path, step+1, loss.item(), val_loss, learning_rate(step, total), tps, peak_mem, time.time() - start_time)

    save_backup(model_dir, "final_"+datetime.datetime.now().strftime("%Y%m%d-%H%M%S")+".pt", model, optimizer, len(base_batches)-1)
