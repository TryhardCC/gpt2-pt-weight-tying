import torch
from modelo import Model
from dataset import load_tokenizer
from treino import get_device
from config import RANDOM_SEED


def load_model(model_path, device):
    saved_model = torch.load(model_path)
    model = Model(saved_model["weight_tying"])
    model = model.to(device)
    model.eval()
    model.load_state_dict(saved_model["model"])
    return model

def apply_top_k(logits, k):
    if k <= 0:
        return logits
    kth_biggest = torch.topk(logits, k).values[-1]
    return logits.masked_fill(logits < kth_biggest, float("-inf"))

def apply_top_p(logits, p):
    if p <= 0 or 1 <= p:
        return logits
    
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    probs = torch.softmax(sorted_logits, dim=-1)
    cumulative = torch.cumsum(probs, dim=-1)
    idx = torch.searchsorted(cumulative, p)
    limite = sorted_logits[idx]
    return logits.masked_fill(logits < limite, float("-inf"))



def generate(model_dir, model_path, max_generation_length, generation_initial_text, temperature, top_k, top_p):
    torch.manual_seed(RANDOM_SEED)
    device = get_device()
    model = load_model(model_path, device)
    tokenizer = load_tokenizer(model_dir)
    

    tokens = [0] + tokenizer.encode(generation_initial_text).ids #0 = end_of_text
    with torch.no_grad():
        while len(tokens) < max_generation_length:
            window = torch.tensor([tokens[-256:]], device=device)  
            logits = model(window)
            next_token_logits = logits[0, -1] #last logits from first (and only) batch
            if temperature==0:
                next_token = torch.argmax(next_token_logits).item()
            else:
                next_token_logits = next_token_logits/temperature
                next_token_logits = apply_top_k(next_token_logits, top_k)
                next_token_logits = apply_top_p(next_token_logits, top_p)
                probs = torch.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1).item()
            tokens.append(next_token)

    output = tokenizer.decode(tokens)
    print(output)