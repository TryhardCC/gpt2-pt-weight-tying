import torch
import argparse
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers, processors
import os
import hashlib
import torch.nn as nn
import math

VOCAB_SIZE = 16000
WINDOW_LENGTH = 256
BATCH_SIZE = 64
RANDOM_SEED = 123
EMBEDDING_DIMENSIONS = 256
NUM_ATTENTION_HEADS = 4
NUM_TRANSFORMER_BLOCKS = 4
START_LEARNING_RATE = 1e-4
MAX_LEARNING_RATE = 1e-3
MIN_LEARNING_RATE = 1e-5
WARMUP_FRAC = 0.1
OPTIMIZER_CLIP = 1.0
WEIGHT_DECAY = 0.1

class Model(nn.Module):
    def __init__(self, weight_tying=False):
        super().__init__()
        self.embeddings = nn.Embedding(VOCAB_SIZE, EMBEDDING_DIMENSIONS)
        self.pos_embeddings = nn.Embedding(WINDOW_LENGTH, EMBEDDING_DIMENSIONS)
        self.blocks = nn.Sequential(*[TransformerBlock() for _ in range(NUM_TRANSFORMER_BLOCKS)])
        self.final_layernorm = LayerNorm()
        self.output_head = nn.Linear(EMBEDDING_DIMENSIONS, VOCAB_SIZE, bias=False)
        if weight_tying:
            self.output_head.weight = self.embeddings.weight

    def forward(self, x):
        embedded_windows = self.embeddings(x)
        positions = torch.arange(x.shape[1], device=x.device) #represents the given window length
        embedded_positions = self.pos_embeddings(positions)
        embeddings = embedded_windows + embedded_positions
        for block in self.blocks:
            embeddings = block(embeddings)
        embeddings = self.final_layernorm(embeddings)
        logits = self.output_head(embeddings)
        return logits

class LayerNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(EMBEDDING_DIMENSIONS))
        self.shift = nn.Parameter(torch.zeros(EMBEDDING_DIMENSIONS))
        self.eps = 1e-5

    def forward(self, x):
        normalized = x - x.mean(dim=-1, keepdim=True)
        variance = normalized.var(dim=-1, keepdim=True, unbiased=False)
        normalized = normalized / (torch.sqrt(variance + self.eps))
        return self.scale * normalized + self.shift

class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.expanding_linear = nn.Linear(EMBEDDING_DIMENSIONS, EMBEDDING_DIMENSIONS*4)
        self.gelu = nn.GELU(approximate="tanh")
        self.contracting_linear = nn.Linear(EMBEDDING_DIMENSIONS*4, EMBEDDING_DIMENSIONS)

    def forward(self, x):
        expanded = self.expanding_linear(x)
        gelued = self.gelu(expanded)
        contracted = self.contracting_linear(gelued)
        return contracted

class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.query_generator = nn.Linear(EMBEDDING_DIMENSIONS, EMBEDDING_DIMENSIONS, bias=False)
        self.key_generator = nn.Linear(EMBEDDING_DIMENSIONS, EMBEDDING_DIMENSIONS, bias=False)
        self.value_generator = nn.Linear(EMBEDDING_DIMENSIONS, EMBEDDING_DIMENSIONS, bias=False)
        self.output_projection = nn.Linear(EMBEDDING_DIMENSIONS, EMBEDDING_DIMENSIONS, bias=True)

    def forward(self, x):
        batch_size = x.shape[0]
        token_count = x.shape[1]
        head_size = EMBEDDING_DIMENSIONS // NUM_ATTENTION_HEADS

        def split_into_heads(tensor):
            return tensor.view(batch_size, token_count, NUM_ATTENTION_HEADS, head_size).transpose(1,2)

        query = split_into_heads(self.query_generator(x))
        key = split_into_heads(self.key_generator(x))
        value = split_into_heads(self.value_generator(x))


        weights = query @ key.transpose(2, 3)
        weights = weights / head_size ** 0.5
        mask = torch.triu(torch.ones(token_count, token_count, device=x.device), diagonal=1).bool()
        weights = weights.masked_fill(mask, -torch.inf)
        weights = torch.softmax(weights, dim=-1)

        attention = (weights @ value).transpose(1, 2).reshape(batch_size, token_count, EMBEDDING_DIMENSIONS)
        return self.output_projection(attention)

class TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.pre_attention_normalizer = LayerNorm()
        self.attention = Attention()
        self.pre_ffn_normalizer = LayerNorm()
        self.ffn = FeedForward()

    def forward(self, x):
        pre_attention_normalized = self.pre_attention_normalizer(x)
        attention_applied = x + self.attention(pre_attention_normalized)
        pre_ffn_normalized = self.pre_ffn_normalizer(attention_applied)
        ffn_applied = attention_applied + self.ffn(pre_ffn_normalized)
        return ffn_applied







def tokenize_with_cache(tokenizer, text, cache_dir):
    tokenizer_hash = hashlib.sha256(tokenizer.to_str().encode("utf-8")).hexdigest()[:8]
    joined_hash = tokenizer_hash + hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
    cache_path = os.path.join(cache_dir, joined_hash+".pt")
    if os.path.exists(cache_path):
        print("Cache hit for tokenization.")
        return torch.load(cache_path)
    print("Starting tokenization...")
    text_tokens = torch.tensor(tokenizer.encode(text).ids)
    print("Tokenization done.")
    os.makedirs(cache_dir, exist_ok=True)
    torch.save(text_tokens, cache_path + ".tmp")
    os.replace(cache_path + ".tmp", cache_path)
    return text_tokens

        
def learning_rate(step, total):
        warmup = total * WARMUP_FRAC
        if step < warmup:
            percent = step/warmup
            return START_LEARNING_RATE + percent*(MAX_LEARNING_RATE-START_LEARNING_RATE)
        else:
            percent = (step-warmup) / (total-warmup)
            mult = (1+math.cos(math.pi * percent))/2
            return MIN_LEARNING_RATE + (MAX_LEARNING_RATE - MIN_LEARNING_RATE) * mult


def train_tokenizer(model_path, tokenizer_implementation, corpus_path):
    if tokenizer_implementation != "lib":
        raise NotImplementedError #TODO

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)

    trainer = trainers.BpeTrainer(vocab_size=VOCAB_SIZE, special_tokens=["<|endoftext|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet())

    corpus = open(corpus_path, encoding="utf-8").read()
    corpus = corpus.split("\n<|endoftext|>\n")

    tokenizer.train_from_iterator(corpus, trainer=trainer)

    os.makedirs(model_path, exist_ok=True)
    tokenizer.save(os.path.join(model_path, "tokenizer.json"))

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

def break_into_windows(tokens):
    base_windows, offset_windows = [], []
    
    for i in range(0, len(tokens), WINDOW_LENGTH):
        if (i + WINDOW_LENGTH + 1 > len(tokens)):
            break
        base_windows.append(tokens[i:i+WINDOW_LENGTH])
        offset_windows.append(tokens[i+1:i+WINDOW_LENGTH+1])

    order = torch.randperm(len(base_windows))

    base_windows = [base_windows[i] for i in order]
    offset_windows = [offset_windows[i] for i in order]
    return base_windows, offset_windows

def break_into_batches(tokens):
    base_windows, offset_windows = break_into_windows(tokens)

    base_batches = [torch.stack(base_windows[i*BATCH_SIZE:(i+1)*BATCH_SIZE]) for i in range(len(base_windows)//BATCH_SIZE)]
    offset_batches = [torch.stack(offset_windows[i*BATCH_SIZE:(i+1)*BATCH_SIZE]) for i in range(len(offset_windows)//BATCH_SIZE)]
    return base_batches, offset_batches

def calculate_validation_loss(model, base_batches, target_batches, device):
    loss_sum = 0
    for i in range(len(base_batches)):
        with torch.no_grad():
            loss_sum += calculate_loss_on_batch(model, base_batches[i], target_batches[i], device, True).item()
    return loss_sum / len(base_batches)


def train_model(model_path, corpus_path, validation_path, cache_dir, weight_tying):
    torch.manual_seed(RANDOM_SEED)
    device = "mps"
    if not torch.backends.mps.is_available():
        device = "cpu"
    
    tokenizer_path = os.path.join(model_path, "tokenizer.json")
    if not os.path.exists(tokenizer_path):
        raise FileNotFoundError("run train_tokenizer first")    

    tokenizer = Tokenizer.from_file(tokenizer_path)

    corpus = open(corpus_path, encoding="utf-8").read()
    corpus_tokens = tokenize_with_cache(tokenizer, corpus, cache_dir)

    base_batches, offset_batches = break_into_batches(corpus_tokens)
 
    validation = open(validation_path, encoding="utf-8").read()
    validation_tokens = tokenize_with_cache(tokenizer, validation, cache_dir)

    validation_base_batches, validation_offset_batches = break_into_batches(validation_tokens)
    
    model = Model(weight_tying)
    model = model.to(device)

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

    optimizer = torch.optim.AdamW([
        {"params": decay_on, "weight_decay": WEIGHT_DECAY},
        {"params": decay_off, "weight_decay": 0.0},
    ])


    print("initial validation loss:", calculate_validation_loss(model, validation_base_batches, validation_offset_batches, device))


    for i in range(len(base_batches)):
        model.train()
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(i, len(base_batches))
        
        base_batch = base_batches[i].to(device)
        offset_batch = offset_batches[i].to(device)
        loss = calculate_loss_on_batch(model, base_batch, offset_batch, device, False)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), OPTIMIZER_CLIP)
        optimizer.step()
        print(f"\rtraining is at {(i+1)/len(base_batches)*100:.2f}% ({i+1}/{len(base_batches)}). loss is at {loss.item():.4f}", end="", flush=True)
        if (i + 1) % (len(base_batches) // 10) == 0 or i+1 == len(base_batches):
            val_loss = calculate_validation_loss(model, validation_base_batches, validation_offset_batches, device)
            print(f"\rtraining is at {(i+1)/len(base_batches)*100:.2f}% ({i+1}/{len(base_batches)}). loss is at {loss.item():.4f}, validation loss is at {val_loss:.4f}\033[K")



    
    



    

def generate(model_path):
    print("generate:", model_path)
    


def main():
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument("--mode", default="generate", choices=["generate", "train_model", "train_tokenizer"])
    arg_parser.add_argument("--model_path", default="./model")
    arg_parser.add_argument("--tokenizer_implementation", default="lib", choices=["lib", "lib_join_words", "hand_implemented"])
    arg_parser.add_argument("--corpus_path", default="./corpus/train.txt")
    arg_parser.add_argument("--validation_path", default="./corpus/val.txt")
    arg_parser.add_argument("--cache_dir", default="./cache")
    arg_parser.add_argument("--weight_tying", action="store_true")

    args = arg_parser.parse_args()

    mode = args.mode
    model_path = args.model_path
    tokenizer_implementation = args.tokenizer_implementation
    corpus_path = args.corpus_path
    cache_dir = args.cache_dir
    weight_tying = args.weight_tying
    validation_path = args.validation_path

    if mode == "generate":
        generate(model_path)
    elif mode == "train_model":
        train_model(model_path, corpus_path, validation_path, cache_dir, weight_tying)
    elif mode == "train_tokenizer":
        train_tokenizer(model_path, tokenizer_implementation, corpus_path)


if __name__ == "__main__":
    main()


"""
=========================== PSEUDOCÓDIGO AINDA NÃO CONVERTIDO ===========================
A cada passo, tire uma peça daqui de dentro e deixe-a rodável acima deste bloco.

# Estrutura do GPT-2 (refatoração)
#
# Organizado por peça. O conteúdo é o mesmo de antes: nenhum erro foi corrigido.
# Cópia da versão anterior: ESTRUTURA_antes_de_organizar.txt
#
# ============================================================================
# MAPA: cada função em uma linha
# ============================================================================
#
# 1. TOKENIZADOR (texto <-> lista de tokens)
#    tokenize_existente(n)               usa o BPE da biblioteca
#    tokenize_bpb_sem_juntar(n)          BPE do zero, junta só dentro da palavra
#    tokenize_bpb_juntando_palavras(n)   BPE do zero, junta também entre palavras
#    break_into_tokens(texto, ...)       aplica os merges num texto -> lista de tokens
#    token_to_token_id(token)            token -> id               (A FAZER)
#
# 2. MODELO (lista de tokens -> previsão do próximo)
#    layer_norm(vetor)                   média 0, desvio 1
#    process_embedding(embedding)        um bloco Transformer: norm, atenção, norm, ffn
#    predict_next_token(modelo, texto)   texto -> próximo token
#
# 3. TREINO
#    treinar(...)                        o laço de treino           (EM ANDAMENTO)
#
# 4. GERAÇÃO
#    gerar(...)                          texto inicial -> texto com n tokens
#
# 5. MAIN
#    main()                              lê os argumentos e chama treinar ou gerar
#
# Funções usadas mas ainda não descritas:
#    atencao, ffn, find_closest_token, carregar, get_corpus,
#    save_tokenization, tokenize, token_id_to_text, media, desvio_padrao


# ============================================================================
# 1. TOKENIZADOR
# ============================================================================

def tokenize_existente(n):
    (chama a funçao da biblioteca)

def tokenize_bpb_sem_juntar(n):
    corpus = get_corpus()
    vocab = # 256 bytes
    merges = []
    while len(vocab) < n:
        broken = break_into_tokens(corpus, vocab, merges)
        pair_freq = dict()
        for i in range(len(broken)-1):
            pair = (broken[i], broken[i+1])
            pair_freq[pair]+=1
        most_frequent = max(pair_freq)
        vocab.append(most_frequent[0] + most_frequent[1]) #string concat
        merges.append(most_frequent)
    save_tokenization()

def tokenize_bpb_juntando_palavras(n):
    corpus = get_corpus()
    vocab = # 256 bytes
    merges = []
    while len(vocab) < n:
        broken = break_into_tokens(corpus, vocab, merges, True)
        pair_freq = dict()
        for i in range(len(broken)-1):
            pair = (broken[i], broken[i+1])
            pair_freq[pair]+=1
        most_frequent = max(pair_freq)
        vocab.append(most_frequent[0] + most_frequent[1]) #string concat
        merges.append(most_frequent)
    save_tokenization()

def break_into_tokens(texto, vocab, merges, junta_palavras_separadas = False): #recebe texto, retorna lista de tokens
    tokens = texto.split #separa caractere por caractere, vira uma lista de caracteres
    for merge in merges:
        novo_tokens = []
        i = 0
        while i < len(tokens)-1:
            starts_with_space = (tokens[i][0] == ' ')
            if (starts_with_space and not junta_palavras_separadas):
                novo_tokens.append(tokens[i])
                i+=1
                continue
            if tokens[i] == merge[0] and tokens[i+1] == merge[1]:
                novo_tokens.append(tokens[i] + tokens[i+1]) #string concat
                i+=2
            else:
                novo_tokens.append(tokens[i])
                i+=1
        tokens = novo_tokens

def token_to_token_id(token): #recebe token, retorna id dele
    # A FAZER


# ============================================================================
# 2. MODELO
# ============================================================================

def layer_norm(vetor):
    vetor = vetor - media(vetor)
    vetor = vetor / (desvio_padrao(vetor) + eps)
    return vetor

def process_embedding(embedding):
    normalizado1 = layer_norm(embedding) #layer norm
    embedding += atencao(normalizado1, anteriores) #atencao, sum
    normalizado2 = layer_norm(embedding) #layer norm
    embedding += ffn(normalizado2)#ffn, sum
    return embedding

def predict_next_token(modelo, texto):
    texto_tokenizado = break_into_tokens(texto, modelo.vocab, modelo.merges)
    for (i in range(len(texto_inicial))):
        embedding = modelo.embeddings[texto_tokenizado[i]] + modelo.pos_embeddings[i]
        final_embeds[i] = process_embedding(embedding)
    return final_embeds[i]

def find_closest_token(modelo, embedding):
    return closest(embedding, modelo.embeddings)

def get_logits(modelo, embedding):
    return [produto_escalar(embedding, token_embed) for token_embed in model.embeddings]

def get_probabilidades(modelo, logits):
    soma = sum([e**logit for logit in logits])
    return [e**logit/soma for logit in logits]

# ============================================================================
# 3. TREINO
# ============================================================================

def treinar(model_path):
    tokenization = #isso vai guardar qual implementaçao de tokenizer usar, o default eh o da biblioteca.
    vocab = tokenize_corpus(16000)
    corpus_tokens = break_into_tokens(corpus, vocab, merges)
    modelo = Modelo()

    janela_length = 256
    janelas_simultaneas = 64

    for training_step in range(training_steps_amount):
        # sorteia o começo das 64 janelas deste passo
        janelas_start = []
        for i in range(64):
            start = random(0, len(corpus_tokens)-janela_length)
            janelas_start.append(start)

        for janela_start em janelas_start: #isso aqui em paralelo via gpu
            texto = corpus[janela_start:janela_start + janela_length]
            real_next_token = corpus[janela_start+janela_length]
            embedding = predict_next_token(modelo, texto)
            logits = get_logits(modelo, embedding)
            probabilidades = get_probabilidades(modelo, logits)
            prob_certo = probabilidades[real_next_token]
            loss = -log(prob_certo)
            loss.backward()
            otimizador.step()
            otimizador.zero_grad()

    save_modelo()

# ============================================================================
# 4. GERAÇÃO
# ============================================================================

def gerar(model_path):
    modelo = carregar(model_path) #carrega pesos e tokenizacao
    n = #essa var vai guardar quantos tokens o texto final vai ter, no maximo, contando o texto inicial. default: 50
    texto_inicial = #essa var guarda o texto inicial. default: vazio

    texto_tokenizado = tokenize(texto_inicial) #pega o texto, retorna ele transformado em uma lista dos IDs dos tokens dele, começando com o token <|endoftext|>

    tokens_atuais = texto_tokenizado
    final_embeds = []
    for (i in range(len(texto_inicial))):
        embedding = embeddings[texto_tokenizado[i]] + pos_embeddings[i]
        final_embeds[i] = process_embedding(embedding)

    for i in range(len(texto_inicial-1), n):
        next_token = find_closest_token(final_embeds[i])
        tokens_atuais.append(next_token)
        embedding = embeddings[next_token] + pos_embeddings(i+1)
        final_embeds.append(embedding)

    output = map(tokens_atuais, token_id_to_text) #transforma os tokens ids em texto
    print(output)


# ============================================================================
# 5. MAIN
# ============================================================================
"""
