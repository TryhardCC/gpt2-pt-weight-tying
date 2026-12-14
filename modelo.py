import torch
import torch.nn as nn

from config import EMBEDDING_DIMENSIONS, NUM_ATTENTION_HEADS, NUM_TRANSFORMER_BLOCKS, VOCAB_SIZE, WINDOW_LENGTH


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


class Model(nn.Module):
    def __init__(self, weight_tying=False):
        super().__init__()
        self.embeddings = nn.Embedding(VOCAB_SIZE, EMBEDDING_DIMENSIONS)
        self.pos_embeddings = nn.Embedding(WINDOW_LENGTH, EMBEDDING_DIMENSIONS)
        torch.nn.init.normal_(self.embeddings.weight, std=0.02) #this fixes weight tying
        torch.nn.init.normal_(self.pos_embeddings.weight, std=0.02)
        self.blocks = nn.Sequential(*[TransformerBlock() for _ in range(NUM_TRANSFORMER_BLOCKS)])
        self.final_layernorm = LayerNorm()
        self.output_head = nn.Linear(EMBEDDING_DIMENSIONS, VOCAB_SIZE, bias=False)
        self.weight_tying = weight_tying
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
