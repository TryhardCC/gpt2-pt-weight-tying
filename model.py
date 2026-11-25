"""GPT-2 dos capítulos 3 e 4 do livro "Build a Large Language Model (From Scratch)" (Raschka).

Reescrito aqui (em vez de importar de `llms_from_scratch`) para que cada linha
esteja no repositório e possa ser explicada. A única adição ao livro é a flag
`weight_tying` na configuração.

Formatos usados nos comentários:
    b = tamanho do lote (batch), T = número de tokens da sequência,
    d = dimensão do embedding (emb_dim), h = número de cabeças.
"""

import torch
import torch.nn as nn


class MultiHeadAttention(nn.Module):
    """Atenção causal com várias cabeças (cap. 3, seção 3.6.2 do livro)."""

    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out precisa ser divisível por num_heads"
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads  # cada cabeça trabalha com um pedaço do vetor

        # Três projeções lineares: query (o que procuro), key (o que ofereço), value (o que passo adiante)
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)  # junta as saídas das cabeças
        self.dropout = nn.Dropout(dropout)

        # Máscara causal: 1 acima da diagonal principal = posições do FUTURO.
        # Linha t, coluna s: o token t não pode olhar o token s se s > t.
        # Exemplo com 4 tokens:
        #   [[0, 1, 1, 1],
        #    [0, 0, 1, 1],
        #    [0, 0, 0, 1],
        #    [0, 0, 0, 0]]
        # register_buffer: vai junto para a GPU com .to(device), mas não é treinado.
        self.register_buffer("mask", torch.triu(torch.ones(context_length, context_length), diagonal=1))

    def forward(self, x):
        b, num_tokens, d_in = x.shape

        keys = self.W_key(x)       # (b, T, d_out)
        queries = self.W_query(x)  # (b, T, d_out)
        values = self.W_value(x)   # (b, T, d_out)

        # Separa o último eixo em (cabeças, dimensão da cabeça): (b, T, h, head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

        # Põe as cabeças antes dos tokens: (b, h, T, head_dim), para cada cabeça fazer sua conta
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        # Pontuação de atenção: produto escalar de cada query com cada key -> (b, h, T, T)
        attn_scores = queries @ keys.transpose(2, 3)

        # Aplica a máscara causal: posições do futuro recebem -inf, que vira 0 no softmax
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        # Divide por sqrt(head_dim) para o softmax não saturar, e normaliza cada linha para somar 1
        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Média ponderada dos values: (b, h, T, head_dim) -> volta para (b, T, h, head_dim)
        context_vec = (attn_weights @ values).transpose(1, 2)

        # Junta as cabeças de novo num vetor só: (b, T, d_out)
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        return self.out_proj(context_vec)


class LayerNorm(nn.Module):
    """Normaliza cada vetor para média 0 e variância 1, depois reescala (cap. 4, seção 4.2)."""

    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5  # evita divisão por zero
        self.scale = nn.Parameter(torch.ones(emb_dim))   # ganho aprendido
        self.shift = nn.Parameter(torch.zeros(emb_dim))  # deslocamento aprendido

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


class GELU(nn.Module):
    """Ativação GELU na aproximação com tanh usada no GPT-2 (cap. 4, seção 4.3)."""

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) * (x + 0.044715 * torch.pow(x, 3))
        ))


class FeedForward(nn.Module):
    """Rede de duas camadas aplicada a cada token separadamente: d -> 4d -> d."""

    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )

    def forward(self, x):
        return self.layers(x)


class TransformerBlock(nn.Module):
    """Um bloco do GPT: atenção + feed-forward, cada um com LayerNorm antes e atalho (cap. 4, seção 4.5)."""

    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"],
        )
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        # Atalho (shortcut/residual): soma a entrada à saída, o que ajuda o gradiente a fluir
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut
        return x


class GPTModel(nn.Module):
    """O modelo completo: embeddings -> n_layers blocos -> LayerNorm final -> cabeça de saída."""

    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])        # id do token -> vetor
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])    # posição -> vetor (aprendido)
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.Sequential(*[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])

        self.final_norm = LayerNorm(cfg["emb_dim"])
        # Cabeça de saída: vetor de dimensão d -> uma pontuação (logit) por token do vocabulário
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

        # Weight tying (Press & Wolf, 2017): a cabeça de saída passa a usar a MESMA matriz do
        # embedding de entrada. As duas têm formato (vocab_size, emb_dim), então basta apontar
        # para o mesmo Parameter. Economiza vocab_size * emb_dim = 16000 * 256 ≈ 4,1M parâmetros.
        if cfg.get("weight_tying", False):
            self.out_head.weight = self.tok_emb.weight

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)                                         # (b, T, d)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))    # (T, d)
        x = tok_embeds + pos_embeds   # soma com broadcast no eixo do lote
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)     # (b, T, vocab_size)
        return logits


def contar_parametros(model):
    """Parâmetros totais. model.parameters() não repete um Parameter compartilhado,
    então com weight tying a matriz do embedding é contada uma vez só."""
    return sum(p.numel() for p in model.parameters())


def generate_text_simple(model, idx, max_new_tokens, context_size):
    """Geração gulosa do livro (cap. 4, seção 4.7): sempre escolhe o token mais provável.
    Temperatura, top-k e top-p ficam para a tarefa de decodificação."""
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]          # corta para caber no contexto
        with torch.no_grad():
            logits = model(idx_cond)
        logits = logits[:, -1, :]                  # só interessa a previsão da última posição
        idx_next = torch.argmax(logits, dim=-1, keepdim=True)
        idx = torch.cat((idx, idx_next), dim=1)
    return idx
