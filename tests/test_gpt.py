"""Testes rápidos (CPU, poucos segundos): rodar com `python -m pytest -v`.

Os testes que usam texto real procuram o corpus em ./corpus (ou na variável CORPUS_DIR)
e são pulados se não o acharem. O tokenizador é o próprio, em tokenizer/ufcg16k.
"""

import csv
import math
import os

import pytest
import torch
import yaml

import train
from dados import GPTDatasetTokens, TokenizadorUFCG, tokenizar_texto
from model import GPTModel, contar_parametros

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS = os.environ.get("CORPUS_DIR", os.path.join(RAIZ, "corpus"))
TOKENIZADOR = os.path.join(RAIZ, "tokenizer", "ufcg16k", "tokenizer.json")
SEP = "\n<|endoftext|>\n"

with open(os.path.join(RAIZ, "configs", "vanilla.yaml"), encoding="utf-8") as f:
    CFG_VANILLA = yaml.safe_load(f)

precisa_corpus = pytest.mark.skipif(not os.path.exists(os.path.join(CORPUS, "val.txt")),
                                    reason="corpus não encontrado")


def modelo_pequeno(**mudancas):
    cfg = dict(CFG_VANILLA["modelo"], n_layers=2, emb_dim=64, n_heads=4, context_length=32)
    cfg.update(mudancas)
    torch.manual_seed(123)
    return GPTModel(cfg), cfg


def test_formato_da_saida():
    model, cfg = modelo_pequeno()
    x = torch.randint(0, cfg["vocab_size"], (2, 10))
    assert model(x).shape == (2, 10, cfg["vocab_size"])  # (lote, tokens, vocabulário)


def test_mascara_e_triangular():
    model, _ = modelo_pequeno(context_length=4)
    mascara = model.trf_blocks[0].att.mask
    esperada = torch.tensor([[0, 1, 1, 1], [0, 0, 1, 1], [0, 0, 0, 1], [0, 0, 0, 0]], dtype=mascara.dtype)
    assert torch.equal(mascara, esperada)


def test_mascara_causal_posicao_t_nao_ve_t_mais_1():
    """Trocar o token da posição t+1 não pode mudar nenhuma saída das posições 0..t."""
    model, cfg = modelo_pequeno()
    model.eval()  # sem dropout, para a comparação ser exata
    x = torch.randint(0, cfg["vocab_size"], (1, 12))
    for t in range(11):
        x2 = x.clone()
        x2[0, t + 1] = (x[0, t + 1] + 1) % cfg["vocab_size"]
        with torch.no_grad():
            a, b = model(x), model(x2)
        assert torch.allclose(a[0, :t + 1], b[0, :t + 1], atol=1e-6), f"posição {t} viu o futuro"
        assert not torch.allclose(a[0, t + 1], b[0, t + 1]), "a posição t+1 deveria mudar"


def test_contagem_de_parametros_e_weight_tying():
    vanilla = GPTModel(CFG_VANILLA["modelo"])
    amarrado = GPTModel(dict(CFG_VANILLA["modelo"], weight_tying=True))
    n_vanilla, n_amarrado = contar_parametros(vanilla), contar_parametros(amarrado)
    print(f"vanilla: {n_vanilla:,} | weight tying: {n_amarrado:,}")
    assert 11_000_000 < n_vanilla < 12_000_000                      # ~11M do enunciado
    assert n_vanilla - n_amarrado == 16000 * 256                      # some uma matriz vocab x emb
    assert amarrado.out_head.weight is amarrado.tok_emb.weight        # é o MESMO tensor


def test_otimizador_decay_so_nas_lineares():
    model = GPTModel(dict(CFG_VANILLA["modelo"], weight_tying=True))
    opt = train.criar_otimizador(model, 1e-3, 0.1)
    com, sem = opt.param_groups
    assert com["weight_decay"] == 0.1 and sem["weight_decay"] == 0.0
    assert all(p.dim() == 2 for p in com["params"])                  # só matrizes
    assert any(p is model.tok_emb.weight for p in com["params"])     # compartilhada = peso de out_head
    assert any(p is model.pos_emb.weight for p in sem["params"])     # embedding posicional sem decay
    assert len(com["params"]) + len(sem["params"]) == len(list(model.parameters()))


def test_learning_rate_warmup_e_cosseno():
    lr = lambda p: train.lr_no_passo(p, total=100, warmup=10, lr_inicial=1e-4, lr_pico=1e-3, lr_min=1e-5)
    assert lr(0) == pytest.approx(1e-4)
    assert lr(5) == pytest.approx(5.5e-4)          # metade do caminho do warmup
    assert lr(10) == pytest.approx(1e-3)           # pico ao fim do warmup
    assert lr(55) == pytest.approx((1e-3 + 1e-5) / 2)  # metade do cosseno = média de pico e mínimo
    assert lr(100) == pytest.approx(1e-5)
    assert all(lr(p) >= lr(p + 1) for p in range(10, 100))  # só desce depois do warmup


def test_lote_igual_as_janelas_do_livro():
    import numpy as np
    ds = GPTDatasetTokens(np.arange(1000, dtype=np.uint16), max_length=16, stride=16)
    x, y = ds.lote([3, 0, 7])
    for linha, k in enumerate([3, 0, 7]):
        assert torch.equal(x[linha], ds[k][0]) and torch.equal(y[linha], ds[k][1])
    assert torch.equal(x[:, 1:], y[:, :-1])        # o alvo é a entrada deslocada uma posição


@precisa_corpus
def test_loss_inicial_perto_de_ln_vocab():
    tok = TokenizadorUFCG(TOKENIZADOR)
    with open(os.path.join(CORPUS, "val.txt"), encoding="utf-8") as f:
        ids = tokenizar_texto(f.read(200_000), tok)
    x, y = GPTDatasetTokens(ids, 256, 256).lote(range(8))
    torch.manual_seed(123)
    model = GPTModel(CFG_VANILLA["modelo"]).eval()
    with torch.no_grad():
        loss = torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
    print(f"loss inicial {loss:.3f} | ln(16000) = {math.log(16000):.3f}")
    assert abs(loss - math.log(16000)) < 0.3


@pytest.fixture
def mini_experimento(tmp_path):
    """Corpus de ~60 documentos e um modelo minúsculo: uma época dá algumas centenas de passos."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for nome, n_docs in [("train", 60), ("val", 10)]:
        with open(os.path.join(CORPUS, f"{nome}.txt"), encoding="utf-8") as f:
            docs = f.read(3_000_000).split(SEP)[:n_docs]
        (corpus / f"{nome}.txt").write_text(SEP.join(docs), encoding="utf-8")
    cfg = dict(CFG_VANILLA)
    cfg["modelo"] = dict(cfg["modelo"], n_layers=2, emb_dim=64, context_length=32)
    cfg["treino"] = dict(cfg["treino"], batch_size=8, checkpoint_a_cada=50, log_a_cada=10)
    caminho_cfg = tmp_path / "mini.yaml"
    caminho_cfg.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return tmp_path, str(caminho_cfg), str(corpus)


def rodar(pasta, cfg, corpus, sufixo, *extra):
    train.main([cfg, "--corpus_dir", corpus, "--work_dir", str(pasta / f"work_{sufixo}"),
                "--log_dir", str(pasta / f"logs_{sufixo}"), "--device", "cpu", *extra])
    with open(pasta / f"logs_{sufixo}" / "metricas.csv", encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    ck = torch.load(pasta / f"work_{sufixo}" / "checkpoints" / "vanilla" / "ultimo.pt", weights_only=False)
    return linhas, ck


@precisa_corpus
def test_treino_curto_loss_cai_e_retomada_da_o_mesmo_resultado(mini_experimento):
    pasta, cfg, corpus = mini_experimento

    # A: época inteira de uma vez
    linhas_a, ck_a = rodar(pasta, cfg, corpus, "a")
    perdas = [float(l["loss_treino"]) for l in linhas_a if l["loss_treino"]]
    print(f"{ck_a['passo']} passos | loss treino: {perdas[0]:.2f} -> {perdas[-1]:.2f}")
    assert ck_a["passo"] > 100
    assert perdas[-1] < perdas[0] - 1.5             # a loss caiu bem
    assert float(linhas_a[-1]["loss_val"]) < float(linhas_a[0]["loss_val"]) - 1.0
    assert sum(1 for l in linhas_a if l["loss_val"]) == 11   # passo 0 + 10 avaliações
    assert (pasta / "logs_a" / "resumo.json").exists() and (pasta / "logs_a" / "amostras.txt").exists()

    # B: "cai" no passo 120 (último checkpoint no 100) e depois roda de novo o mesmo comando
    rodar(pasta, cfg, corpus, "b", "--parar_no_passo", "120")
    linhas_b, ck_b = rodar(pasta, cfg, corpus, "b")

    # Os pesos finais e as métricas têm que ser idênticos aos do treino sem interrupção
    for nome, tensor in ck_a["model"].items():
        assert torch.equal(tensor, ck_b["model"][nome]), nome
    colunas = ["passo", "tokens_vistos", "lr", "loss_treino", "loss_val"]
    assert [[l[c] for c in colunas] for l in linhas_a] == [[l[c] for c in colunas] for l in linhas_b]
