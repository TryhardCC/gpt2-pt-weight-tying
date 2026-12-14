import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__)) #lets us import modelo, treino etc. like gpt.py does

from config import BATCH_SIZE, EMBEDDING_DIMENSIONS, VOCAB_SIZE, WINDOW_LENGTH
from dataset import break_into_batches
from modelo import Model
from treino import (calculate_loss_on_batch, create_optimizer, learning_rate, load_backup,
                    save_backup, training_step)


def random_batch(batch_size, length):
    base = torch.randint(0, VOCAB_SIZE, (batch_size, length))
    target = torch.randint(0, VOCAB_SIZE, (batch_size, length))
    return base, target


def test_output_shape():
    torch.manual_seed(123)
    model = Model(False)
    x, _ = random_batch(2, 10)
    assert model(x).shape == (2, 10, VOCAB_SIZE) #(batch, tokens, vocab)


def test_causal_mask():
    torch.manual_seed(123)
    model = Model(False)
    model.eval()
    x, _ = random_batch(1, 10)
    changed_x = x.clone()
    changed_x[0, -1] = (x[0, -1] + 1) % VOCAB_SIZE #only the last token changes

    with torch.no_grad():
        before = model(x)
        after = model(changed_x)

    assert torch.allclose(before[0, :-1], after[0, :-1], atol=1e-6) #past didnt see the change
    assert not torch.allclose(before[0, -1], after[0, -1]) #last position did


def test_param_count_and_weight_tying():
    vanilla = Model(False)
    tied = Model(True)
    vanilla_count = sum(p.numel() for p in vanilla.parameters())
    tied_count = sum(p.numel() for p in tied.parameters())

    assert vanilla_count == 11_414_016
    assert tied_count == 7_318_016
    assert vanilla_count - tied_count == VOCAB_SIZE * EMBEDDING_DIMENSIONS #one vocab x emb matrix less
    assert tied.output_head.weight is tied.embeddings.weight #same tensor, not just same values


def test_optimizer_decay_only_on_linear_weights():
    for weight_tying in [False, True]:
        model = Model(weight_tying)
        decay_on, decay_off = create_optimizer(model).param_groups

        assert decay_on["weight_decay"] == 0.1 and decay_off["weight_decay"] == 0.0
        assert all(p.dim() == 2 for p in decay_on["params"]) #only matrices
        assert any(p is model.pos_embeddings.weight for p in decay_off["params"])
        assert len(decay_on["params"]) + len(decay_off["params"]) == len(list(model.parameters()))


def test_learning_rate_warmup_and_cosine():
    total = 100
    assert learning_rate(0, total) == pytest.approx(1e-4)
    assert learning_rate(5, total) == pytest.approx(5.5e-4) #halfway through warmup
    assert learning_rate(10, total) == pytest.approx(1e-3) #peak at the end of warmup
    assert learning_rate(55, total) == pytest.approx((1e-3 + 1e-5) / 2) #halfway through cosine
    assert learning_rate(99, total) == pytest.approx(1e-5, abs=1e-6)
    assert all(learning_rate(s, total) >= learning_rate(s + 1, total) for s in range(10, total - 1)) #only goes down after warmup


def test_batches():
    torch.manual_seed(123)
    tokens = torch.arange(BATCH_SIZE * WINDOW_LENGTH * 3 + 5)
    base_batches, offset_batches = break_into_batches(tokens)

    assert len(base_batches) == 3 #incomplete window and incomplete batch are dropped
    for x, y in zip(base_batches, offset_batches):
        assert x.shape == (BATCH_SIZE, WINDOW_LENGTH)
        assert torch.equal(x[:, 1:], y[:, :-1]) #target is the input shifted by one
        assert torch.equal(x + 1, y) #with arange, shifted means +1
        assert torch.all(x[:, 0] % WINDOW_LENGTH == 0) #windows dont overlap


def test_initial_loss_close_to_ln_vocab():
    for weight_tying in [False, True]:
        torch.manual_seed(123)
        model = Model(weight_tying)
        x, y = random_batch(2, 32)
        with torch.no_grad():
            loss = calculate_loss_on_batch(model, x, y, "cpu", True).item()
        assert abs(loss - math.log(VOCAB_SIZE)) < 0.3 #random guess over 16k tokens


def test_backup_resume_gives_same_result(tmp_path):
    for weight_tying in [False, True]:
        torch.manual_seed(123)
        model = Model(weight_tying)
        optimizer = create_optimizer(model)
        x, y = random_batch(2, 16)
        for step in range(3):
            training_step(model, optimizer, x, y, 1e-3, "cpu")

        save_backup(tmp_path, "test.pt", model, optimizer, 2)
        loaded_model, loaded_optimizer, starting_step = load_backup(os.path.join(tmp_path, "test.pt"), "cpu")

        assert starting_step == 3
        assert loaded_model.weight_tying == weight_tying
        for name, tensor in model.state_dict().items():
            assert torch.equal(tensor, loaded_model.state_dict()[name]), name

        #one more step on both: only matches if the optimizer state came back too
        training_step(model, optimizer, x, y, 1e-3, "cpu")
        training_step(loaded_model, loaded_optimizer, x, y, 1e-3, "cpu")
        for name, tensor in model.state_dict().items():
            assert torch.equal(tensor, loaded_model.state_dict()[name]), name
