# Medidas extras citadas no relatório: python medidas_extras.py > resultados/medidas_extras.txt
import time, torch
from modelo import Model
from treino import get_device, create_optimizer
from generation import load_model
torch.manual_seed(123)
dev = get_device()
print("== Precisão: fp32 vs bf16 vs fp16 no MPS, lote 64x256, 8 passos de treino (média dos 5 últimos) ==")
x = torch.randint(0, 16000, (64, 256), device=dev); y = torch.randint(0, 16000, (64, 256), device=dev)
for name, dtype in [("fp32", None), ("bf16", torch.bfloat16), ("fp16", torch.float16)]:
    torch.mps.empty_cache()
    m = Model(False).to(dev); opt = create_optimizer(m); times = []
    for k in range(8):
        t = time.time()
        if dtype:
            with torch.autocast("mps", dtype=dtype):
                loss = torch.nn.functional.cross_entropy(m(x).float().flatten(0, 1), y.flatten())
        else:
            loss = torch.nn.functional.cross_entropy(m(x).flatten(0, 1), y.flatten())
        opt.zero_grad(); loss.backward(); opt.step(); loss.item(); times.append(time.time() - t)
    print(f"{name}: {1000 * sum(times[3:]) / 5:.0f} ms/passo, memória alocada pelo driver {torch.mps.driver_allocated_memory() / 2**20:.0f} MB")
    del m, opt
print("\n== Geração gulosa: tokens/s (200 tokens a partir de <|endoftext|>) ==")
for name, path in [("vanilla", "backup/vanilla/backup_20261214-154131.pt"), ("weight_tying", "backup/weight_tying/backup_20261214-155341.pt")]:
    m = load_model(path, dev); toks = [0]
    with torch.no_grad():
        for _ in range(5): m(torch.tensor([toks], device=dev))
        t = time.time()
        for _ in range(200):
            toks.append(torch.argmax(m(torch.tensor([toks[-256:]], device=dev))[0, -1]).item())
        dt = time.time() - t
    print(f"{name}: {200 / dt:.0f} tokens/s")
