"""Desenha as curvas de loss (treino e validação) e a learning rate a partir de um ou mais CSVs.

Uso:
    python plot_curvas.py logs/vanilla/metricas.csv
    python plot_curvas.py logs/vanilla/metricas.csv logs/weight_tying/metricas.csv --saida figuras/comparacao.png

Com um CSV, a figura é salva ao lado dele (curvas.png). Com vários, use --saida.
O eixo x é tokens vistos (em milhões), que é o que o orçamento da atividade fixa.
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")  # gera o arquivo sem precisar de janela
import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csvs", nargs="+")
    parser.add_argument("--saida", default=None)
    args = parser.parse_args()

    fig, (ax_loss, ax_lr) = plt.subplots(2, 1, figsize=(8, 7), sharex=True,
                                         gridspec_kw={"height_ratios": [3, 1]})
    cores = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for i, caminho in enumerate(args.csvs):
        df = pd.read_csv(caminho)
        nome = os.path.basename(os.path.dirname(os.path.abspath(caminho)))
        milhoes = df["tokens_vistos"] / 1e6
        treino = df.dropna(subset=["loss_treino"])
        val = df.dropna(subset=["loss_val"])
        cor = cores[i % len(cores)]
        ax_loss.plot(treino["tokens_vistos"] / 1e6, treino["loss_treino"], color=cor, alpha=0.5,
                     linewidth=1, label=f"{nome}: treino")
        ax_loss.plot(val["tokens_vistos"] / 1e6, val["loss_val"], color=cor, marker="o",
                     linewidth=2, label=f"{nome}: validação")
        ax_lr.plot(milhoes[df["lr"].notna()], df["lr"].dropna(), color=cor)
        ultima = val.iloc[-1]
        print(f"{nome}: loss val final {ultima['loss_val']:.4f} | perplexidade {ultima['perplexidade_val']:.1f}")

    ax_loss.set_ylabel("loss (entropia cruzada, nats)")
    ax_loss.set_title("Curvas de treino")
    ax_loss.grid(alpha=0.3)
    ax_loss.legend()
    ax_lr.set_ylabel("learning rate")
    ax_lr.set_xlabel("tokens vistos (milhões)")
    ax_lr.grid(alpha=0.3)
    fig.tight_layout()

    saida = args.saida or os.path.join(os.path.dirname(args.csvs[0]), "curvas.png")
    os.makedirs(os.path.dirname(os.path.abspath(saida)), exist_ok=True)
    fig.savefig(saida, dpi=150)
    print("Figura salva em", saida)


if __name__ == "__main__":
    main()
