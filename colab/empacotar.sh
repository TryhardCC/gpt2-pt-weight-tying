#!/bin/sh
# Gera colab/llm-trabalho.zip com o código e o tokenizador, para arrastar para o "Meu Drive".
# O notebook do Colab descompacta esse zip em MyDrive/llm-trabalho a cada execução
# (sobrescreve o código, mas não mexe em logs/). Rode de novo sempre que mudar o código.
cd "$(dirname "$0")/.." || exit 1
rm -f colab/llm-trabalho.zip
zip -q colab/llm-trabalho.zip model.py dados.py train.py evaluate.py plot_curvas.py \
    requirements.txt configs/*.yaml tokenizer/ufcg16k/tokenizer.json
unzip -l colab/llm-trabalho.zip
