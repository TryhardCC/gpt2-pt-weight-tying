# Todas as constantes do projeto num lugar só.

# Tokenizador e dados
VOCAB_SIZE = 16000
WINDOW_LENGTH = 256          # tokens por janela (o contexto do modelo)
BATCH_SIZE = 64              # janelas por passo de treino
RANDOM_SEED = 123

# Modelo
EMBEDDING_DIMENSIONS = 256
NUM_ATTENTION_HEADS = 4
NUM_TRANSFORMER_BLOCKS = 4

# Treino (Apêndice D)
START_LEARNING_RATE = 1e-4
MAX_LEARNING_RATE = 1e-3
MIN_LEARNING_RATE = 1e-5
WARMUP_FRAC = 0.1
OPTIMIZER_CLIP = 1.0
WEIGHT_DECAY = 0.1
