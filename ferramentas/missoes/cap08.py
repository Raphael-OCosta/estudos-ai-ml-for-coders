TITULO = "Gerar texto: prever a próxima palavra"
MISSAO = (
    "O Rango quer sugerir o próximo passo enquanto o restaurante digita a receita. A ideia do capítulo 8 é que "
    "gerar texto é **classificar a próxima palavra**, repetidamente. Você vai:\n"
    "- transformar cada linha em vários pares (começo da frase → próxima palavra);\n"
    "- treinar uma LSTM;\n"
    "- gerar texto controlando a **temperatura**, entre a escolha segura e a criativa."
)
ENTREGA = "o módulo `PKG/gerador.py` (pares de n-gramas, amostragem com temperatura e geração) e receitas geradas pela rede."
LEITURA = [("Chapter 8. Using TensorFlow to Create Text", 171)]

PASSOS = [
    ("texto",
     "## Ideia em 30 segundos\n"
     "Da linha \"misture a farinha com o ovo\" saem os pares:\n"
     "- `misture → a`;\n"
     "- `misture a → farinha`;\n"
     "- `misture a farinha → com`;\n"
     "- e assim por diante.\n\n"
     "A saída é uma softmax do tamanho do vocabulário. Na geração, a **temperatura** divide os logits: abaixo de 1 "
     "fica conservadora, acima de 1 fica variada (e erra mais)."),

    ("arquivo",
     "**O gerador.** Crie `gerador.py` com:\n"
     "- `pares(seqs, comprimento)`: recebe as listas de índices de cada linha (sem zeros) e devolve `X` (prefixos "
     "preenchidos com zeros **à esquerda** até `comprimento`) e `y` (a próxima palavra);\n"
     "- `amostrar(probs, temperatura, r)`: reescala `log(probs) / temperatura`, normaliza e sorteia;\n"
     "- `gerar(modelo, vet, inicio, n_palavras, temperatura=1.0, semente=0)`: completa a frase.",
     "gerador.py",
     r'''"""Geração de texto palavra a palavra."""
import numpy as np


def pares(seqs, comprimento):
    X, y = [], []
    for s in seqs:
        for i in range(1, len(s)):
            prefixo = s[max(0, i - comprimento):i]
            X.append([0] * (comprimento - len(prefixo)) + list(prefixo))
            y.append(s[i])
    return np.array(X), np.array(y)


def amostrar(probs, temperatura, r):
    logits = np.log(np.asarray(probs, float) + 1e-9) / temperatura
    p = np.exp(logits - logits.max())
    return int(r.choice(len(p), p=p / p.sum()))


def gerar(modelo, vet, inicio, n_palavras, temperatura=1.0, semente=0):
    r = np.random.default_rng(semente)
    voc = vet.get_vocabulary()
    comprimento = modelo.input_shape[1]
    frase = inicio.split()
    for _ in range(n_palavras):
        ids = [i for i in vet([" ".join(frase)]).numpy()[0] if i][-comprimento:]
        x = np.array([[0] * (comprimento - len(ids)) + ids])
        frase.append(voc[amostrar(modelo.predict(x, verbose=0)[0], temperatura, r)])
    return " ".join(frase)'''),

    ("tarefa",
     "**Montar os pares.** Carregue `receitas()`, adapte um `TextVectorization` sem limite de comprimento (use "
     "`output_sequence_length=None`) e transforme cada linha em índices sem zeros. Monte os pares com "
     "`comprimento=8` e mostre 3 pares traduzidos de volta para palavras.",
     r'''from PKG.base import semente, curvas, keras, tf
from PKG.gerador import pares, amostrar, gerar
linhas = receitas()
vet = keras.layers.TextVectorization(); vet.adapt(np.array(linhas)); voc = vet.get_vocabulary()
seqs = [[i for i in vet([l]).numpy()[0] if i] for l in linhas]
X, y = pares(seqs, 8); print(X.shape, y.shape, "| vocabulário", len(voc))
for i in range(3):
    print(" ".join(voc[j] for j in X[i] if j), "->", voc[y[i]])'''),

    ("tarefa",
     "**Treinar a LSTM.** Modelo: `Embedding(vocab, 32)`, `Bidirectional(LSTM(64))` e `Dense(vocab, softmax)`. "
     "Treine 25 épocas (lote 128) e desenhe a curva de acerto. Qual seria o acerto de chutar sempre a palavra mais "
     "comum?",
     r'''semente(0)
lm = keras.Sequential([keras.Input((8,)), keras.layers.Embedding(len(voc), 32), keras.layers.Bidirectional(keras.layers.LSTM(64)), keras.layers.Dense(len(voc), activation="softmax")])
lm.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
h = lm.fit(X, y, epochs=25, batch_size=128, verbose=0)
print("acerto final:", round(h.history["accuracy"][-1], 3), "| chutar a mais comum:", round(np.bincount(y).max() / len(y), 3))
curvas(h, "accuracy")'''),

    ("tarefa",
     "**Gerar com temperaturas.** Complete \"misture a\" com 6 palavras nas temperaturas 0,2, 1,0 e 2,0 (duas "
     "sementes cada). Qual temperatura respeita a gramática das receitas? Qual inventa combinações novas?",
     r'''for temp in [.2, 1.0, 2.0]:
    for s in [0, 1]:
        print(f"T={temp}: {gerar(lm, vet, 'misture a', 6, temp, s)}")'''),
]
