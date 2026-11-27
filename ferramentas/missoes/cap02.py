TITULO = "Visão computacional: uma rede densa lê dígitos"
MISSAO = (
    "O Rango quer ler os números escritos à mão nos bilhetes de pedido. Você vai treinar a primeira rede de visão do "
    "livro, a densa que \"achata\" a imagem, com os 1.797 dígitos 8×8 que já vêm no scikit-learn. No caminho você "
    "vê três coisas:\n"
    "- **normalizar** os pixels muda o treino;\n"
    "- um **callback** para o treino quando a meta é atingida;\n"
    "- a matriz de confusão mostra **quais** dígitos se confundem."
)
ENTREGA = "o módulo `PKG/visao.py` (rede densa, callback de meta e matriz de confusão) e um leitor de dígitos com mais de 95% de acerto."
LEITURA = [("Chapter 2. Introduction to Computer Vision", 45)]

PASSOS = [
    ("texto",
     "## Ideia em 30 segundos\n"
     "A imagem é uma matriz de números. A rede densa:\n"
     "- **achata** a matriz (`Flatten`);\n"
     "- passa por uma camada oculta com `relu`;\n"
     "- termina com uma `Dense(10, softmax)`, que dá a probabilidade de cada dígito.\n\n"
     "A perda `sparse_categorical_crossentropy` aceita o rótulo como número inteiro."),

    ("arquivo",
     "**Módulo de visão.** Crie `visao.py` com:\n"
     "- `densa(forma, classes, ocultos=64)`;\n"
     "- `ParaNaMeta(meta)`: um `keras.callbacks.Callback` que para o treino quando a `accuracy` da época passa da "
     "meta;\n"
     "- `confusao(y, p, classes)`: a matriz como DataFrame.",
     "visao.py",
     r'''"""Redes de visão e utilidades."""
import numpy as np
import pandas as pd
from tensorflow import keras


def densa(forma, classes, ocultos=64):
    return keras.Sequential([keras.Input(forma), keras.layers.Flatten(),
                             keras.layers.Dense(ocultos, activation="relu"),
                             keras.layers.Dense(classes, activation="softmax")])


class ParaNaMeta(keras.callbacks.Callback):
    def __init__(self, meta):
        super().__init__()
        self.meta = meta

    def on_epoch_end(self, epoca, logs=None):
        if logs and logs.get("accuracy", 0) >= self.meta:
            print(f"meta de {self.meta:.0%} atingida na época {epoca + 1}")
            self.model.stop_training = True


def confusao(y, p, classes):
    m = pd.crosstab(pd.Series(np.asarray(y), name="real"), pd.Series(np.asarray(p), name="previsto"))
    return m.reindex(index=range(classes), columns=range(classes), fill_value=0)'''),

    ("tarefa",
     "**Separar e olhar.** Carregue `digitos()` (já em [0, 1]), separe 80/20 com `train_test_split` estratificado e "
     "desenhe os 10 primeiros dígitos com o rótulo.",
     r'''import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from PKG.base import semente, curvas, parametros, keras
from PKG.visao import densa, ParaNaMeta, confusao
X, y = digitos()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=0)
fig, ax = plt.subplots(1, 10, figsize=(10, 1.5))
for i in range(10):
    ax[i].imshow(Xtr[i], cmap="gray_r"); ax[i].set_title(ytr[i]); ax[i].axis("off")
plt.show()'''),

    ("tarefa",
     "**Treinar e avaliar.** Treine a `densa((8, 8), 10)` com `adam` por 30 épocas (lote 32) e avalie no teste. "
     "Depois treine outra igual com os pixels **sem normalizar** (multiplicados por 16, como vêm no original) e "
     "compare as curvas de perda das primeiras épocas.",
     r'''for nome, fator in [("normalizado", 1), ("sem normalizar", 16)]:
    semente(0); m = densa((8, 8), 10)
    m.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    h = m.fit(Xtr * fator, ytr, epochs=30, batch_size=32, verbose=0)
    print(f"{nome:<15} perda nas épocas 1, 5, 30: {[round(h.history['loss'][i], 3) for i in (0, 4, 29)]} | acerto no teste {m.evaluate(Xte * fator, yte, verbose=0)[1]:.3f}")
modelo = densa((8, 8), 10); semente(0)'''),

    ("tarefa",
     "**Callback de meta.** Treine uma rede nova por até 100 épocas com `ParaNaMeta(0.99)` e `validation_split=.1`. "
     "Em que época parou? Mostre as curvas de acerto de treino e validação.",
     r'''semente(0); modelo = densa((8, 8), 10)
modelo.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
h = modelo.fit(Xtr, ytr, epochs=100, validation_split=.1, callbacks=[ParaNaMeta(.99)], verbose=0)
print("acerto no teste:", round(modelo.evaluate(Xte, yte, verbose=0)[1], 3))
curvas(h, "accuracy")'''),

    ("tarefa",
     "**Onde erra.** Calcule as previsões do teste (`argmax` das probabilidades), mostre a matriz de confusão e os "
     "três pares (real, previsto) mais confundidos. Desenhe dois dos erros.",
     r'''p = modelo.predict(Xte, verbose=0).argmax(1)
mc = confusao(yte, p, 10); display(mc)
erros = mc.where(~np.eye(10, dtype=bool)).stack().sort_values(ascending=False).head(3)
print("mais confundidos (real, previsto):", erros.to_dict())
idx = np.where(p != yte)[0][:2]
fig, ax = plt.subplots(1, 2, figsize=(3, 1.5))
for a, i in zip(ax, idx):
    a.imshow(Xte[i], cmap="gray_r"); a.set_title(f"{yte[i]} → {p[i]}"); a.axis("off")
plt.show()'''),
]
