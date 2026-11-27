TITULO = "Redes convolucionais: detectar formas em qualquer lugar"
MISSAO = (
    "O Rango Labs quer reconhecer o formato das embalagens nas fotos dos entregadores. Usaremos imagens 32×32 de "
    "**círculos, quadrados e triângulos** em posições, tamanhos e ângulos variados. A rede densa decora pixels; a "
    "**convolucional** aprende **filtros** (bordas, cantos) que valem em qualquer posição. Você vai:\n"
    "- comparar as duas em acerto e em parâmetros;\n"
    "- testar a robustez a **deslocamentos**;\n"
    "- usar **aumento de dados**;\n"
    "- olhar o que os filtros \"veem\"."
)
ENTREGA = "o módulo `PKG/visao.py` ampliado (CNN e deslocamento de imagens) e uma CNN que reconhece formas mesmo deslocadas."
LEITURA = [("Chapter 3. Going Beyond the Basics: Detecting Features in Images", 57)]

PASSOS = [
    ("texto",
     "## Ideia em 30 segundos\n"
     "- **Convolução:** um filtro pequeno (3×3) desliza pela imagem e responde forte onde encontra o seu padrão.\n"
     "- **Pooling:** `MaxPooling2D(2)` fica com o maior valor de cada bloco 2×2. A imagem encolhe e a rede passa a "
     "tolerar pequenos deslocamentos.\n"
     "- Camadas empilhadas detectam padrões cada vez maiores: borda → canto → forma."),

    ("arquivo",
     "**Amplie o módulo de visão.** Acrescente ao `visao.py`:\n"
     "- `cnn(forma, classes, filtros=(16, 32))`: blocos `Conv2D(f, 3, relu, padding=\"same\")` + "
     "`MaxPooling2D()`, seguidos de `Flatten`, `Dense(64, relu)` e a saída softmax;\n"
     "- `deslocar(X, dx, dy)`: desloca as imagens com `np.roll` nos eixos de linha e coluna.",
     "visao.py",
     r'''"""Redes de visão e utilidades."""
import numpy as np
import pandas as pd
from tensorflow import keras


def densa(forma, classes, ocultos=64):
    return keras.Sequential([keras.Input(forma), keras.layers.Flatten(),
                             keras.layers.Dense(ocultos, activation="relu"),
                             keras.layers.Dense(classes, activation="softmax")])


def cnn(forma, classes, filtros=(16, 32)):
    camadas = [keras.Input(forma)]
    for f in filtros:
        camadas += [keras.layers.Conv2D(f, 3, activation="relu", padding="same"), keras.layers.MaxPooling2D()]
    camadas += [keras.layers.Flatten(), keras.layers.Dense(64, activation="relu"), keras.layers.Dense(classes, activation="softmax")]
    return keras.Sequential(camadas)


def deslocar(X, dx, dy):
    return np.roll(np.roll(X, dy, axis=1), dx, axis=2)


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
     "**Densa × CNN.** Gere 3.000 formas de treino (`semente=0`) e 1.000 de teste (`semente=1`). Treine a `densa` "
     "e a `cnn` por 8 épocas (lote 64) e compare o acerto no teste e o número de parâmetros.",
     r'''import matplotlib.pyplot as plt
from PKG.base import semente, curvas, parametros, keras, tf
from PKG.visao import densa, cnn, deslocar
Xtr, ytr = formas(3000, semente=0); Xte, yte = formas(1000, semente=1)
modelos = {}
for nome, f in [("densa", lambda: densa((32, 32, 1), 3, 128)), ("cnn", lambda: cnn((32, 32, 1), 3))]:
    semente(0); m = f(); m.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    m.fit(Xtr, ytr, epochs=8, batch_size=64, verbose=0); modelos[nome] = m
    print(f"{nome:<6} acerto {m.evaluate(Xte, yte, verbose=0)[1]:.3f} | parâmetros {parametros(m):,}")'''),

    ("tarefa",
     "**Deslocamento.** As fotos reais nem sempre vêm centradas. Desloque o teste 6 pixels para a direita e 6 para "
     "baixo e meça de novo os dois modelos. Quem perde mais?",
     r'''Xdes = deslocar(Xte, 6, 6)
for nome, m in modelos.items():
    print(f"{nome:<6} original {m.evaluate(Xte, yte, verbose=0)[1]:.3f} | deslocado {m.evaluate(Xdes, yte, verbose=0)[1]:.3f}")'''),

    ("tarefa",
     "**Aumento de dados.** Monte uma CNN com camadas de aumento na entrada (`RandomTranslation(.2, .2)` e "
     "`RandomRotation(.1)`; elas só agem no treino) e treine 12 épocas. Compare no teste deslocado.",
     r'''semente(0)
aum = keras.Sequential([keras.Input((32, 32, 1)), keras.layers.RandomTranslation(.2, .2), keras.layers.RandomRotation(.1)] + cnn((32, 32, 1), 3).layers)
aum.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
aum.fit(Xtr, ytr, epochs=12, batch_size=64, verbose=0)
print(f"com aumento: original {aum.evaluate(Xte, yte, verbose=0)[1]:.3f} | deslocado {aum.evaluate(Xdes, yte, verbose=0)[1]:.3f}")'''),

    ("tarefa",
     "**O que os filtros veem.** Crie um modelo que devolve a saída da **primeira** camada `Conv2D` da CNN "
     "(`keras.Model(entrada, camada.output)`) e desenhe uma imagem de cada classe com 4 dos 16 mapas de ativação.",
     r'''m = modelos["cnn"]
ativ = keras.Model(m.inputs, m.layers[0].output)
fig, ax = plt.subplots(3, 5, figsize=(8, 5))
for c in range(3):
    i = int(np.where(yte == c)[0][0]); mapas = ativ.predict(Xte[i:i + 1], verbose=0)[0]
    ax[c, 0].imshow(Xte[i, ..., 0], cmap="gray"); ax[c, 0].set_title(CLASSES_FORMAS[c])
    for k in range(4):
        ax[c, k + 1].imshow(mapas[..., k], cmap="viridis"); ax[c, k + 1].set_title(f"filtro {k}")
for a in ax.ravel(): a.axis("off")
plt.show()'''),
]
