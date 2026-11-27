TITULO = "Introdução ao TensorFlow: o computador aprende a regra"
MISSAO = (
    "Você entrou no **Rango Labs**, o laboratório de IA de um app de comida. A primeira lição do livro muda a "
    "forma de programar: em vez de escrever a regra, você dá **exemplos** (entradas e respostas) e o computador "
    "descobre a regra. Você vai fazer isso duas vezes:\n"
    "- **à mão**, com tensores e `GradientTape`, para ver o que acontece por dentro;\n"
    "- com **Keras**, numa linha de modelo.\n\n"
    "A regra escondida é a taxa de entrega do app: `taxa = 2 × km - 1`."
)
ENTREGA = "o módulo `PKG/base.py` (semente, curvas de treino e contagem de parâmetros) e a regra da taxa aprendida de três jeitos."
LEITURA = [("Chapter 1. Introduction to TensorFlow", 25)]

PASSOS = [
    ("texto",
     "## Ideia em 30 segundos\n"
     "Programação tradicional: **regras + dados → respostas**. Aprendizado de máquina: **dados + respostas → "
     "regras**. O treino repete três passos:\n"
     "1. chutar os parâmetros;\n"
     "2. medir o erro (a **função de perda**);\n"
     "3. mexer os parâmetros na direção que diminui o erro (o **otimizador**, guiado pelo gradiente)."),

    ("arquivo",
     "**A base da trilha.** Crie `base.py` com:\n"
     "- `semente(s=0)`: fixa as sementes do Python, do NumPy e do TensorFlow (`keras.utils.set_random_seed`);\n"
     "- `curvas(historico, metrica=\"loss\")`: desenha a métrica de treino e de validação (quando houver) de um "
     "`History` do Keras;\n"
     "- `parametros(modelo)`: o total de pesos treináveis.",
     "base.py",
     r'''"""Funções comuns da trilha."""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras


def semente(s=0):
    keras.utils.set_random_seed(s)


def curvas(historico, metrica="loss"):
    h = historico.history
    plt.plot(h[metrica], label="treino")
    if f"val_{metrica}" in h:
        plt.plot(h[f"val_{metrica}"], label="validação")
    plt.xlabel("época"); plt.ylabel(metrica); plt.legend(); plt.show()


def parametros(modelo):
    return int(sum(np.prod(w.shape) for w in modelo.trainable_weights))'''),

    ("tarefa",
     "**Tensores.** Importe `tensorflow as tf` (o módulo `base` já faz isso) e crie os km `[-1, 0, 1, 2, 3, 4]` e as "
     "taxas correspondentes como tensores `float32`. Mostre a forma, o tipo e o resultado de `2 * km - 1` calculado "
     "pelo próprio TensorFlow.",
     r'''from PKG.base import semente, curvas, parametros, tf, keras
km = tf.constant([-1, 0, 1, 2, 3, 4], dtype=tf.float32)
taxa = tf.constant([-3, -1, 1, 3, 5, 7], dtype=tf.float32)
print(km.shape, km.dtype, (2 * km - 1).numpy())'''),

    ("tarefa",
     "**Aprender à mão.** Crie `w` e `b` como `tf.Variable(0.0)`. Durante 300 passos:\n"
     "1. calcule a previsão `w * km + b` dentro de um `tf.GradientTape`;\n"
     "2. calcule a perda (erro quadrático médio);\n"
     "3. peça os gradientes e atualize `w` e `b` com taxa 0,05.\n\n"
     "Mostre `w`, `b` e a perda a cada 50 passos.",
     r'''w, b = tf.Variable(0.0), tf.Variable(0.0)
for passo in range(301):
    with tf.GradientTape() as fita:
        perda = tf.reduce_mean((w * km + b - taxa) ** 2)
    dw, db = fita.gradient(perda, [w, b])
    w.assign_sub(0.05 * dw); b.assign_sub(0.05 * db)
    if passo % 50 == 0:
        print(f"passo {passo:3d}: w={w.numpy():.3f} b={b.numpy():.3f} perda={perda.numpy():.5f}")'''),

    ("tarefa",
     "**Com Keras.** O mesmo, em quatro linhas: um `keras.Sequential` com `keras.Input((1,))` e uma `Dense(1)`, "
     "compilado com `sgd` e `mean_squared_error`, treinado 500 épocas (`verbose=0`). Preveja a taxa para 10 km "
     "(o certo seria 19) e mostre os pesos aprendidos. Por que não sai exatamente 19?",
     r'''semente(0)
modelo = keras.Sequential([keras.Input((1,)), keras.layers.Dense(1)])
modelo.compile(optimizer="sgd", loss="mean_squared_error")
hist = modelo.fit(km, taxa, epochs=500, verbose=0)
print("10 km ->", modelo.predict(tf.constant([[10.0]]), verbose=0)[0, 0])
print("pesos:", [v.numpy().ravel() for v in modelo.weights], "| parâmetros:", parametros(modelo))
curvas(hist)'''),

    ("tarefa",
     "**Dados com ruído.** No mundo real, as taxas têm arredondamento e promoções. Gere 200 km aleatórios entre 0 e "
     "15 com `taxa = 2 × km - 1 + ruído normal (desvio 1,5)`, treine o mesmo modelo (otimizador `adam` com taxa "
     "0,1, 200 épocas, 20% de validação) e compare os pesos com a regra verdadeira.",
     r'''semente(1)
r = np.random.default_rng(0)
km_r = r.uniform(0, 15, 200).astype("float32"); taxa_r = (2 * km_r - 1 + r.normal(0, 1.5, 200)).astype("float32")
m2 = keras.Sequential([keras.Input((1,)), keras.layers.Dense(1)])
m2.compile(optimizer=keras.optimizers.Adam(0.1), loss="mse")
h2 = m2.fit(km_r, taxa_r, epochs=200, validation_split=.2, verbose=0)
print("w, b aprendidos:", [round(float(v.numpy().ravel()[0]), 3) for v in m2.weights], "| verdade: 2, -1")
curvas(h2)'''),
]
