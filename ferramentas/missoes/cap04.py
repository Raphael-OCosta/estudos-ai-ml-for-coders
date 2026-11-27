TITULO = "tf.data e transferência de aprendizado"
MISSAO = (
    "O capítulo 4 apresenta o `tf.data`, o jeito do TensorFlow de alimentar o treino: carregar, transformar, "
    "embaralhar, agrupar em lotes e pré-carregar. Com dados em mãos, você aplica a ideia mais útil da visão "
    "computacional, a **transferência**. Uma CNN que já sabe ver formas aprende duas embalagens **novas** "
    "(**cruz** e **anel**) com apenas 40 exemplos. O livro usa modelos pré-treinados públicos; aqui o "
    "\"pré-treinado\" é a sua CNN do cap. 3, e o raciocínio é o mesmo."
)
ENTREGA = "o módulo `PKG/pipeline.py` (dataset com cache e prefetch) e a comparação do zero × base congelada × ajuste fino com poucos dados."
LEITURA = [("Chapter 4. Using Public Datasets with TensorFlow Datasets", 91), ("Chapter 18. Transfer Learning in JavaScript (a ideia)", 329)]

PASSOS = [
    ("texto",
     "## Ideia em 30 segundos\n"
     "- **`tf.data`:** `from_tensor_slices → map → cache → shuffle → batch → prefetch`. O `prefetch` prepara o "
     "próximo lote enquanto a rede treina o atual.\n"
     "- **Transferência:** as camadas de convolução aprendem padrões genéricos (bordas, curvas). Você as "
     "**congela**, troca só a \"cabeça\" (as camadas finais) e treina com poucos dados. No **ajuste fino**, "
     "descongela tudo com uma taxa de aprendizado bem pequena."),

    ("arquivo",
     "**O pipeline.** Crie `pipeline.py` com:\n"
     "- `dataset(X, y, lote=64, treino=True, aumentar=None)`: monta o `tf.data.Dataset`. No treino, faz `cache`, "
     "`shuffle(len(X))` e aplica a função `aumentar` (quando houver) com `map(..., num_parallel_calls=AUTOTUNE)`. "
     "Sempre termina com `batch` e `prefetch(AUTOTUNE)`;\n"
     "- `ruido(x, y)`: um aumento que soma ruído normal (desvio 0,05) à imagem.",
     "pipeline.py",
     r'''"""Pipelines de dados com tf.data."""
import tensorflow as tf

AUTOTUNE = tf.data.AUTOTUNE


def dataset(X, y, lote=64, treino=True, aumentar=None):
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if treino:
        ds = ds.cache().shuffle(len(X), seed=0)
        if aumentar is not None:
            ds = ds.map(aumentar, num_parallel_calls=AUTOTUNE)
    return ds.batch(lote).prefetch(AUTOTUNE)


def ruido(x, y):
    return tf.clip_by_value(x + tf.random.normal(tf.shape(x), stddev=.05), 0, 1), y'''),

    ("tarefa",
     "**Olhar o pipeline.** Monte o dataset de treino com 3.000 formas e o aumento `ruido`. Pegue um lote com "
     "`next(iter(ds))` e mostre as formas dos tensores. Meça o tempo de 3 épocas de uma CNN usando o dataset com e "
     "sem `prefetch` (para o sem, monte à mão `from_tensor_slices(...).map(ruido).batch(64)`).",
     r'''from PKG.base import semente, parametros, keras, tf
from PKG.visao import cnn
from PKG.pipeline import dataset, ruido
Xtr, ytr = formas(3000, semente=0); Xte, yte = formas(1000, semente=1)
ds = dataset(Xtr, ytr, aumentar=ruido); xb, yb = next(iter(ds)); print(xb.shape, yb.shape, xb.dtype)
sem = tf.data.Dataset.from_tensor_slices((Xtr, ytr)).map(ruido).batch(64)
for nome, d in [("sem prefetch", sem), ("com cache+prefetch", ds)]:
    semente(0); m = cnn((32, 32, 1), 3); m.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    t = time.perf_counter(); m.fit(d, epochs=3, verbose=0); print(f"{nome:<20} {time.perf_counter() - t:.1f}s")
base_modelo = m'''),

    ("tarefa",
     "**A base pré-treinada.** Treine a CNN de 3 classes por mais 6 épocas no dataset com aumento (ela já tem 3) e "
     "salve em `../saidas/cnn_formas.keras`. Avalie no teste.",
     r'''base_modelo.fit(ds, epochs=6, verbose=0)
print("acerto nas 3 formas:", round(base_modelo.evaluate(dataset(Xte, yte, treino=False), verbose=0)[1], 3))
base_modelo.save("../saidas/cnn_formas.keras")'''),

    ("tarefa",
     "**Poucos dados das classes novas.** Gere apenas 40 imagens de treino de `CLASSES_NOVAS` (cruz e anel, "
     "`semente=5`) e 1.000 de teste (`semente=6`). Compare três estratégias, 30 épocas cada:\n"
     "- (a) CNN do zero com os 40;\n"
     "- (b) **base congelada**: carregue o modelo salvo, pegue as camadas até a `Flatten` com `trainable=False` e "
     "ponha uma cabeça nova `Dense(32, relu)` + `Dense(2, softmax)`;\n"
     "- (c) **ajuste fino**: depois de (b), descongele tudo e treine mais 10 épocas com `Adam(1e-4)`.",
     r'''Xn, yn = formas(40, CLASSES_NOVAS, semente=5); Xnt, ynt = formas(1000, CLASSES_NOVAS, semente=6)
semente(0); zero = cnn((32, 32, 1), 2)
zero.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"]); zero.fit(Xn, yn, epochs=30, verbose=0)
print("(a) do zero:      ", round(zero.evaluate(Xnt, ynt, verbose=0)[1], 3))
carregado = keras.models.load_model("../saidas/cnn_formas.keras")
corpo = keras.Sequential([keras.Input((32, 32, 1))] + [c for c in carregado.layers if not isinstance(c, keras.layers.Dense)])
corpo.trainable = False
semente(0); transf = keras.Sequential([corpo, keras.layers.Dense(32, activation="relu"), keras.layers.Dense(2, activation="softmax")])
transf.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"]); transf.fit(Xn, yn, epochs=30, verbose=0)
print("(b) base congelada:", round(transf.evaluate(Xnt, ynt, verbose=0)[1], 3), "| treináveis:", parametros(transf))
corpo.trainable = True
transf.compile(optimizer=keras.optimizers.Adam(1e-4), loss="sparse_categorical_crossentropy", metrics=["accuracy"]); transf.fit(Xn, yn, epochs=10, verbose=0)
print("(c) ajuste fino:   ", round(transf.evaluate(Xnt, ynt, verbose=0)[1], 3), "| treináveis:", parametros(transf))'''),
]
