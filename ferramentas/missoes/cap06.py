TITULO = "Embeddings: o sentimento vira geometria"
MISSAO = (
    "Agora as sequências viram **vetores aprendidos**. A camada `Embedding` dá a cada palavra um ponto num espaço de "
    "poucas dimensões, e o treino aproxima as palavras de sentido parecido. Você vai:\n"
    "- treinar um classificador de sentimento com `Embedding` + `GlobalAveragePooling1D`;\n"
    "- ver o **sobreajuste** nas curvas;\n"
    "- olhar os vizinhos de uma palavra;\n"
    "- medir o acerto **por formato** de frase, que mostra o limite de \"tirar a média das palavras\"."
)
ENTREGA = "o módulo `PKG/sentimento.py` (modelo de média de embeddings, acerto por formato e vizinhos de palavra) e o diagnóstico do que esse modelo não consegue ler."
LEITURA = [("Chapter 6. Making Sentiment Programmable Using Embeddings", 127)]

PASSOS = [
    ("texto",
     "## Ideia em 30 segundos\n"
     "`Embedding(vocab, d)` é uma tabela `vocab × d` de pesos treináveis. O `GlobalAveragePooling1D` tira a média "
     "dos vetores da frase, que é rápida e simples. Mas a média **ignora a ordem**: \"estava fria, mas estava "
     "saborosa\" e \"estava saborosa, mas estava fria\" ficam iguais."),

    ("arquivo",
     "**O módulo de sentimento.** Crie `sentimento.py` com:\n"
     "- `modelo_media(vet, dim=16)`: `Input` de texto (`shape=(1,), dtype=\"string\"`), o vetorizador, "
     "`Embedding(vocab, dim)`, `GlobalAveragePooling1D`, `Dense(16, relu)` e `Dense(1, sigmoid)`;\n"
     "- `acerto_por_formato(modelo, df)`: o acerto para cada valor da coluna `formato`;\n"
     "- `vizinhos(modelo, vet, palavra, n=5)`: as palavras de embedding mais próximo pelo cosseno.",
     "sentimento.py",
     r'''"""Modelos de sentimento e diagnóstico."""
import numpy as np
import pandas as pd
from tensorflow import keras

from .texto import entrada


def modelo_media(vet, dim=16):
    entrada = keras.Input(shape=(1,), dtype="string")
    x = vet(entrada)
    x = keras.layers.Embedding(vet.vocabulary_size(), dim, name="embedding")(x)
    x = keras.layers.GlobalAveragePooling1D()(x)
    x = keras.layers.Dense(16, activation="relu")(x)
    return keras.Model(entrada, keras.layers.Dense(1, activation="sigmoid")(x))


def acerto_por_formato(modelo, df):
    p = (modelo.predict(entrada(df.texto), verbose=0).ravel() > .5).astype(int)
    return pd.Series(p == df.rotulo.to_numpy(), index=df.index).groupby(df.formato).mean().round(3)


def vizinhos(modelo, vet, palavra, n=5):
    E = modelo.get_layer("embedding").get_weights()[0]
    voc = vet.get_vocabulary()
    v = E[voc.index(palavra)]
    cos = E @ v / (np.linalg.norm(E, axis=1) * np.linalg.norm(v) + 1e-9)
    return [voc[i] for i in np.argsort(-cos)[1:n + 1]]'''),

    ("tarefa",
     "**Treinar.** Prepare os dados como no cap. 5, treine o `modelo_media` por 15 épocas (lote 64, validação no "
     "teste) e desenhe as curvas de perda.",
     r'''from PKG.base import semente, curvas, parametros, keras, tf
from PKG.texto import vetorizador, formato, separar, entrada
from PKG.sentimento import modelo_media, acerto_por_formato, vizinhos
df = avaliacoes(); df["formato"] = df.texto.map(formato); tr, te = separar(df)
vet = vetorizador(tr.texto)
X = lambda d: entrada(d.texto)
semente(0); media = modelo_media(vet)
media.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
h = media.fit(X(tr), tr.rotulo, epochs=15, batch_size=64, validation_data=(X(te), te.rotulo), verbose=0)
print("acerto no teste:", round(media.evaluate(X(te), te.rotulo, verbose=0)[1], 3), "| parâmetros:", parametros(media))
curvas(h)'''),

    ("tarefa",
     "**Sobreajuste.** Treine o mesmo modelo com apenas 300 frases de treino, `dim=64` e 60 épocas. Desenhe as curvas: "
     "a perda de validação sobe enquanto a de treino cai. Depois repita com `dim=8` e `Dropout(.3)` antes da saída "
     "(monte à mão) e compare.",
     r'''pequeno = tr.head(300)
semente(0); grande = modelo_media(vet, dim=64)
grande.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
curvas(grande.fit(X(pequeno), pequeno.rotulo, epochs=60, validation_data=(X(te), te.rotulo), verbose=0))
semente(0); ent = keras.Input(shape=(1,), dtype="string")
z = keras.layers.GlobalAveragePooling1D()(keras.layers.Embedding(vet.vocabulary_size(), 8)(vet(ent)))
z = keras.layers.Dropout(.3)(keras.layers.Dense(16, activation="relu")(z))
reg = keras.Model(ent, keras.layers.Dense(1, activation="sigmoid")(z))
reg.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
curvas(reg.fit(X(pequeno), pequeno.rotulo, epochs=60, validation_data=(X(te), te.rotulo), verbose=0))'''),

    ("tarefa",
     "**Vizinhos e o limite da média.** Mostre os 5 vizinhos de \"saborosa\" e de \"fria\". Depois mostre o acerto "
     "por formato e compare as previsões para \"a pizza estava fria, mas estava saborosa\" e \"a pizza estava "
     "saborosa, mas estava fria\". O modelo distingue as duas?",
     r'''print("saborosa:", vizinhos(media, vet, "saborosa")); print("fria:", vizinhos(media, vet, "fria"))
print(acerto_por_formato(media, te).to_dict())
for f in ["a pizza estava fria, mas estava saborosa", "a pizza estava saborosa, mas estava fria"]:
    print(f"{f:<45} -> {media.predict(entrada([f]), verbose=0)[0, 0]:.3f}")'''),
]
