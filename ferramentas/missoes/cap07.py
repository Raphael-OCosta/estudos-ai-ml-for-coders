TITULO = "Redes recorrentes: ler em ordem"
MISSAO = (
    "O modelo de média do cap. 6 não sabe que, numa frase com \"mas\", vale a **segunda** parte, nem que \"não\" "
    "inverte o adjetivo **seguinte**. Uma **rede recorrente** lê a frase palavra por palavra e carrega um estado. "
    "Você vai:\n"
    "- trocar a média por uma `LSTM`;\n"
    "- testar a versão **bidirecional** e o empilhamento;\n"
    "- medir o ganho por formato de frase;\n"
    "- comparar o custo (parâmetros e tempo)."
)
ENTREGA = "a função `modelo_recorrente` em `PKG/sentimento.py` e a tabela de acerto por formato para média, LSTM e LSTM bidirecional."
LEITURA = [("Chapter 7. Recurrent Neural Networks for Natural Language Processing", 151)]

PASSOS = [
    ("texto",
     "## Ideia em 30 segundos\n"
     "- **RNN:** a cada palavra, o estado novo é uma função do estado anterior e da palavra.\n"
     "- **LSTM:** acrescenta \"portões\" que decidem o que lembrar e o que esquecer. Isso resolve parte do problema "
     "de memória curta.\n"
     "- **Bidirecional:** lê da esquerda para a direita e da direita para a esquerda e junta as duas leituras.\n"
     "- `mask_zero=True` no `Embedding` faz a LSTM ignorar o preenchimento."),

    ("arquivo",
     "**Acrescente ao `sentimento.py`** a função `modelo_recorrente(vet, dim=16, unidades=32, bidirecional=False, "
     "empilhar=False)`. Use um `Embedding` com `mask_zero=True`. Com `empilhar`, ponha uma LSTM com "
     "`return_sequences=True` antes da final. Mantenha as funções do cap. 6.",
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


def modelo_recorrente(vet, dim=16, unidades=32, bidirecional=False, empilhar=False):
    envolver = keras.layers.Bidirectional if bidirecional else (lambda camada: camada)
    entrada = keras.Input(shape=(1,), dtype="string")
    x = keras.layers.Embedding(vet.vocabulary_size(), dim, mask_zero=True, name="embedding")(vet(entrada))
    if empilhar:
        x = envolver(keras.layers.LSTM(unidades, return_sequences=True))(x)
    x = envolver(keras.layers.LSTM(unidades))(x)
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
     "**Média × LSTM × bidirecional.** Treine os três modelos por 10 épocas (lote 64). Monte uma tabela com o acerto "
     "por formato, o acerto geral, os parâmetros e o tempo de treino.",
     r'''from PKG.base import semente, curvas, parametros, keras, tf
from PKG.texto import vetorizador, formato, separar, entrada
from PKG.sentimento import modelo_media, modelo_recorrente, acerto_por_formato
df = avaliacoes(); df["formato"] = df.texto.map(formato); tr, te = separar(df)
vet = vetorizador(tr.texto); X = lambda d: entrada(d.texto)
linhas, modelos = {}, {}
for nome, f in [("média", lambda: modelo_media(vet)), ("LSTM", lambda: modelo_recorrente(vet)), ("LSTM bidirecional", lambda: modelo_recorrente(vet, bidirecional=True))]:
    semente(0); m = f(); m.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    t = time.perf_counter(); m.fit(X(tr), tr.rotulo, epochs=10, batch_size=64, verbose=0); seg = time.perf_counter() - t
    linhas[nome] = {**acerto_por_formato(m, te).to_dict(), "geral": round(m.evaluate(X(te), te.rotulo, verbose=0)[1], 3), "parâmetros": parametros(m), "segundos": round(seg, 1)}
    modelos[nome] = m
display(pd.DataFrame(linhas).T)'''),

    ("tarefa",
     "**As frases-teste.** Para cada modelo, preveja as quatro frases e veja quem acerta todas:\n"
     "- \"a pizza estava fria, mas estava saborosa\" (positiva);\n"
     "- \"a pizza estava saborosa, mas estava fria\" (negativa);\n"
     "- \"a entrega não estava atrasada\" (positiva);\n"
     "- \"a entrega não estava rápida\" (negativa).",
     r'''frases = {"a pizza estava fria, mas estava saborosa": 1, "a pizza estava saborosa, mas estava fria": 0,
          "a entrega não estava atrasada": 1, "a entrega não estava rápida": 0}
for nome, m in modelos.items():
    p = m.predict(entrada(frases), verbose=0).ravel()
    print(f"{nome:<18}", [round(float(v), 2) for v in p], "| acertou todas:", all((p > .5) == np.array(list(frases.values()))))'''),

    ("tarefa",
     "**Empilhar.** Treine uma LSTM bidirecional **empilhada** (`empilhar=True`) e compare com a bidirecional "
     "simples. Mais camadas compensam aqui, onde as frases têm no máximo 12 palavras?",
     r'''semente(0); emp = modelo_recorrente(vet, bidirecional=True, empilhar=True)
emp.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
t = time.perf_counter(); emp.fit(X(tr), tr.rotulo, epochs=10, batch_size=64, verbose=0)
print("empilhada:", acerto_por_formato(emp, te).to_dict(), "| parâmetros", parametros(emp), "| segundos", round(time.perf_counter() - t, 1))'''),
]
