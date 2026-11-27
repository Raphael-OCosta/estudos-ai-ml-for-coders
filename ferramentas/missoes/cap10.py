TITULO = "Redes para sequências: densa, LSTM e convolução 1D"
MISSAO = (
    "Capítulos 10 e 11: agora as redes entram na previsão dos pedidos. Você vai:\n"
    "- treinar uma **densa** sobre janelas de 14 dias;\n"
    "- procurar a melhor **taxa de aprendizado** com um agendamento;\n"
    "- comparar com uma **LSTM** e com uma **Conv1D + LSTM**;\n"
    "- colocar tudo na mesma tabela das linhas de base do cap. 9.\n\n"
    "Se a rede não ganhar da sazonal ingênua, ela não vai para produção."
)
ENTREGA = "a função `prever_validacao` em `PKG/series.py` e a tabela final de MAE no último ano: linhas de base × densa × LSTM × Conv1D."
LEITURA = [("Chapter 10. Creating ML Models to Predict Sequences", 197), ("Chapter 11. Using Convolutional and Recurrent Methods for Sequence Models", 215)]

PASSOS = [
    ("texto",
     "## Ideia em 30 segundos\n"
     "- **Normalize** a série (subtraia a média e divida pelo desvio do treino). Redes treinam mal com valores na "
     "casa das centenas.\n"
     "- **Busca da taxa:** `LearningRateScheduler` que multiplica a taxa a cada época. Desenhe a perda contra a "
     "taxa e escolha um valor antes de a perda explodir.\n"
     "- **Perda de Huber:** menos sensível a picos que o erro quadrático."),

    ("arquivo",
     "**Acrescente ao `series.py`** a função `prever_validacao(modelo, s_norm, corte, tamanho)`: para cada dia a "
     "partir do corte, usa os `tamanho` dias anteriores da série normalizada (toda a série, sempre só o passado) e "
     "devolve as previsões numa `pd.Series` com o índice dos dias previstos. Mantenha as funções do cap. 9.",
     "series.py",
     r'''"""Séries temporais: separação, erro, janelas e previsão."""
import numpy as np
import pandas as pd
import tensorflow as tf


def separar(s, corte):
    return s[s.index < corte], s[s.index >= corte]


def mae(a, b):
    return float(np.mean(np.abs(np.asarray(a, float) - np.asarray(b, float))))


def janelas(valores, tamanho, lote=32, embaralhar=True):
    ds = tf.data.Dataset.from_tensor_slices(np.asarray(valores, "float32"))
    ds = ds.window(tamanho + 1, shift=1, drop_remainder=True).flat_map(lambda w: w.batch(tamanho + 1))
    ds = ds.map(lambda w: (w[:-1], w[-1]))
    if embaralhar:
        ds = ds.shuffle(2000, seed=0)
    return ds.batch(lote).prefetch(tf.data.AUTOTUNE)


def prever_validacao(modelo, s_norm, corte, tamanho):
    v = s_norm.to_numpy("float32")
    inicio = int(np.searchsorted(s_norm.index, pd.Timestamp(corte)))
    X = np.stack([v[i - tamanho:i] for i in range(inicio, len(v))])
    return pd.Series(modelo.predict(X, verbose=0).ravel(), index=s_norm.index[inicio:])'''),

    ("tarefa",
     "**Normalizar e buscar a taxa.** Normalize com a média e o desvio do treino. Monte uma densa (`Dense(32, relu)`, "
     "`Dense(16, relu)`, `Dense(1)`) sobre janelas de 14 dias. Treine 60 épocas com `Huber` e `SGD(momentum=.9)`, "
     "com a taxa crescendo de 1e-5 multiplicada por `10 ** (época / 15)`. Desenhe a perda × taxa (escala log).",
     r'''import matplotlib.pyplot as plt
from PKG.base import semente, parametros, keras, tf
from PKG.series import separar, mae, janelas, prever_validacao
s = serie_pedidos(); tr, va = separar(s, "2024-01-01")
mu, sd = tr.mean(), tr.std(); s_norm = (s - mu) / sd; tr_n = s_norm[tr.index]
T = 14
densa = lambda: keras.Sequential([keras.Input((T,)), keras.layers.Dense(32, activation="relu"), keras.layers.Dense(16, activation="relu"), keras.layers.Dense(1)])
semente(0); m = densa()
agenda = keras.callbacks.LearningRateScheduler(lambda ep: 1e-5 * 10 ** (ep / 15))
m.compile(loss=keras.losses.Huber(), optimizer=keras.optimizers.SGD(momentum=.9))
h = m.fit(janelas(tr_n.values, T), epochs=60, callbacks=[agenda], verbose=0)
taxas = 1e-5 * 10 ** (np.arange(60) / 15)
plt.semilogx(taxas, h.history["loss"]); plt.ylim(0, 1); plt.xlabel("taxa de aprendizado"); plt.ylabel("perda"); plt.show()'''),

    ("tarefa",
     "**Treinar a densa.** Com a taxa escolhida (cerca de 1e-3 a 3e-3), treine uma densa nova por 100 épocas com "
     "`EarlyStopping(patience=10, restore_best_weights=True)`. Use como validação as janelas de 2023 (o último ano "
     "do treino). Calcule a previsão do último ano e o MAE em pedidos (desfaça a normalização).",
     r'''tr_fit, tr_val = separar(tr_n, "2023-01-01")
val_ds = janelas(tr_n[tr_val.index[0] - pd.Timedelta(days=T):].values, T, embaralhar=False)
para = keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)
resultados = {}
def treinar(nome, modelo, otimizador):
    modelo.compile(loss=keras.losses.Huber(), optimizer=otimizador, metrics=["mae"])
    t = time.perf_counter(); modelo.fit(janelas(tr_fit.values, T), validation_data=val_ds, epochs=100, callbacks=[para], verbose=0)
    p = prever_validacao(modelo, s_norm, "2024-01-01", T) * sd + mu
    resultados[nome] = {"MAE": round(mae(va, p), 2), "parâmetros": parametros(modelo), "segundos": round(time.perf_counter() - t, 1)}
    return p
semente(0); p_densa = treinar("densa", densa(), keras.optimizers.SGD(2e-3, momentum=.9)); print(resultados)'''),

    ("tarefa",
     "**LSTM e Conv1D.** Treine com a mesma função:\n"
     "- uma **LSTM**: `Reshape((T, 1))`, `LSTM(32)`, `Dense(1)`;\n"
     "- uma **Conv1D + LSTM**: `Reshape`, `Conv1D(32, 5, padding=\"causal\", relu)`, `LSTM(32)`, `Dense(1)`.\n\n"
     "Use `Adam(3e-3)`: as recorrentes treinam mal com o SGD da densa. Junte com as linhas de base do cap. 9 numa tabela única ordenada pelo MAE.",
     r'''semente(0); treinar("LSTM", keras.Sequential([keras.Input((T,)), keras.layers.Reshape((T, 1)), keras.layers.LSTM(32), keras.layers.Dense(1)]), keras.optimizers.Adam(3e-3))
semente(0); treinar("Conv1D + LSTM", keras.Sequential([keras.Input((T,)), keras.layers.Reshape((T, 1)), keras.layers.Conv1D(32, 5, padding="causal", activation="relu"), keras.layers.LSTM(32), keras.layers.Dense(1)]), keras.optimizers.Adam(3e-3))
for nome, p in {"ingênua sazonal (7 dias)": s.shift(7), "sazonal + média das diferenças": s.shift(7) + (s - s.shift(7)).shift(1).rolling(7).mean()}.items():
    resultados[nome] = {"MAE": round(mae(va, p[va.index]), 2)}
display(pd.DataFrame(resultados).T.sort_values("MAE"))'''),

    ("tarefa",
     "**Olhar a previsão.** Desenhe dezembro de 2024: os pedidos reais, a densa e a ingênua sazonal. Onde a rede "
     "erra mais? (Lembre que a série tem um pico em dezembro que a janela de 14 dias mal enxerga.)",
     r'''dez = slice("2024-12-01", "2024-12-31")
plt.figure(figsize=(10, 3.5)); va[dez].plot(label="real", marker="o"); p_densa[dez].plot(label="densa"); s.shift(7)[dez].plot(label="sazonal 7 dias", ls="--")
plt.legend(); plt.title("Dezembro de 2024"); plt.show()'''),
]
