TITULO = "Séries temporais: entender antes de prever"
MISSAO = (
    "O restaurante parceiro quer prever os **pedidos do dia seguinte** para comprar ingredientes. A série tem 4 anos "
    "de pedidos diários. Antes de qualquer rede, o capítulo 9 ensina a **olhar** a série:\n"
    "- tendência;\n"
    "- sazonalidade (semana e ano);\n"
    "- ruído.\n\n"
    "Também ensina a medir as **linhas de base**: ingênua, ingênua sazonal, média móvel e diferenciação. Uma rede só "
    "vale se ganhar delas."
)
ENTREGA = "o módulo `PKG/series.py` (separação no tempo, MAE e janelas com tf.data) e a tabela de linhas de base no último ano."
LEITURA = [("Chapter 9. Understanding Sequence and Time Series Data", 187)]

PASSOS = [
    ("texto",
     "## Ideia em 30 segundos\n"
     "- **Ingênua:** amanhã = hoje.\n"
     "- **Ingênua sazonal:** amanhã = o mesmo dia da semana passada.\n"
     "- **Média móvel:** suaviza o ruído, mas não enxerga a sazonalidade.\n"
     "- **Diferenciação:** `s(t) - s(t-7)` remove tendência e semana. Você prevê a diferença e soma de volta.\n\n"
     "Sempre separe **no tempo**: treino no passado, validação no futuro."),

    ("arquivo",
     "**O módulo de séries.** Crie `series.py` com:\n"
     "- `separar(s, corte)`: devolve `(treino, validacao)`;\n"
     "- `mae(a, b)`;\n"
     "- `janelas(valores, tamanho, lote=32, embaralhar=True)`: com `tf.data`, devolve pares (janela de `tamanho` "
     "dias → dia seguinte), usando `window`, `flat_map` e `map`.",
     "series.py",
     r'''"""Séries temporais: separação, erro e janelas."""
import numpy as np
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
    return ds.batch(lote).prefetch(tf.data.AUTOTUNE)'''),

    ("tarefa",
     "**Olhar a série.** Carregue `serie_pedidos()` e desenhe:\n"
     "- a série inteira;\n"
     "- uma janela de 5 semanas;\n"
     "- a média por dia da semana;\n"
     "- a média por mês.\n\n"
     "Quais componentes você enxerga?",
     r'''import matplotlib.pyplot as plt
from PKG.series import separar, mae, janelas
s = serie_pedidos()
fig, ax = plt.subplots(2, 2, figsize=(11, 6))
s.plot(ax=ax[0, 0], title="4 anos"); s["2023-03-01":"2023-04-05"].plot(ax=ax[0, 1], marker="o", title="5 semanas")
s.groupby(s.index.dayofweek).mean().plot.bar(ax=ax[1, 0], title="média por dia da semana (0 = segunda)")
s.groupby(s.index.month).mean().plot.bar(ax=ax[1, 1], title="média por mês")
plt.tight_layout(); plt.show()'''),

    ("tarefa",
     "**Linhas de base no último ano.** Separe em `2024-01-01`. Para cada dia da validação, calcule as previsões a "
     "partir da série inteira (sempre olhando só o passado):\n"
     "- ingênua `s.shift(1)`;\n"
     "- ingênua sazonal `s.shift(7)`;\n"
     "- média móvel de 7 dias `s.shift(1).rolling(7).mean()`;\n"
     "- sazonal + média móvel das diferenças: `s.shift(7) + (s - s.shift(7)).shift(1).rolling(7).mean()`.\n\n"
     "Mostre o MAE de cada uma.",
     r'''tr, va = separar(s, "2024-01-01")
previsoes = {"ingênua": s.shift(1), "ingênua sazonal (7 dias)": s.shift(7), "média móvel 7": s.shift(1).rolling(7).mean(),
             "sazonal + média das diferenças": s.shift(7) + (s - s.shift(7)).shift(1).rolling(7).mean()}
base = {nome: round(mae(va, p[va.index]), 2) for nome, p in previsoes.items()}
display(pd.Series(base, name="MAE").sort_values())'''),

    ("tarefa",
     "**Janelas para a rede.** Monte `janelas(tr.values, 14)` e mostre a forma do primeiro lote e uma janela com o "
     "alvo. Confira à mão que o alvo é mesmo o 15º dia daquela sequência.",
     r'''ds = janelas(tr.values, 14, embaralhar=False)
xb, yb = next(iter(ds)); print(xb.shape, yb.shape)
print("janela:", xb[0].numpy(), "-> alvo", yb[0].numpy(), "| conferência:", tr.values[14])'''),
]
