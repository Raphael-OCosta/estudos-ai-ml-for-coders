TITULO = "Processamento de linguagem: palavras viram números"
MISSAO = (
    "O Rango recebe milhares de avaliações por dia, e a rede só entende números. Neste capítulo você transforma "
    "texto em sequências:\n"
    "- **tokenização** (cada palavra vira um índice);\n"
    "- **vocabulário** limitado;\n"
    "- o token de **fora do vocabulário** (OOV);\n"
    "- **preenchimento e corte** (*padding*) para que todas as frases tenham o mesmo tamanho.\n\n"
    "As avaliações têm três formatos: simples, com **negação** e com \"**mas**\". Eles vão importar nos próximos "
    "capítulos."
)
ENTREGA = "o módulo `PKG/texto.py` (vetorizador, formato da frase e separação treino/teste) e as avaliações prontas como sequências."
LEITURA = [("Chapter 5. Introduction to Natural Language Processing", 109)]

PASSOS = [
    ("texto",
     "## Ideia em 30 segundos\n"
     "`keras.layers.TextVectorization` faz tudo de uma vez:\n"
     "- padroniza (minúsculas, sem pontuação);\n"
     "- separa as palavras;\n"
     "- monta o vocabulário com `adapt` (só no **treino**);\n"
     "- converte em índices.\n\n"
     "O índice 0 é o preenchimento e o 1 é o `[UNK]`, para palavras desconhecidas."),

    ("arquivo",
     "**O módulo de texto.** Crie `texto.py` com:\n"
     "- `vetorizador(textos, max_tokens=200, comprimento=12)`: devolve um `TextVectorization` adaptado aos "
     "textos;\n"
     "- `formato(texto)`: devolve `\"mas\"` quando a frase tem \", mas \", `\"negacao\"` quando tem \"não\" e "
     "`\"simples\"` nos outros casos;\n"
     "- `separar(df, frac_teste=.25, semente=0)`: embaralha e separa;\n"
     "- `entrada(textos)`: converte uma lista ou coluna de textos no tensor de strings com forma (n, 1) que os "
     "modelos dos próximos capítulos recebem (o Keras 3 não aceita arrays `object` do pandas).",
     "texto.py",
     r'''"""Texto para números."""
import numpy as np
import tensorflow as tf
from tensorflow import keras


def vetorizador(textos, max_tokens=200, comprimento=12):
    v = keras.layers.TextVectorization(max_tokens=max_tokens, output_sequence_length=comprimento)
    v.adapt(np.asarray(textos))
    return v


def formato(texto):
    if ", mas " in texto:
        return "mas"
    return "negacao" if "não " in texto else "simples"


def separar(df, frac_teste=.25, semente=0):
    df = df.sample(frac=1, random_state=semente).reset_index(drop=True)
    corte = int(len(df) * (1 - frac_teste))
    return df.iloc[:corte], df.iloc[corte:]


def entrada(textos):
    return tf.constant([str(t) for t in textos])[:, None]'''),

    ("tarefa",
     "**Conhecer os dados.** Carregue `avaliacoes()` e mostre 6 exemplos com o formato de cada um, a proporção de "
     "positivas e a distribuição dos formatos. Mostre também a frase mais longa em palavras.",
     r'''from PKG.base import semente, keras, tf
from PKG.texto import vetorizador, formato, separar
df = avaliacoes(); df["formato"] = df.texto.map(formato)
display(df.sample(6, random_state=1))
print("positivas:", round(df.rotulo.mean(), 3)); print(df.formato.value_counts(normalize=True).round(3).to_dict())
print("mais longa:", df.texto.str.split().str.len().max(), "palavras")'''),

    ("tarefa",
     "**Tokenizar.** Separe treino e teste e adapte um vetorizador **só no treino**. Mostre o tamanho do vocabulário, "
     "as 15 primeiras palavras (as mais frequentes) e as sequências de 3 frases.",
     r'''tr, te = separar(df)
vet = vetorizador(tr.texto)
voc = vet.get_vocabulary(); print("vocabulário:", len(voc)); print(voc[:15])
for t in tr.texto.head(3):
    print(t, "->", vet([t]).numpy()[0])'''),

    ("tarefa",
     "**Fora do vocabulário e corte.** Vetorize uma frase com palavras novas (\"a feijoada estava divina\") e veja os "
     "1 do `[UNK]`. Depois crie um vetorizador com `comprimento=5` e mostre o que acontece com uma frase longa com "
     "\"mas\": que parte se perde?",
     r'''print(vet(["a feijoada estava divina"]).numpy()[0])
curto = vetorizador(tr.texto, comprimento=5)
frase = tr.texto[tr.formato == "mas"].iloc[0]
print(frase, "->", curto([frase]).numpy()[0], "->", " ".join(curto.get_vocabulary()[i] for i in curto([frase]).numpy()[0] if i))'''),
]
