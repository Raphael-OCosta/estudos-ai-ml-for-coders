TITULO = "Usar os modelos: TFLite, serving e IA responsável"
MISSAO = (
    "A Parte II do livro leva os modelos para fora do notebook:\n"
    "- **TensorFlow Lite**, para o celular do entregador (caps. 12 a 14);\n"
    "- **TensorFlow.js**, no navegador (caps. 15 a 18);\n"
    "- **TensorFlow Serving**, no servidor (cap. 19);\n"
    "- **ética, justiça e privacidade** (cap. 20).\n\n"
    "Aqui, sem Android, iOS nem Docker, você faz o essencial de cada um: exporta, converte para TFLite com e sem "
    "**quantização**, roda com o interpretador, serve por uma API e audita o modelo **por grupo**, como pede o "
    "cap. 20."
)
ENTREGA = "o módulo `PKG/implantar.py` (exportar, converter para TFLite, prever com o interpretador e API) e o relatório de tamanho, acerto e justiça."
LEITURA = [("Chapter 12. An Introduction to TensorFlow Lite", 239), ("Chapter 15. An Introduction to TensorFlow.js", 287),
           ("Chapter 19. Deployment with TensorFlow Serving", 351), ("Chapter 20. AI Ethics, Fairness, and Privacy", 363)]

PASSOS = [
    ("texto",
     "## Ideia em 30 segundos\n"
     "- **SavedModel:** o formato universal de exportação (é o que o TF Serving e o conversor leem).\n"
     "- **TFLite:** um arquivo `.tflite` compacto. Com `optimizations=[tf.lite.Optimize.DEFAULT]`, os pesos viram "
     "inteiros de 8 bits: cerca de 4 vezes menor, quase sem perder acerto.\n"
     "- **Justiça:** um acerto geral alto pode esconder um grupo mal atendido. Sempre meça por fatia."),

    ("arquivo",
     "**Implantação.** Crie `implantar.py` com:\n"
     "- `exportar(modelo, pasta)`: `modelo.export(pasta)` (SavedModel);\n"
     "- `para_tflite(pasta_savedmodel, arquivo, quantizar=False)`: converte e grava; devolve o tamanho em KB;\n"
     "- `prever_tflite(arquivo, X)`: roda o `tf.lite.Interpreter` exemplo a exemplo e devolve as saídas empilhadas;\n"
     "- `criar_api(modelo)`: um Flask com `POST /v1/models/formas:predict` que recebe `{\"instances\": [...]}` e "
     "devolve `{\"predictions\": [...]}`, o mesmo formato REST do TF Serving.",
     "implantar.py",
     r'''"""Exportação, TFLite e uma API no formato do TF Serving."""
import os

import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, request


def exportar(modelo, pasta):
    modelo.export(pasta, verbose=False)
    return pasta


def para_tflite(pasta_savedmodel, arquivo, quantizar=False):
    conv = tf.lite.TFLiteConverter.from_saved_model(pasta_savedmodel)
    if quantizar:
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
    with open(arquivo, "wb") as f:
        f.write(conv.convert())
    return round(os.path.getsize(arquivo) / 1024, 1)


def prever_tflite(arquivo, X):
    it = tf.lite.Interpreter(model_path=arquivo)
    it.allocate_tensors()
    ent, sai = it.get_input_details()[0], it.get_output_details()[0]
    saidas = []
    for x in X:
        it.set_tensor(ent["index"], x[None].astype(ent["dtype"]))
        it.invoke()
        saidas.append(it.get_tensor(sai["index"])[0])
    return np.stack(saidas)


def criar_api(modelo):
    app = Flask(__name__)

    @app.post("/v1/models/formas:predict")
    def prever():
        corpo = request.get_json(silent=True) or {}
        if "instances" not in corpo:
            return jsonify(error="envie {\"instances\": [...]}"), 400
        X = np.asarray(corpo["instances"], "float32")
        return jsonify(predictions=modelo.predict(X, verbose=0).round(4).tolist())

    return app'''),

    ("tarefa",
     "**Exportar e converter.** Carregue a CNN salva no cap. 4 (`../saidas/cnn_formas.keras`; se não existir, treine "
     "uma CNN de 3 formas por 8 épocas). Exporte como SavedModel e converta para TFLite **sem** e **com** "
     "quantização. Compare os tamanhos com o arquivo `.keras`.",
     r'''from pathlib import Path
from PKG.base import semente, keras, tf
from PKG.visao import cnn
from PKG.implantar import exportar, para_tflite, prever_tflite, criar_api
Xte, yte = formas(1000, semente=1)
if Path("../saidas/cnn_formas.keras").exists():
    modelo = keras.models.load_model("../saidas/cnn_formas.keras")
else:
    Xtr, ytr = formas(3000, semente=0); semente(0); modelo = cnn((32, 32, 1), 3)
    modelo.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"]); modelo.fit(Xtr, ytr, epochs=8, verbose=0)
    modelo.save("../saidas/cnn_formas.keras")
exportar(modelo, "../saidas/savedmodel_formas")
print(".keras:", round(Path("../saidas/cnn_formas.keras").stat().st_size / 1024, 1), "KB")
print("tflite:", para_tflite("../saidas/savedmodel_formas", "../saidas/formas.tflite"), "KB")
print("tflite quantizado:", para_tflite("../saidas/savedmodel_formas", "../saidas/formas_q8.tflite", quantizar=True), "KB")'''),

    ("tarefa",
     "**O interpretador.** Preveja as 1.000 imagens de teste com o Keras e com os dois `.tflite`. Compare o acerto e "
     "a fração de previsões em que o quantizado **discorda** do original.",
     r'''p_keras = modelo.predict(Xte, verbose=0).argmax(1)
p_lite = prever_tflite("../saidas/formas.tflite", Xte).argmax(1); p_q8 = prever_tflite("../saidas/formas_q8.tflite", Xte).argmax(1)
for nome, p in [("keras", p_keras), ("tflite", p_lite), ("tflite quantizado", p_q8)]:
    print(f"{nome:<18} acerto {np.mean(p == yte):.3f}")
print("discordância quantizado × original:", f"{np.mean(p_q8 != p_keras):.2%}")'''),

    ("tarefa",
     "**Servir.** Crie a API e, pelo `test_client`, mande 3 imagens no formato do TF Serving. Converta as "
     "probabilidades no nome da forma. Mande também um corpo sem `instances` e confira o 400.",
     r'''cli = criar_api(modelo).test_client()
r = cli.post("/v1/models/formas:predict", json={"instances": Xte[:3].tolist()})
print([CLASSES_FORMAS[int(np.argmax(p))] for p in r.get_json()["predictions"]], "| real:", [CLASSES_FORMAS[k] for k in yte[:3]])
print(cli.post("/v1/models/formas:predict", json={"dados": []}).status_code)'''),

    ("tarefa",
     "**Auditoria por grupo (cap. 20).** O acerto geral esconde diferenças? Meça o acerto da CNN por classe e por "
     "**tamanho** da forma (a soma dos pixels claros, em tercis). Depois faça o mesmo para o modelo de sentimento: "
     "treine rapidamente o `modelo_media` do cap. 6 e meça o acerto por **assunto** da avaliação (a primeira palavra "
     "depois do artigo: comida, pizza, entrega...). Algum grupo fica para trás?",
     r'''tamanho = pd.qcut((Xte[..., 0] > .5).sum(axis=(1, 2)), 3, labels=["pequena", "média", "grande"])
certo = pd.Series(p_keras == yte)
print("por classe:", certo.groupby(pd.Series(yte).map(dict(enumerate(CLASSES_FORMAS)))).mean().round(3).to_dict())
print("por tamanho:", certo.groupby(tamanho, observed=True).mean().round(3).to_dict())
from PKG.texto import vetorizador, formato, separar, entrada
from PKG.sentimento import modelo_media
df = avaliacoes(); df["formato"] = df.texto.map(formato); df["assunto"] = df.texto.str.split().str[1]; tr, te = separar(df)
vet = vetorizador(tr.texto); semente(0); sm = modelo_media(vet)
sm.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"]); sm.fit(entrada(tr.texto), tr.rotulo, epochs=10, batch_size=64, verbose=0)
ok = (sm.predict(entrada(te.texto), verbose=0).ravel() > .5) == te.rotulo.to_numpy()
print("sentimento por assunto:", pd.Series(ok, index=te.index).groupby(te.assunto).mean().round(3).to_dict())
print("sentimento por formato:", pd.Series(ok, index=te.index).groupby(te.formato).mean().round(3).to_dict())'''),
]
