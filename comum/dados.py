"""Dados fictícios da trilha AI and ML for Coders (Rango Labs).

Tudo é gerado na hora, sem download:
- formas(): imagens 32x32 de formas geométricas (visão computacional e CNN);
- digitos(): os dígitos 8x8 que vêm com o scikit-learn;
- avaliacoes(): avaliações curtas de restaurantes em português, em que a ordem e a negação importam;
- receitas(): um pequeno corpus de instruções de receita (geração de texto);
- serie_pedidos(): pedidos diários com tendência, sazonalidade semanal e anual e ruído.
"""
import numpy as np
import pandas as pd

CLASSES_FORMAS = ["circulo", "quadrado", "triangulo"]
CLASSES_NOVAS = ["cruz", "anel"]


def _desenhar(nome, tam, r):
    yy, xx = np.mgrid[:tam, :tam]
    cx, cy = r.uniform(tam * .3, tam * .7, 2)
    raio = r.uniform(tam * .15, tam * .28)
    if nome == "circulo":
        m = (xx - cx) ** 2 + (yy - cy) ** 2 <= raio ** 2
    elif nome == "anel":
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        m = (d <= raio) & (d >= raio * .55)
    elif nome == "quadrado":
        ang = r.uniform(0, np.pi / 2)
        u = (xx - cx) * np.cos(ang) + (yy - cy) * np.sin(ang)
        v = -(xx - cx) * np.sin(ang) + (yy - cy) * np.cos(ang)
        m = (np.abs(u) <= raio * .85) & (np.abs(v) <= raio * .85)
    elif nome == "triangulo":
        ang = r.uniform(0, 2 * np.pi)
        pts = [(cx + raio * 1.1 * np.cos(ang + k * 2 * np.pi / 3), cy + raio * 1.1 * np.sin(ang + k * 2 * np.pi / 3)) for k in range(3)]
        m = np.ones((tam, tam), bool)
        for k in range(3):
            (x1, y1), (x2, y2) = pts[k], pts[(k + 1) % 3]
            lado = (x2 - x1) * (yy - y1) - (y2 - y1) * (xx - x1)
            ref = (x2 - x1) * (cy - y1) - (y2 - y1) * (cx - x1)
            m &= lado * ref >= 0
    elif nome == "cruz":
        ang = r.uniform(0, np.pi / 2)
        u = (xx - cx) * np.cos(ang) + (yy - cy) * np.sin(ang)
        v = -(xx - cx) * np.sin(ang) + (yy - cy) * np.cos(ang)
        m = ((np.abs(u) <= raio) & (np.abs(v) <= raio * .3)) | ((np.abs(v) <= raio) & (np.abs(u) <= raio * .3))
    else:
        raise ValueError(nome)
    img = m * r.uniform(.6, 1.0) + r.normal(0, .12, (tam, tam))
    return np.clip(img, 0, 1)


def formas(n=6000, classes=CLASSES_FORMAS, tam=32, semente=0):
    """Devolve (X, y): X com forma (n, tam, tam, 1) em float32 e y com o índice da classe."""
    r = np.random.default_rng(semente)
    y = r.integers(0, len(classes), n)
    X = np.stack([_desenhar(classes[k], tam, r) for k in y])[..., None].astype("float32")
    return X, y


def digitos():
    """Os 1.797 dígitos 8x8 do scikit-learn, em [0, 1]."""
    from sklearn.datasets import load_digits
    d = load_digits()
    return (d.images / 16.0).astype("float32"), d.target


POSITIVOS = ["boa", "saborosa", "quente", "caprichada", "deliciosa", "rápida", "perfeita", "ótima", "fresca", "honesta"]
NEGATIVOS = ["fria", "sem graça", "atrasada", "salgada", "ruim", "péssima", "murcha", "gordurosa", "cara", "errada"]
ASSUNTOS = ["a comida", "a pizza", "a entrega", "a marmita", "a sobremesa", "a porção", "a salada", "a lasanha"]


def _frase(r):
    pos = r.random() < .5
    adj = r.choice(POSITIVOS if pos else NEGATIVOS)
    neg = r.random() < .35
    texto = f"{r.choice(ASSUNTOS)} {'não ' if neg else ''}estava {adj}"
    return texto, int(pos != neg)


def avaliacoes(n=8000, semente=0):
    """Avaliações com rótulo 1 (positiva) ou 0 (negativa).

    Três formatos: frase simples, frase com negação ("não estava boa") e duas frases ligadas por "mas", em que vale a
    segunda ("estava fria, mas estava saborosa" é positiva). Um modelo de saco de palavras erra boa parte das duas
    últimas; um modelo que lê em ordem acerta.
    """
    r = np.random.default_rng(semente)
    textos, rotulos = [], []
    for _ in range(n):
        if r.random() < .4:
            (a, _), (b, rb) = _frase(r), _frase(r)
            textos.append(f"{a}, mas {b.split(' ', 2)[2] if r.random() < .5 else b}")
            rotulos.append(rb)
        else:
            t, rt = _frase(r)
            textos.append(t)
            rotulos.append(rt)
    return pd.DataFrame({"texto": textos, "rotulo": rotulos})


_ACOES = ["misture", "bata", "aqueça", "adicione", "mexa", "asse", "corte", "tempere", "cozinhe", "reserve"]
_INGREDIENTES = ["a farinha", "o ovo", "o leite", "a manteiga", "o açúcar", "a cebola", "o alho", "o tomate", "o arroz", "o queijo"]
_FINAIS = ["por dez minutos", "em fogo baixo", "até dourar", "com cuidado", "até ficar cremoso", "em forno médio"]


def receitas(n=3000, semente=0):
    """Instruções curtas de receita, uma por linha, com uma gramática pequena."""
    r = np.random.default_rng(semente)
    linhas = []
    for _ in range(n):
        frase = f"{r.choice(_ACOES)} {r.choice(_INGREDIENTES)}"
        if r.random() < .6:
            frase += f" com {r.choice(_INGREDIENTES)}"
        frase += f" {r.choice(_FINAIS)}"
        linhas.append(frase)
    return linhas


def serie_pedidos(dias=1461, semente=0, inicio="2021-01-01"):
    """Pedidos diários de um restaurante: tendência, semana (fim de semana forte), ano (dezembro forte) e ruído."""
    r = np.random.default_rng(semente)
    t = np.arange(dias)
    datas = pd.date_range(inicio, periods=dias, freq="D")
    tendencia = 120 + 0.05 * t
    semanal = np.array([-15, -12, -8, 0, 18, 30, 10])[datas.dayofweek]
    anual = 12 * np.sin(2 * np.pi * (datas.dayofyear - 80) / 365.25) + 15 * (datas.month == 12)
    ruido = r.normal(0, 6, dias)
    return pd.Series(np.round(tendencia + semanal + anual + ruido, 1), index=datas, name="pedidos")
