# Estudos — *AI and Machine Learning for Coders* (Laurence Moroney) · trilha prática

> **A melhor forma de estudar um livro técnico é ler e praticar ao mesmo tempo.**
> Aqui a prática vem primeiro. Cada capítulo é uma **missão** curta: você lê só o essencial e treina redes com TensorFlow.

O livro é o guia de TensorFlow para programadores: visão computacional, processamento de linguagem, séries temporais e a implantação dos modelos (TFLite, TF.js, TF Serving), terminando com ética. Aqui tudo roda em **CPU**, com TensorFlow 2.19 e Keras 3, e **sem download de dados**: as imagens, as avaliações em português, as receitas e a série de pedidos são gerados na hora pelo laboratório de IA de um app de comida.

## A trilha (49 passos)

| Cap. | Missão | Você constrói |
|---|---|---|
| 1 | Introdução ao TensorFlow | tensores, `GradientTape` à mão, a mesma regra com Keras |
| 2 | Visão computacional | rede densa nos dígitos, normalização, callback de meta, matriz de confusão |
| 3 | Redes convolucionais | densa × CNN em formas, robustez a deslocamento, aumento de dados, mapas de ativação |
| 4 | tf.data e transferência | pipeline com cache e prefetch, **transferência com 40 exemplos** (0,64 → 0,83) |
| 5 | Linguagem | `TextVectorization`, vocabulário, OOV, preenchimento |
| 6 | Embeddings | sentimento com média de embeddings, sobreajuste, vizinhos, o limite da média |
| 7 | Redes recorrentes | LSTM e bidirecional, acerto por formato (negação e "mas") |
| 8 | Gerar texto | próxima palavra com LSTM, temperatura |
| 9 | Séries temporais | componentes, linhas de base, janelas com tf.data |
| 10 | Redes para sequências | busca da taxa, densa, LSTM e Conv1D contra a sazonal ingênua |
| 11 | Usar os modelos | SavedModel, **TFLite quantizado** (12× menor), API no formato do TF Serving, auditoria por grupo |

## Como usar

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-estudos.txt
.venv\Scripts\python.exe ferramentas\testar_cadernos.py   # opcional: roda o gabarito (0 erros)
```

Abra `praticar/cap01_*.ipynb` no VS Code e escolha o kernel `.venv` (Python 3.12). O [Guia de Estudos (PDF)](Guia_de_Estudos.pdf) mostra o mapa e a rotina.

## Direitos autorais

O livro **não** está neste repositório. Use a sua própria cópia.
As missões, os cadernos, os dados fictícios, os scripts e o guia são autorais, sob licença [MIT](LICENSE).
