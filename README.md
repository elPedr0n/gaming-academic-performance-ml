# Predição do conceito acadêmico a partir de hábitos de jogo, estudo e sono

Trabalho prático de INF01017 (Aprendizado de Máquina, UFRGS). O objetivo é prever o conceito de um estudante (A ≥ 90, B ≥ 75, C ≥ 60, D < 60) a partir de 8000 registros do dataset *Gaming vs Academic Performance*, tratando o problema como classificação em 4 classes com **F1 macro** como métrica principal.

| Parte | Notebook | Situação |
|---|---|---|
| T1: EDA e spot-checking de 7 algoritmos | `Trabalho_Machine_Learning.ipynb` | entregue |
| T2: otimização, comparação e interpretação dos 3 melhores | `T2_Otimizacao.ipynb` | em andamento (prazo 29/11/2026) |

## Arquivos

- `Gaming_Academic_Performance_updated.csv`: dataset original.
- `Gaming_Academic_Performance_limpo.csv`: dataset limpo e codificado, gerado pelo notebook do T1 e usado pelo T2.
- `resultados_spotcheck.csv`: resultados do spot-checking do T1 (7 modelos × 50 execuções × 5 métricas).
- `resultados_t2/`: resultados de cada modelo otimizado no T2 (`<modelo>_teste.csv` com as previsões no teste e `<modelo>_resumo.json` com hiperparâmetros e métricas).
- `eda/`: análise exploratória detalhada (`EDA.md`, `RESUMO_EDA.md`, figuras e o script `gerar_eda.py`).

## Como rodar

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/jupyter nbconvert --to notebook --execute --inplace T2_Otimizacao.ipynb   # ou abra no VS Code / Jupyter
```

## T2: como plugar o seu modelo

Cada integrante cuida de um modelo: **LightGBM** (seção 1, pronta), **Regressão Logística** (seção 2) e **SVM RBF** (seção 3).

A **seção 0 é o protocolo comum e não deve ser alterada** sem combinar com o grupo. Ela define a mesma divisão dos dados (80% treino, 20% teste, estratificada, `SEED = 6767`), a mesma validação cruzada de 5 folds, a mesma métrica e o mesmo orçamento de busca (`N_TRIALS = 100`, Optuna com TPE). Sem isso, a comparação no teste não vale.

Na sua seção:

1. Preencha `espaco_<modelo>(trial)` com o espaço de busca e mude `EXECUTAR_<MODELO> = True`. A função `criar_<modelo>()` já está pronta: chamada sem argumentos, ela devolve o modelo padrão do T1 (o baseline).
2. Escreva em markdown a tabela do espaço de busca com a justificativa de cada faixa (veja a seção 1 como exemplo).
3. Rode a seção 0 e a sua seção. A função `otimizar_e_avaliar` faz o baseline, a busca, os gráficos, o modelo final no teste e salva os arquivos em `resultados_t2/`.
4. Escreva a análise no fim da sua seção.
5. Rode a seção 4 para ver a comparação com os modelos que já têm resultados.

Você **não** precisa rodar as seções dos outros: a seção 4 só lê os arquivos de `resultados_t2/`.

## Fluxo no Git (importante)

Notebooks são JSON, e quando duas pessoas editam o mesmo notebook em paralelo, um merge pode apagar as células do outro sem aviso. Isso já aconteceu no T1 com a introdução e a discussão. Para evitar:

- Antes de começar: `git pull`.
- Edite **só a sua seção**.
- Ao terminar: commite o notebook **e** os dois arquivos de `resultados_t2/` do seu modelo, e faça `git push` logo, avisando o grupo.
- Se o push for recusado porque alguém commitou antes: **não** resolva o conflito escolhendo a sua versão inteira do notebook. Faça `git pull` e confira se as seções dos outros continuam lá.
