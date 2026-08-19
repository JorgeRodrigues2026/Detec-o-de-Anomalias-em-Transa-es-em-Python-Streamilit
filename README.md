# 💳 Detecção de Fraudes em Cartões de Crédito

Projeto desenvolvido com **finalidade didática** para estudar conceitos de **Machine Learning aplicado à detecção de transações fraudulentas**.

O projeto utiliza um conjunto de dados de transações de cartões de crédito e explora diferentes técnicas de classificação, avaliação de modelos, tratamento de classes desbalanceadas, otimização de hiperparâmetros e interpretação de modelos.

> ⚠️ **Aviso:** este projeto possui finalidade exclusivamente educacional. Os modelos apresentados não devem ser utilizados diretamente em sistemas reais de prevenção a fraudes sem validação, tratamento adequado dos dados, monitoramento e testes em ambiente de produção.

---

## 🎯 Objetivo

O objetivo principal é estudar, na prática, como um modelo de Machine Learning pode ser utilizado para classificar uma transação como:

- **0 → Transação legítima**
- **1 → Transação fraudulenta**

Além da criação dos modelos, o projeto busca compreender os principais desafios envolvidos em problemas de classificação com **classes altamente desbalanceadas**.

---

## 📚 Conteúdos estudados

Durante o desenvolvimento do projeto são abordados conceitos como:

- Análise inicial de dados;
- Variáveis preditoras (**features**);
- Variável alvo (**target**);
- Pré-processamento;
- Transformação logarítmica;
- Padronização dos dados;
- Separação entre treinamento e teste;
- Regressão Logística;
- Random Forest;
- XGBoost;
- Matriz de classificação;
- Precision;
- Recall;
- F1-Score;
- Curva ROC;
- AUC;
- Curva Precision-Recall;
- Ajuste de threshold;
- Desbalanceamento de classes;
- Undersampling;
- SMOTE;
- Importância das variáveis;
- GridSearchCV;
- SHAP;
- Explicabilidade de modelos de Machine Learning.

---

## 🗂️ Dataset

O projeto utiliza o dataset público de **detecção de fraudes em cartões de crédito**, disponibilizado pelo TensorFlow.

O arquivo contém informações de transações e uma variável denominada `Class`, que indica se determinada transação foi considerada legítima ou fraudulenta.

A variável alvo possui:

```text
0 = transação legítima
1 = transação fraudulenta
```

O dataset pode ser carregado diretamente pelo código através da URL utilizada no projeto.

---

## 🔎 Estrutura do projeto

O desenvolvimento segue aproximadamente o seguinte fluxo:

```text
Dataset
   │
   ▼
Análise dos dados
   │
   ▼
Pré-processamento
   │
   ▼
Separação entre X e y
   │
   ▼
Treino / Teste
   │
   ├───────────────┐
   ▼               ▼
Regressão      Random Forest
Logística           │
   │                │
   └───────┬────────┘
           ▼
        XGBoost
           │
           ▼
      Avaliação
           │
     ┌─────┴─────┐
     ▼           ▼
   ROC/AUC   Precision-Recall
     │
     ▼
  Threshold
     │
     ▼
Balanceamento
     │
 ┌───┴────────┐
 ▼            ▼
SMOTE    Undersampling
     │
     ▼
Otimização
GridSearchCV
     │
     ▼
Interpretabilidade
     │
     ▼
    SHAP
```

---

## 🧹 Pré-processamento

Uma das primeiras etapas consiste em preparar os dados para utilização pelos modelos.

### Transformação logarítmica

A variável `Amount`, que representa o valor da transação, pode apresentar uma distribuição bastante assimétrica.

Por isso, é criada uma nova variável:

```python
df["Amount_log"] = np.log1p(df["Amount"])
```

A transformação `log1p(x)` corresponde a:

```text
log(1 + x)
```

Essa transformação pode ajudar a reduzir o efeito de valores muito elevados.

---

## 📊 Separação entre features e target

As variáveis utilizadas para realizar as previsões são armazenadas em `X`:

```python
X = df.drop("Class", axis=1)
```

Já a variável que queremos prever é armazenada em `y`:

```python
y = df["Class"]
```

Assim:

```text
X → informações utilizadas para realizar a previsão

y → resultado que queremos prever
```

---

## ✂️ Treinamento e teste

Os dados são divididos em dois conjuntos:

```text
70% → treinamento
30% → teste
```

A divisão utiliza `stratify=y` para preservar aproximadamente a proporção entre transações legítimas e fraudulentas nos dois conjuntos.

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    stratify=y,
    random_state=42
)
```

O conjunto de teste é mantido separado para avaliar o comportamento do modelo diante de dados que não foram utilizados diretamente no treinamento.

---

# 🤖 Modelos utilizados

## 1. Regressão Logística

A Regressão Logística é utilizada como um dos primeiros modelos de classificação.

Neste projeto:

```text
0 → legítima
1 → fraude
```

O modelo também permite obter probabilidades por meio de:

```python
predict_proba()
```

Essas probabilidades são utilizadas posteriormente para construir a Curva ROC, calcular AUC e experimentar diferentes thresholds.

---

## 2. Random Forest

O Random Forest é um modelo baseado em um conjunto de árvores de decisão.

Neste projeto, ele é utilizado como uma alternativa à Regressão Logística para comparar diferentes abordagens de classificação.

Também é utilizado:

```python
class_weight="balanced"
```

como uma estratégia para lidar com o desbalanceamento entre as classes.

---

## 3. XGBoost

O XGBoost é outro algoritmo baseado em árvores de decisão e é utilizado como um dos principais modelos do projeto.

O parâmetro:

```python
scale_pos_weight
```

é utilizado para atribuir maior peso à classe minoritária.

O valor é calculado a partir da proporção entre a quantidade de transações legítimas e fraudulentas no conjunto de treinamento.

---

# ⚖️ Desbalanceamento das classes

Um dos principais desafios deste projeto é o **desbalanceamento das classes**.

Em problemas de fraude, normalmente existem muitas transações legítimas e relativamente poucas transações fraudulentas.

Por exemplo:

```text
████████████████████████████████████████  Legítimas

█                                         Fraudes
```

Isso torna algumas métricas tradicionais menos intuitivas.

Um modelo poderia obter uma acurácia aparentemente muito alta simplesmente classificando quase todas as transações como legítimas.

Por isso, neste projeto são estudadas outras métricas, principalmente:

- Precision;
- Recall;
- F1-Score;
- ROC-AUC;
- Precision-Recall.

---

# 🔄 Técnicas de balanceamento

## Undersampling

No undersampling, reduzimos a quantidade de exemplos da classe majoritária.

Neste projeto, uma quantidade de transações legítimas equivalente à quantidade de fraudes é selecionada.

```python
fraudes = df[df["Class"] == 1]

normais = df[
    df["Class"] == 0
].sample(
    n=len(fraudes),
    random_state=42
)
```

A ideia é criar um conjunto de dados mais equilibrado entre as duas classes.

---

## SMOTE

Outra técnica estudada é o **SMOTE — Synthetic Minority Over-sampling Technique**.

Em vez de simplesmente duplicar exemplos existentes, o SMOTE cria exemplos sintéticos da classe minoritária.

O objetivo é aumentar a representação da classe de fraude durante o treinamento.

Um ponto importante do projeto é que técnicas como SMOTE devem ser aplicadas ao **conjunto de treinamento**, e não ao conjunto de teste.

---

# 📈 Avaliação dos modelos

## Classification Report

O projeto utiliza:

```python
classification_report()
```

para analisar métricas como:

- Precision;
- Recall;
- F1-Score;
- Support.

### Precision

Responde aproximadamente:

> Entre as transações que o modelo classificou como fraude, quantas realmente eram fraude?

### Recall

Responde:

> Entre todas as fraudes existentes, quantas o modelo conseguiu encontrar?

No contexto de detecção de fraude, o Recall é especialmente importante porque perder uma fraude pode ser um problema relevante.

---

# 📉 Curva ROC

O projeto também utiliza a **Curva ROC**.

Ela relaciona:

```text
True Positive Rate (TPR)
```

com:

```text
False Positive Rate (FPR)
```

para diferentes thresholds.

A curva permite analisar o comportamento do classificador além de um único ponto de decisão.

---

# 📊 AUC

A **AUC — Area Under the Curve** representa a área sob a Curva ROC.

De forma geral:

```text
AUC próxima de 1 → melhor capacidade de separação

AUC próxima de 0,5 → comportamento semelhante ao aleatório
```

A AUC é utilizada no projeto para comparar a capacidade dos modelos de distinguir as duas classes.

---

# 📐 Precision-Recall Curve

Também é utilizada a Curva Precision-Recall.

Essa análise é particularmente interessante em problemas nos quais existe uma diferença muito grande entre a quantidade de exemplos das classes.

A curva permite observar a relação entre:

```text
Precision
    ↕
Recall
```

conforme o threshold é alterado.

---

# 🎚️ Threshold

Um classificador probabilístico não precisa necessariamente utilizar `0.5` como limite de decisão.

Por exemplo:

```python
threshold = 0.30

y_pred_custom = (
    y_probs_logistic >= threshold
).astype(int)
```

Nesse caso:

```text
probabilidade >= 0.30 → fraude

probabilidade < 0.30 → legítima
```

Alterar o threshold permite estudar o equilíbrio entre encontrar mais fraudes e gerar mais falsos positivos.

---

# 🔍 Importância das variáveis

No XGBoost, o projeto analisa:

```python
xgb.feature_importances_
```

Esse recurso permite observar quais variáveis tiveram maior importância dentro do modelo.

A informação é apresentada também por meio de um gráfico.

Isso ajuda a responder uma pergunta importante:

> "Quais características dos dados foram mais utilizadas pelo modelo?"

---

# ⚙️ GridSearchCV

O projeto também utiliza `GridSearchCV` para estudar **otimização de hiperparâmetros**.

Neste exemplo são testadas diferentes combinações de:

```python
max_depth
n_estimators
```

O processo avalia diferentes configurações e busca aquela que apresenta o melhor resultado de acordo com a métrica escolhida.

Neste projeto, o:

```python
scoring="recall"
```

é utilizado para dar prioridade ao Recall.

---

# 🧠 SHAP

Por fim, o projeto aborda **interpretabilidade de modelos de Machine Learning** utilizando SHAP.

SHAP pode ser utilizado para investigar como as variáveis contribuíram para as previsões do modelo.

A ideia é sair de:

> "O modelo disse que é fraude."

para uma pergunta mais interessante:

> "Por que o modelo chegou a essa conclusão?"

Essa etapa introduz o conceito de **Explainable AI (XAI)**.

---

# 🛠️ Tecnologias utilizadas

- **Python**
- **Pandas**
- **NumPy**
- **Scikit-learn**
- **imbalanced-learn**
- **XGBoost**
- **SHAP**
- **Matplotlib**
- **Jupyter Notebook**

---

# 📁 Estrutura sugerida

```text
Analise-Fraude-Cartao/
│
├── notebook.ipynb
├── README.md
└── requirements.txt
```

O notebook contém a implementação prática dos conceitos estudados.

---

# 🚀 Como executar

Clone o repositório:

```bash
git clone URL_DO_SEU_REPOSITORIO
```

Entre na pasta:

```bash
cd Analise-Fraude-Cartao
```

Instale as dependências:

```bash
pip install pandas numpy matplotlib scikit-learn imbalanced-learn xgboost shap jupyter
```

Execute o Jupyter Notebook:

```bash
jupyter notebook
```

Depois, abra o arquivo `.ipynb`.

---

# 🎓 Finalidade educacional

Este projeto foi desenvolvido principalmente como **material de estudo e prática de Machine Learning**.

O objetivo não é construir um sistema comercial de detecção de fraudes, mas compreender, através de um problema realista, como funciona um fluxo de Machine Learning:

```text
Dados
  ↓
Pré-processamento
  ↓
Treinamento
  ↓
Predição
  ↓
Avaliação
  ↓
Balanceamento
  ↓
Comparação de modelos
  ↓
Otimização
  ↓
Interpretabilidade
```

O projeto também serve como exercício para compreender as limitações de modelos de classificação quando existe **forte desbalanceamento entre as classes**.

---

# 📌 Principais aprendizados

Ao final do projeto, os principais conceitos explorados são:

- Como preparar dados para Machine Learning;
- Como separar features e target;
- Como dividir dados em treinamento e teste;
- Como treinar modelos de classificação;
- Como interpretar Precision, Recall e F1-Score;
- Como utilizar ROC e AUC;
- Como utilizar Precision-Recall;
- Como modificar o threshold de classificação;
- Como lidar com classes desbalanceadas;
- Como utilizar Undersampling;
- Como utilizar SMOTE;
- Como comparar diferentes algoritmos;
- Como otimizar hiperparâmetros;
- Como analisar a importância das variáveis;
- Como introduzir técnicas de interpretabilidade como SHAP.

---

## ⚠️ Observação

Os resultados obtidos neste projeto dependem do dataset, da preparação dos dados, dos parâmetros utilizados e da estratégia de avaliação.

Portanto, os resultados apresentados devem ser interpretados como **resultados experimentais para fins de aprendizado**, e não como evidência de que um modelo estaria pronto para utilização em um sistema real de prevenção a fraudes.