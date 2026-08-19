# ============================================================
# 1. IMPORTAÇÃO DAS BIBLIOTECAS
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Pré-processamento
from sklearn.preprocessing import StandardScaler

# Separação dos dados
from sklearn.model_selection import train_test_split, GridSearchCV

# Modelos
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# Pipeline
from sklearn.pipeline import Pipeline

# Métricas
from sklearn.metrics import (
    classification_report,
    roc_curve,
    roc_auc_score,
    precision_recall_curve
)

# Balanceamento de classes
from imblearn.over_sampling import SMOTE

# Explicabilidade
import shap


# ============================================================
# 2. CARREGAMENTO DO CONJUNTO DE DADOS
# ============================================================

# Dataset público de transações de cartão de crédito.
#
# A coluna "Class" representa a variável alvo:
# 0 = transação legítima
# 1 = transação fraudulenta

url = (
    "https://storage.googleapis.com/download.tensorflow.org/"
    "data/creditcard.csv"
)

# Carrega o CSV diretamente da internet
df = pd.read_csv(url)


# Exibe as primeiras linhas
print("\n===== PRIMEIRAS LINHAS =====")
print(df.head())


# ============================================================
# 3. ANÁLISE INICIAL DOS DADOS
# ============================================================

print("\n===== INFORMAÇÕES DO DATASET =====")
print(df.info())


# Verifica a quantidade de registros de cada classe
print("\n===== QUANTIDADE POR CLASSE =====")
print(df["Class"].value_counts())


# Mostra a proporção de cada classe
print("\n===== PROPORÇÃO DAS CLASSES =====")
print(df["Class"].value_counts(normalize=True))


# Verifica se existem valores ausentes
print("\n===== VALORES AUSENTES =====")
print(df.isnull().sum().sum())


# ============================================================
# 4. PRÉ-PROCESSAMENTO
# ============================================================

# A variável Amount representa o valor da transação.
#
# Valores financeiros podem apresentar forte assimetria.
# A transformação logarítmica reduz essa assimetria.
#
# log1p(x) é equivalente a log(1 + x) e é segura para
# valores iguais a zero.

df["Amount_log"] = np.log1p(df["Amount"])


# ============================================================
# 5. SEPARAÇÃO ENTRE FEATURES E TARGET
# ============================================================

# X = variáveis utilizadas pelo modelo para fazer a previsão.
#
# Retiramos "Class", pois ela é justamente aquilo que
# queremos prever.

X = df.drop("Class", axis=1)


# y = variável alvo.
#
# 0 = transação legítima
# 1 = transação fraudulenta

y = df["Class"]


# ============================================================
# 6. DIVISÃO EM TREINO E TESTE
# ============================================================

# O conjunto de dados é dividido em:
#
# 70% -> treinamento
# 30% -> teste
#
# stratify=y mantém aproximadamente a mesma proporção
# de fraudes nos dois conjuntos.

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    stratify=y,
    random_state=42
)


print("\n===== TAMANHO DOS CONJUNTOS =====")
print("X_train:", X_train.shape)
print("X_test :", X_test.shape)
print("y_train:", y_train.shape)
print("y_test :", y_test.shape)


# ============================================================
# 7. REGRESSÃO LOGÍSTICA
# ============================================================

# A Regressão Logística é um modelo de classificação.
#
# Neste problema:
#
# 0 -> transação legítima
# 1 -> transação fraudulenta
#
# O StandardScaler será aplicado somente dentro do Pipeline.
# Isso evita vazamento de dados, pois o scaler será ajustado
# somente utilizando os dados de treinamento.

logistic_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])


# Treina o modelo
logistic_pipeline.fit(X_train, y_train)


# ============================================================
# 8. PREVISÕES DA REGRESSÃO LOGÍSTICA
# ============================================================

# Previsão das classes:
#
# 0 = legítima
# 1 = fraude

y_pred_logistic = logistic_pipeline.predict(X_test)


# Relatório completo de classificação
print("\n===== REGRESSÃO LOGÍSTICA =====")
print(
    classification_report(
        y_test,
        y_pred_logistic,
        zero_division=0
    )
)


# ============================================================
# 9. PROBABILIDADES DE FRAUDE
# ============================================================

# predict_proba() retorna a probabilidade de cada classe.
#
# [:, 1] seleciona a probabilidade da classe 1,
# que representa fraude.

y_probs_logistic = logistic_pipeline.predict_proba(X_test)[:, 1]


# ============================================================
# 10. CURVA ROC
# ============================================================

# A curva ROC mostra o comportamento do modelo em diferentes
# limiares de classificação.

fpr, tpr, thresholds = roc_curve(
    y_test,
    y_probs_logistic
)


# Calcula a AUC.
#
# Quanto mais próxima de 1, melhor a capacidade do modelo
# de distinguir entre as duas classes.

auc_logistic = roc_auc_score(
    y_test,
    y_probs_logistic
)


plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"Logistic Regression (AUC = {auc_logistic:.4f})"
)

# Linha de referência de um classificador aleatório
plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)

plt.title("Curva ROC - Regressão Logística")
plt.xlabel("Taxa de Falsos Positivos (FPR)")
plt.ylabel("Taxa de Verdadeiros Positivos (TPR)")
plt.legend()
plt.grid(alpha=0.3)
plt.show()


print("\nAUC - Regressão Logística:", auc_logistic)


# ============================================================
# 11. CURVA PRECISION-RECALL
# ============================================================

# Em problemas extremamente desbalanceados, como fraude,
# Precision-Recall pode ser mais informativa que a ROC.

precision, recall, pr_thresholds = precision_recall_curve(
    y_test,
    y_probs_logistic
)


plt.figure(figsize=(8, 6))

plt.plot(
    recall,
    precision
)

plt.title("Curva Precision-Recall")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.grid(alpha=0.3)
plt.show()


# ============================================================
# 12. ALTERANDO O THRESHOLD
# ============================================================

# Por padrão, a classificação costuma utilizar 0.5:
#
# probabilidade >= 0.5 -> classe 1
# probabilidade <  0.5 -> classe 0
#
# Em fraude, podemos querer ser mais sensíveis.
#
# Neste exemplo utilizaremos 0.30.

threshold = 0.30


# Aplica o novo limiar às probabilidades da regressão logística

y_pred_custom = (
    y_probs_logistic >= threshold
).astype(int)


print("\n===== REGRESSÃO LOGÍSTICA - THRESHOLD 0.30 =====")

print(
    classification_report(
        y_test,
        y_pred_custom,
        zero_division=0
    )
)


# ============================================================
# 13. UNDERSAMPLING
# ============================================================

# O dataset possui muito mais transações legítimas do que
# fraudulentas.
#
# No undersampling, reduzimos a quantidade da classe majoritária.
#
# Primeiro selecionamos todas as fraudes.

fraudes = df[df["Class"] == 1]


# Depois selecionamos aleatoriamente a mesma quantidade
# de transações legítimas.

normais = df[
    df["Class"] == 0
].sample(
    n=len(fraudes),
    random_state=42
)


# Junta as duas classes em um novo dataset balanceado.

df_under = pd.concat(
    [fraudes, normais]
).sample(
    frac=1,
    random_state=42
).reset_index(drop=True)


print("\n===== UNDERSAMPLING =====")
print(df_under["Class"].value_counts())


# ============================================================
# 14. PREPARAÇÃO DO UNDERSAMPLING
# ============================================================

X_under = df_under.drop("Class", axis=1)
y_under = df_under["Class"]


# Importante:
# O balanceamento deve ser feito somente no conjunto de treino.
#
# Por isso primeiro dividimos o dataset balanceado.

X_under_train, X_under_test, y_under_train, y_under_test = (
    train_test_split(
        X_under,
        y_under,
        test_size=0.30,
        stratify=y_under,
        random_state=42
    )
)


# ============================================================
# 15. SMOTE
# ============================================================

# SMOTE cria exemplos sintéticos da classe minoritária.
#
# Assim como no undersampling, o SMOTE deve ser aplicado
# somente aos dados de treinamento.
#
# Nunca devemos aplicar SMOTE no conjunto de teste.

smote = SMOTE(random_state=42)


X_smote_train, y_smote_train = smote.fit_resample(
    X_train,
    y_train
)


print("\n===== SMOTE =====")

print("Antes do SMOTE:")
print(y_train.value_counts())

print("\nDepois do SMOTE:")
print(pd.Series(y_smote_train).value_counts())


# ============================================================
# 16. RANDOM FOREST
# ============================================================

# Random Forest é um conjunto de várias árvores de decisão.
#
# class_weight="balanced" faz o modelo dar maior peso à
# classe minoritária.

rf = RandomForestClassifier(
    n_estimators=50,
    max_depth=10,
    class_weight="balanced",
    n_jobs=-1,
    random_state=42
)


# Treina o Random Forest com os dados originais.
rf.fit(
    X_train,
    y_train
)


# Faz previsões
y_pred_rf = rf.predict(X_test)


print("\n===== RANDOM FOREST =====")

print(
    classification_report(
        y_test,
        y_pred_rf,
        zero_division=0
    )
)


# ============================================================
# 17. XGBOOST
# ============================================================

# Calculamos automaticamente o peso da classe positiva.
#
# Fórmula:
#
# quantidade de exemplos normais /
# quantidade de exemplos fraudulentos

scale_pos_weight = (
    y_train.value_counts()[0]
    / y_train.value_counts()[1]
)


xgb = XGBClassifier(
    n_estimators=100,
    max_depth=5,
    scale_pos_weight=scale_pos_weight,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)


# Treina o modelo
xgb.fit(
    X_train,
    y_train
)


# Faz previsões
y_pred_xgb = xgb.predict(X_test)


print("\n===== XGBOOST =====")

print(
    classification_report(
        y_test,
        y_pred_xgb,
        zero_division=0
    )
)


# ============================================================
# 18. PROBABILIDADES DO XGBOOST
# ============================================================

y_probs_xgb = xgb.predict_proba(X_test)[:, 1]


# Calcula AUC
auc_xgb = roc_auc_score(
    y_test,
    y_probs_xgb
)


print("\nAUC - XGBoost:", auc_xgb)


# ============================================================
# 19. IMPORTÂNCIA DAS VARIÁVEIS
# ============================================================

# O XGBoost possui o atributo feature_importances_,
# que indica a importância relativa de cada variável.

importancias = xgb.feature_importances_


# Cria um DataFrame para organizar as importâncias.

feature_importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": importancias
})


# Ordena da maior para a menor importância.

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)


print("\n===== IMPORTÂNCIA DAS VARIÁVEIS =====")
print(feature_importance.head(20))


# Gráfico das 20 variáveis mais importantes

plt.figure(figsize=(10, 8))

top_features = feature_importance.head(20)

plt.barh(
    top_features["Feature"][::-1],
    top_features["Importance"][::-1]
)

plt.title("20 Variáveis Mais Importantes - XGBoost")
plt.xlabel("Importância")
plt.ylabel("Variável")
plt.tight_layout()
plt.show()


# ============================================================
# 20. GRIDSEARCHCV
# ============================================================

# GridSearchCV testa diferentes combinações de parâmetros
# para encontrar uma configuração melhor para o modelo.

param_grid = {
    "max_depth": [3, 5],
    "n_estimators": [50, 100]
}


grid = GridSearchCV(
    estimator=XGBClassifier(
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    ),
    param_grid=param_grid,
    scoring="recall",
    cv=3,
    n_jobs=-1
)


# Treina todas as combinações.

grid.fit(
    X_train,
    y_train
)


# Exibe os melhores parâmetros encontrados.

print("\n===== GRIDSEARCH =====")

print(
    "Melhores parâmetros:",
    grid.best_params_
)


print(
    "Melhor Recall:",
    grid.best_score_
)


# ============================================================
# 21. AVALIAÇÃO DO MELHOR MODELO
# ============================================================

best_xgb = grid.best_estimator_


# Faz previsões no conjunto de teste.

y_pred_best_xgb = best_xgb.predict(
    X_test
)


print("\n===== MELHOR XGBOOST =====")

print(
    classification_report(
        y_test,
        y_pred_best_xgb,
        zero_division=0
    )
)


# ============================================================
# 22. SHAP
# ============================================================

# SHAP é utilizado para interpretar as previsões do modelo.
#
# Ele ajuda a responder:
#
# "Quais variáveis mais contribuíram para as previsões?"

explainer = shap.TreeExplainer(
    best_xgb
)


# Calculamos os valores SHAP para as primeiras 100
# observações do conjunto de teste.

shap_values = explainer(
    X_test.iloc[:100]
)


# Gráfico de importância global.

shap.plots.bar(
    shap_values
)