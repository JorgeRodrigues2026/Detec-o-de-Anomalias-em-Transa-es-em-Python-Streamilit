# 🛰️ F.R.A.U.D. CONSOLE — Como executar

Dois entregáveis, mesma identidade visual (HUD futurista ciano/âmbar, tipografia Orbitron/monoespaçada):

- **`dashboard.py`** → dashboard interativo em Streamlit
- **`analise_fraude_ia.ipynb`** → notebook Jupyter com o mesmo pipeline, em formato de relatório

---

## 1. Instalar dependências

```bash
pip install -r requirements.txt
```

(o `requirements.txt` cobre os dois artefatos)

## 2. Rodar o dashboard Streamlit

```bash
streamlit run dashboard.py
```

No painel lateral:
- **Modo rápido** (padrão): usa uma amostra estratificada (~20k linhas) para treinar e responder rápido.
- **Modo completo**: usa o dataset integral (~285k linhas) — mais realista, porém mais lento (a Regressão
  Logística e o Random Forest demoram mais; o `GridSearchCV` pode levar vários minutos).
- Clique em **🚀 EXECUTAR ANÁLISE** para carregar os dados e treinar os modelos (o resultado fica em cache,
  então ajustar o *threshold* depois é instantâneo).

Abas disponíveis: Visão Geral, ROC/Precision-Recall, Matriz de Confusão & Threshold, Importância de
Variáveis (XGBoost) e Explicabilidade via SHAP.

## 3. Rodar o notebook

```bash
jupyter notebook analise_fraude_ia.ipynb
```

Execute célula a célula (`Run All` funciona de ponta a ponta) — ele já traz o tema visual escuro aplicado
a todos os gráficos `matplotlib`, além dos mesmos passos do `main.py` original, reorganizados com
cabeçalhos, índice navegável e um "relatório da missão" ao final.

## Observações

- Ambos baixam o dataset da mesma URL pública usada no projeto original — é necessário acesso à internet.
- `xgboost` e `shap` são obrigatórios para as abas/seções correspondentes; se não estiverem instalados,
  o dashboard avisa e desabilita apenas essas partes (o restante continua funcionando normalmente).
- Uso estritamente educacional — não é um sistema pronto para produção.
