# ============================================================
#  F.R.A.U.D. CONSOLE — Fraud Recognition & Analytics Unified Dashboard
#  Dashboard Streamlit para o projeto "Detecção de Fraudes em Cartões de Crédito"
#  Estética: HUD / console de IA futurista (inspirado em interfaces J.A.R.V.I.S.)
# ============================================================

import json
import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
)
from imblearn.over_sampling import SMOTE

try:
    from xgboost import XGBClassifier
    XGB_OK = True
except ImportError:
    XGB_OK = False

try:
    import shap
    SHAP_OK = True
except ImportError:
    SHAP_OK = False


def fix_xgboost_shap_compat(xgb_model):
    """
    Corrige um problema de compatibilidade entre versões recentes do XGBoost e o SHAP.

    Em algumas combinações de versão, o XGBoost grava o `base_score` internamente como
    uma string em notação científica dentro de colchetes (ex.: "[5E-1]") em vez de um
    número puro. O parser do `shap.TreeExplainer` tenta converter esse valor diretamente
    para float e quebra com:
        ValueError: could not convert string to float: '[5E-1]'

    Esta função reescreve a configuração interna do booster removendo os colchetes,
    sem alterar o comportamento do modelo (o valor numérico continua o mesmo).
    """
    try:
        booster = xgb_model.get_booster()
        config = json.loads(booster.save_config())
        lmp = config.get("learner", {}).get("learner_model_param", {})
        base_score = lmp.get("base_score")
        if isinstance(base_score, str) and base_score.strip().startswith("["):
            lmp["base_score"] = base_score.strip("[]")
            booster.load_config(json.dumps(config))
    except Exception:
        # Corrige de forma best-effort — se o formato interno mudar novamente no futuro,
        # o erro original (mais informativo) ainda será exibido na aba de SHAP.
        pass
    return xgb_model


# ============================================================
# 1. CONFIGURAÇÃO DA PÁGINA
# ============================================================

st.set_page_config(
    page_title="F.R.A.U.D. CONSOLE // Fraud Analytics AI",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_URL = (
    "https://storage.googleapis.com/download.tensorflow.org/"
    "data/creditcard.csv"
)

# Paleta do tema (tokens)
BG        = "#050810"
PANEL     = "rgba(10, 22, 40, 0.72)"
PANEL_BR  = "rgba(0, 229, 255, 0.35)"
CYAN      = "#00E5FF"
CYAN_SOFT = "#7BF3FF"
AMBER     = "#FF7A1A"
GREEN     = "#00FFA3"
RED       = "#FF3B5C"
TEXT      = "#DCF4FF"
MUTED     = "#7C93A8"


# ============================================================
# 2. CSS — CONSOLE HUD FUTURISTA
# ============================================================

st.markdown(f"""
<link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=Share+Tech+Mono&display=swap" rel="stylesheet">
<style>

html, body, [class*="css"] {{
    font-family: 'Share Tech Mono', monospace;
    color: {TEXT};
}}

.stApp {{
    background:
        radial-gradient(circle at 15% 0%, rgba(0,229,255,0.10) 0%, transparent 45%),
        radial-gradient(circle at 85% 100%, rgba(255,122,26,0.08) 0%, transparent 45%),
        repeating-linear-gradient(0deg, rgba(0,229,255,0.025) 0px, rgba(0,229,255,0.025) 1px, transparent 1px, transparent 34px),
        repeating-linear-gradient(90deg, rgba(0,229,255,0.025) 0px, rgba(0,229,255,0.025) 1px, transparent 1px, transparent 34px),
        {BG};
}}

section[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, #060a16 0%, #030509 100%);
    border-right: 1px solid {PANEL_BR};
}}

h1, h2, h3, h4 {{
    font-family: 'Orbitron', sans-serif !important;
    letter-spacing: 1px;
}}

/* ---- Banner HUD ---- */
.hud-banner {{
    position: relative;
    padding: 22px 28px;
    margin-bottom: 22px;
    border: 1px solid {PANEL_BR};
    border-radius: 4px;
    background: linear-gradient(90deg, rgba(0,229,255,0.10), rgba(5,8,16,0.2) 60%);
    overflow: hidden;
}}
.hud-banner::before {{
    content: "";
    position: absolute; left: 0; top: 0; height: 2px; width: 100%;
    background: linear-gradient(90deg, transparent, {CYAN}, transparent);
    animation: scan 3.2s linear infinite;
}}
@keyframes scan {{
    0%   {{ transform: translateX(-100%); }}
    100% {{ transform: translateX(100%); }}
}}
.hud-title {{
    font-family: 'Orbitron', sans-serif;
    font-weight: 900;
    font-size: 30px;
    color: {CYAN_SOFT};
    text-shadow: 0 0 14px rgba(0,229,255,0.55);
    margin: 0;
}}
.hud-sub {{
    color: {MUTED};
    font-size: 13px;
    letter-spacing: 3px;
    text-transform: uppercase;
    margin-top: 4px;
}}
.hud-status {{
    display: inline-flex; align-items: center; gap: 8px;
    font-size: 12px; color: {GREEN}; letter-spacing: 2px;
    border: 1px solid rgba(0,255,163,0.4);
    padding: 4px 10px; border-radius: 20px;
    background: rgba(0,255,163,0.06);
}}
.dot {{
    width: 8px; height: 8px; border-radius: 50%;
    background: {GREEN}; box-shadow: 0 0 8px {GREEN};
    animation: pulse 1.4s ease-in-out infinite;
}}
@keyframes pulse {{
    0%, 100% {{ opacity: 1; }} 50% {{ opacity: 0.25; }}
}}

/* ---- KPI cards ---- */
.kpi {{
    border: 1px solid {PANEL_BR};
    background: {PANEL};
    border-radius: 4px;
    padding: 16px 18px;
    text-align: left;
}}
.kpi-label {{
    font-size: 11px; letter-spacing: 2px; text-transform: uppercase;
    color: {MUTED};
}}
.kpi-value {{
    font-family: 'Orbitron', sans-serif;
    font-size: 28px; font-weight: 700;
    color: {CYAN_SOFT};
    text-shadow: 0 0 10px rgba(0,229,255,0.35);
}}
.kpi-value.alert {{ color: {AMBER}; text-shadow: 0 0 10px rgba(255,122,26,0.45); }}

/* ---- Section label ---- */
.section-tag {{
    display: inline-block;
    font-size: 11px; letter-spacing: 3px; text-transform: uppercase;
    color: {CYAN};
    border-left: 3px solid {CYAN};
    padding-left: 8px;
    margin: 26px 0 10px 0;
}}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {{ gap: 4px; }}
.stTabs [data-baseweb="tab"] {{
    background: rgba(0,229,255,0.05);
    border: 1px solid {PANEL_BR};
    border-radius: 4px 4px 0 0;
    color: {MUTED};
    font-family: 'Share Tech Mono', monospace;
    letter-spacing: 1px;
}}
.stTabs [aria-selected="true"] {{
    color: {CYAN_SOFT} !important;
    background: rgba(0,229,255,0.12) !important;
    border-bottom: 2px solid {CYAN} !important;
}}

/* Buttons */
.stButton>button {{
    font-family: 'Orbitron', sans-serif;
    background: rgba(0,229,255,0.08);
    border: 1px solid {CYAN};
    color: {CYAN_SOFT};
    letter-spacing: 1px;
    border-radius: 3px;
}}
.stButton>button:hover {{
    background: rgba(0,229,255,0.22);
    color: #fff;
    box-shadow: 0 0 14px rgba(0,229,255,0.4);
}}

hr {{ border-color: {PANEL_BR}; }}
[data-testid="stMetricValue"] {{ color: {CYAN_SOFT}; font-family: 'Orbitron', sans-serif; }}
::-webkit-scrollbar {{ width: 8px; }}
::-webkit-scrollbar-thumb {{ background: {PANEL_BR}; border-radius: 4px; }}
</style>
""", unsafe_allow_html=True)


PLOTLY_TEMPLATE = go.layout.Template(
    layout=go.Layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Share Tech Mono, monospace", color=TEXT, size=12),
        colorway=[CYAN, AMBER, GREEN, "#B98CFF", RED],
        xaxis=dict(gridcolor="rgba(124,147,168,0.15)", zerolinecolor="rgba(124,147,168,0.25)"),
        yaxis=dict(gridcolor="rgba(124,147,168,0.15)", zerolinecolor="rgba(124,147,168,0.25)"),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
)


def kpi_card(label, value, alert=False):
    cls = "kpi-value alert" if alert else "kpi-value"
    st.markdown(f"""
    <div class="kpi">
        <div class="kpi-label">{label}</div>
        <div class="{cls}">{value}</div>
    </div>
    """, unsafe_allow_html=True)


def section_tag(text):
    st.markdown(f'<div class="section-tag">// {text}</div>', unsafe_allow_html=True)


# ============================================================
# 3. CARREGAMENTO DE DADOS (com cache)
# ============================================================

@st.cache_data(show_spinner=False)
def load_data(n_rows: int | None):
    df = pd.read_csv(DATA_URL)
    if n_rows and n_rows < len(df):
        # amostragem estratificada simples para manter a proporção de fraudes
        fraud = df[df["Class"] == 1]
        legit = df[df["Class"] == 0]
        frac = n_rows / len(df)
        legit_s = legit.sample(frac=frac, random_state=42)
        fraud_s = fraud.sample(frac=min(1.0, frac * 3), random_state=42)  # preserva mais fraudes
        df = pd.concat([legit_s, fraud_s]).sample(frac=1, random_state=42).reset_index(drop=True)
    df["Amount_log"] = np.log1p(df["Amount"])
    return df


# ============================================================
# 4. TREINAMENTO DOS MODELOS (com cache de recurso)
# ============================================================

@st.cache_resource(show_spinner=False)
def train_models(df_hash, X_train, y_train, use_smote, run_grid_search):
    models = {}

    logistic = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000)),
    ])
    logistic.fit(X_train, y_train)
    models["Regressão Logística"] = logistic

    rf = RandomForestClassifier(
        n_estimators=100, max_depth=10, class_weight="balanced",
        n_jobs=-1, random_state=42,
    )
    if use_smote:
        smote = SMOTE(random_state=42)
        X_res, y_res = smote.fit_resample(X_train, y_train)
        rf.fit(X_res, y_res)
    else:
        rf.fit(X_train, y_train)
    models["Random Forest"] = rf

    if XGB_OK:
        scale_pos_weight = (y_train.value_counts()[0] / y_train.value_counts()[1])
        if run_grid_search:
            grid = GridSearchCV(
                estimator=XGBClassifier(
                    scale_pos_weight=scale_pos_weight, eval_metric="logloss",
                    base_score=0.5, random_state=42, n_jobs=-1,
                ),
                param_grid={"max_depth": [3, 5], "n_estimators": [50, 100]},
                scoring="recall", cv=3, n_jobs=-1,
            )
            grid.fit(X_train, y_train)
            models["XGBoost (GridSearch)"] = grid.best_estimator_
            models["_grid_info"] = {"best_params": grid.best_params_, "best_recall": grid.best_score_}
        else:
            xgb = XGBClassifier(
                n_estimators=100, max_depth=5, scale_pos_weight=scale_pos_weight,
                eval_metric="logloss", base_score=0.5, random_state=42, n_jobs=-1,
            )
            xgb.fit(X_train, y_train)
            models["XGBoost"] = xgb

    return models


def predict_proba_safe(model, X):
    return model.predict_proba(X)[:, 1]


# ============================================================
# 5. SIDEBAR — PAINEL DE CONTROLE DA MISSÃO
# ============================================================

with st.sidebar:
    st.markdown('<div class="hud-status"><span class="dot"></span> SISTEMA ONLINE</div>', unsafe_allow_html=True)
    st.markdown("### ⚙️ PAINEL DE CONTROLE")
    st.caption("Ajuste os parâmetros da missão de detecção de fraude.")

    perf_mode = st.radio(
        "Modo de execução",
        ["Rápido (amostra ~20k)", "Completo (dataset integral ~285k)"],
        index=0,
        help="O modo completo é mais realista, mas o treinamento demora bem mais.",
    )
    n_rows = None if perf_mode.startswith("Completo") else 20000

    use_smote = st.checkbox("Aplicar SMOTE no Random Forest", value=True)
    run_grid_search = st.checkbox(
        "Rodar GridSearchCV no XGBoost (lento)", value=False,
        help="Testa combinações de max_depth / n_estimators otimizando Recall.",
    )

    st.markdown("---")
    threshold = st.slider(
        "🎯 Threshold de decisão (fraude)", min_value=0.05, max_value=0.95,
        value=0.30, step=0.01,
    )
    model_choice = st.selectbox(
        "🧠 Modelo em foco (matriz / threshold)",
        ["Regressão Logística", "Random Forest", "XGBoost"],
    )

    st.markdown("---")
    run = st.button("🚀 EXECUTAR ANÁLISE", use_container_width=True)


# ============================================================
# 6. BANNER PRINCIPAL
# ============================================================

st.markdown(f"""
<div class="hud-banner">
    <div class="hud-title">F.R.A.U.D. CONSOLE</div>
    <div class="hud-sub">Fraud Recognition &amp; Analytics Unified Dashboard — IA de Detecção de Transações</div>
</div>
""", unsafe_allow_html=True)

if "trained" not in st.session_state:
    st.session_state.trained = False

if run:
    st.session_state.trained = True

if not st.session_state.trained:
    st.info(
        "Configure os parâmetros no painel lateral e clique em **🚀 EXECUTAR ANÁLISE** "
        "para carregar os dados e treinar os modelos.",
        icon="🛰️",
    )
    st.stop()


# ============================================================
# 7. PIPELINE DE DADOS
# ============================================================

status = st.empty()
status.markdown("`>> carregando dataset...`")
df = load_data(n_rows)

X = df.drop("Class", axis=1)
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42
)

status.markdown("`>> treinando modelos...`")
t0 = time.time()
models = train_models(hash(tuple(df.shape)), X_train, y_train, use_smote, run_grid_search)
grid_info = models.pop("_grid_info", None)
elapsed = time.time() - t0
status.empty()

# Probabilidades / previsões por modelo
probs, preds, aucs = {}, {}, {}
for name, mdl in models.items():
    p = predict_proba_safe(mdl, X_test)
    probs[name] = p
    preds[name] = (p >= 0.5).astype(int)
    aucs[name] = roc_auc_score(y_test, p)

fraud_count = int(y.sum())
fraud_rate = fraud_count / len(y) * 100
best_model = max(aucs, key=aucs.get)


# ============================================================
# 8. KPIs
# ============================================================

c1, c2, c3, c4, c5 = st.columns(5)
with c1: kpi_card("Transações analisadas", f"{len(df):,}".replace(",", "."))
with c2: kpi_card("Fraudes detectadas (real)", f"{fraud_count:,}".replace(",", "."), alert=True)
with c3: kpi_card("Taxa de fraude", f"{fraud_rate:.3f}%")
with c4: kpi_card("Melhor modelo (AUC)", best_model.split(" ")[0])
with c5: kpi_card("AUC — melhor modelo", f"{aucs[best_model]:.4f}")

st.caption(f"⏱️ Treinamento concluído em {elapsed:.1f}s · modo: {perf_mode} · SMOTE (RF): {'ativo' if use_smote else 'inativo'}")


# ============================================================
# 9. TABS DE ANÁLISE
# ============================================================

tab_overview, tab_curves, tab_matrix, tab_features, tab_shap = st.tabs(
    ["🌐 Visão Geral", "📈 ROC / Precision-Recall", "🎯 Matriz & Threshold",
     "🧬 Importância de Variáveis", "🔍 Explicabilidade (SHAP)"]
)

# ---- TAB 1: Visão Geral ----
with tab_overview:
    section_tag("Distribuição das classes")
    col1, col2 = st.columns([1, 1.3])

    with col1:
        dist = y.value_counts().rename({0: "Legítima", 1: "Fraude"})
        fig = px.pie(
            values=dist.values, names=dist.index, hole=0.62,
            color=dist.index,
            color_discrete_map={"Legítima": CYAN, "Fraude": AMBER},
        )
        fig.update_traces(textinfo="percent+label", textfont_size=13)
        fig.update_layout(template=PLOTLY_TEMPLATE, showlegend=False, height=340,
                           margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = px.histogram(
            df, x="Amount_log", color=df["Class"].map({0: "Legítima", 1: "Fraude"}),
            nbins=60, opacity=0.75, barmode="overlay",
            color_discrete_map={"Legítima": CYAN, "Fraude": AMBER},
            labels={"Amount_log": "log(1 + Valor da transação)", "color": "Classe"},
        )
        fig2.update_layout(template=PLOTLY_TEMPLATE, height=340,
                            margin=dict(t=10, b=10, l=10, r=10), legend_title_text="")
        st.plotly_chart(fig2, use_container_width=True)

    section_tag("AUC comparativo entre modelos")
    auc_df = pd.DataFrame({"Modelo": list(aucs.keys()), "AUC": list(aucs.values())}).sort_values("AUC")
    fig3 = px.bar(auc_df, x="AUC", y="Modelo", orientation="h", text="AUC",
                   color="AUC", color_continuous_scale=[MUTED, CYAN])
    fig3.update_traces(texttemplate="%{text:.4f}", textposition="outside")
    fig3.update_layout(template=PLOTLY_TEMPLATE, height=260, showlegend=False, coloraxis_showscale=False,
                        margin=dict(t=10, b=10, l=10, r=40))
    st.plotly_chart(fig3, use_container_width=True)

    if grid_info:
        section_tag("Resultado do GridSearchCV (XGBoost)")
        st.write(f"**Melhores parâmetros:** `{grid_info['best_params']}`  ·  **Melhor Recall (CV):** `{grid_info['best_recall']:.4f}`")


# ---- TAB 2: Curvas ROC / PR ----
with tab_curves:
    section_tag("Curva ROC — todos os modelos")
    fig_roc = go.Figure()
    for name, p in probs.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
                                      name=f"{name} (AUC={aucs[name]:.4f})"))
    fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                  line=dict(dash="dash", color=MUTED), name="Aleatório"))
    fig_roc.update_layout(template=PLOTLY_TEMPLATE, height=430,
                           xaxis_title="Taxa de Falsos Positivos (FPR)",
                           yaxis_title="Taxa de Verdadeiros Positivos (TPR)",
                           legend=dict(x=0.55, y=0.08))
    st.plotly_chart(fig_roc, use_container_width=True)

    section_tag("Curva Precision-Recall — todos os modelos")
    fig_pr = go.Figure()
    for name, p in probs.items():
        prec, rec, _ = precision_recall_curve(y_test, p)
        fig_pr.add_trace(go.Scatter(x=rec, y=prec, mode="lines", name=name))
    fig_pr.update_layout(template=PLOTLY_TEMPLATE, height=430,
                          xaxis_title="Recall", yaxis_title="Precision")
    st.plotly_chart(fig_pr, use_container_width=True)


# ---- TAB 3: Matriz de confusão & threshold ----
with tab_matrix:
    section_tag(f"Modelo em foco: {model_choice}  ·  threshold = {threshold:.2f}")

    p = probs[model_choice]
    y_pred_t = (p >= threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred_t)

    col1, col2 = st.columns([1, 1.2])
    with col1:
        labels = ["Legítima", "Fraude"]
        fig_cm = px.imshow(
            cm, text_auto=True, x=labels, y=labels,
            color_continuous_scale=[[0, "#0a1628"], [1, CYAN]],
            labels=dict(x="Previsto", y="Real", color="Qtde."),
        )
        fig_cm.update_layout(template=PLOTLY_TEMPLATE, height=380, coloraxis_showscale=False)
        st.plotly_chart(fig_cm, use_container_width=True)

    with col2:
        report = classification_report(y_test, y_pred_t, zero_division=0, output_dict=True)
        report_df = pd.DataFrame(report).transpose().round(4)
        st.dataframe(report_df, use_container_width=True, height=380)

    st.caption(
        "Ajuste o **threshold** no painel lateral para estudar o equilíbrio entre "
        "Precision e Recall — em detecção de fraude, geralmente vale priorizar Recall."
    )


# ---- TAB 4: Importância de variáveis ----
with tab_features:
    if "XGBoost" in models or "XGBoost (GridSearch)" in models:
        xgb_model = models.get("XGBoost (GridSearch)", models.get("XGBoost"))
        section_tag("Importância das variáveis — XGBoost")

        fi = pd.DataFrame({
            "Feature": X_train.columns,
            "Importância": xgb_model.feature_importances_,
        }).sort_values("Importância", ascending=True).tail(20)

        fig_fi = px.bar(fi, x="Importância", y="Feature", orientation="h",
                         color="Importância", color_continuous_scale=[MUTED, CYAN, AMBER])
        fig_fi.update_layout(template=PLOTLY_TEMPLATE, height=560, coloraxis_showscale=False,
                              margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(fig_fi, use_container_width=True)
    else:
        st.warning("XGBoost não está disponível neste ambiente (`pip install xgboost`).")


# ---- TAB 5: SHAP ----
with tab_shap:
    section_tag("Explicabilidade do modelo (SHAP)")
    if not SHAP_OK:
        st.warning("A biblioteca `shap` não está instalada (`pip install shap`).")
    elif "XGBoost" not in models and "XGBoost (GridSearch)" not in models:
        st.warning("SHAP requer o modelo XGBoost, que não está disponível neste ambiente.")
    else:
        xgb_model = models.get("XGBoost (GridSearch)", models.get("XGBoost"))
        xgb_model = fix_xgboost_shap_compat(xgb_model)
        try:
            with st.spinner("Calculando valores SHAP para uma amostra do conjunto de teste..."):
                sample = X_test.iloc[:150]
                explainer = shap.TreeExplainer(xgb_model)
                shap_values = explainer(sample)
        except Exception as e:
            st.error(
                "Não foi possível calcular os valores SHAP (incompatibilidade entre as versões "
                "instaladas de `shap` e `xgboost`). Tente atualizar ambas as bibliotecas:\n\n"
                "`pip install -U shap xgboost`"
            )
            st.caption(f"Detalhe técnico: {e}")
            st.stop()

        mean_abs = np.abs(shap_values.values).mean(axis=0)
        shap_df = pd.DataFrame({
            "Feature": X_train.columns, "|SHAP| médio": mean_abs,
        }).sort_values("|SHAP| médio", ascending=True).tail(20)

        fig_shap = px.bar(shap_df, x="|SHAP| médio", y="Feature", orientation="h",
                           color="|SHAP| médio", color_continuous_scale=[MUTED, AMBER, CYAN])
        fig_shap.update_layout(template=PLOTLY_TEMPLATE, height=560, coloraxis_showscale=False,
                                margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(fig_shap, use_container_width=True)
        st.caption(
            "Quanto maior a barra, maior o impacto médio (em módulo) daquela variável "
            "nas previsões do modelo para a amostra analisada."
        )


st.markdown("---")
st.caption(
    "F.R.A.U.D. CONSOLE · Projeto educacional de detecção de fraudes em cartões de crédito · "
    "Não utilizar em produção sem validação adicional."
)
