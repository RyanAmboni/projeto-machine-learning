import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json

# --- Configurações e Carregamento ---
st.set_page_config(page_title="Previsão de Desempenho Estudantil", layout="wide")
MODEL_PATH = "modelo_rf.pkl"
COLS_PATH = "feature_columns.json"

# As colunas numéricas devem ser as mesmas usadas no treinamento do modelo
# e que não foram One-Hot Encoded
NUMERIC_FEATURES_FOR_INPUT = [
    "Hours_Studied", "Attendance", "Sleep_Hours", "Previous_Scores",
    "Tutoring_Sessions", "Physical_Activity"
]

# Mapeamentos para as opções de SelectBox (usados apenas no formulário para preencher as opções)
MAP_PARENTAL_EDUCATION = {'High School': 'High School', 'College': 'College', 'Postgraduate': 'Postgraduate'}
MAP_MOTIVATION_LEVEL = {'Low': 'Low', 'Medium': 'Medium', 'High': 'High'}
MAP_FAMILY_INCOME = {'Low': 'Low', 'Medium': 'Medium', 'High': 'High'}
MAP_TEACHER_QUALITY = {'Low': 'Low', 'Medium': 'Medium', 'High': 'High'}
MAP_PEER_INFLUENCE = {'Negative': 'Negative', 'Neutral': 'Neutral', 'Positive': 'Positive'}
MAP_DISTANCE_FROM_HOME = {'Near': 'Near', 'Moderate': 'Moderate', 'Far': 'Far'}
MAP_PARENTAL_INVOLVEMENT = {'Low': 'Low', 'Medium': 'Medium', 'High': 'High'}
MAP_ACCESS_TO_RESOURCES = {'Low': 'Low', 'Medium': 'Medium', 'High': 'High'}

try:
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(COLS_PATH, "r", encoding="utf-8") as f:
        FEATURE_COLUMNS = json.load(f)
except FileNotFoundError:
    st.error("Erro: Arquivos do modelo (modelo_rf.pkl ou feature_columns.json) não encontrados. Certifique-se de que estão no mesmo diretório do app.py.")
    st.stop()

st.title("🎓 Previsão de Desempenho de Estudantes")
st.markdown("Insira os dados do aluno para prever se ele terá **Bom Desempenho** (Nota \u2265 70) com base no modelo Random Forest treinado.")
st.divider()

st.subheader("Fatores do Estudante")
input_data = {}

col1, col2, col3 = st.columns(3)

# --- Formulário de Entrada (Categorical) ---
with col1:
    input_data['Gender'] = st.selectbox("Gênero:", options=["Male", "Female"], index=0)
    input_data['Parental_Education_Level'] = st.selectbox("Nível de Educação dos Pais:", options=list(MAP_PARENTAL_EDUCATION.keys()), index=1)
    input_data['School_Type'] = st.selectbox("Tipo de Escola:", options=["Public", "Private"], index=0)
    input_data['Access_to_Resources'] = st.selectbox("Acesso a Recursos (Livros/Lab):", options=list(MAP_ACCESS_TO_RESOURCES.keys()), index=1)
    input_data['Extracurricular_Activities'] = st.selectbox("Atividades Extracurriculares:", options=["Yes", "No"], index=0)

with col2:
    input_data['Motivation_Level'] = st.selectbox("Nível de Motivação:", options=list(MAP_MOTIVATION_LEVEL.keys()), index=1)
    input_data['Internet_Access'] = st.selectbox("Acesso à Internet:", options=["Yes", "No"], index=0)
    input_data['Family_Income'] = st.selectbox("Renda Familiar:", options=list(MAP_FAMILY_INCOME.keys()), index=1)
    input_data['Teacher_Quality'] = st.selectbox("Qualidade do Professor:", options=list(MAP_TEACHER_QUALITY.keys()), index=1)
    input_data['Peer_Influence'] = st.selectbox("Influência dos Colegas:", options=list(MAP_PEER_INFLUENCE.keys()), index=1)

with col3:
    input_data['Learning_Disabilities'] = st.selectbox("Dificuldades de Aprendizagem:", options=["Yes", "No"], index=1)
    input_data['Distance_from_Home'] = st.selectbox("Distância de Casa:", options=list(MAP_DISTANCE_FROM_HOME.keys()), index=1)
    input_data['Parental_Involvement'] = st.selectbox("Envolvimento Parental:", options=list(MAP_PARENTAL_INVOLVEMENT.keys()), index=1)

# --- Formulário de Entrada (Numérico) ---
st.subheader("Dados de Desempenho e Horários")
col4, col5, col6 = st.columns(3)
with col4:
    input_data['Hours_Studied'] = st.number_input("Horas de Estudo por Semana:", min_value=0, max_value=50, value=20)
    input_data['Attendance'] = st.number_input("Percentual de Comparecimento (%):", min_value=0, max_value=100, value=80)
with col5:
    input_data['Sleep_Hours'] = st.number_input("Horas de Sono por Noite:", min_value=0, max_value=12, value=7)
    input_data['Previous_Scores'] = st.number_input("Pontuação Média Anterior:", min_value=0, max_value=100, value=75)
with col6:
    input_data['Tutoring_Sessions'] = st.number_input("Sessões de Tutoria (por mês):", min_value=0, max_value=10, value=1)
    input_data['Physical_Activity'] = st.number_input("Nível de Atividade Física (1-5):", help="1 = Baixo, 5 = Alto", min_value=1, max_value=5, value=3)


if st.button("Prever Desempenho"):
    # Converte os dados de entrada para um DataFrame no formato esperado pelo modelo
    input_df = pd.DataFrame([input_data])

    # Certifique-se de que todas as colunas esperadas pelo modelo estão presentes,
    # e na ordem correta, mesmo que com valores padrão se não forem preenchidas.
    # O pipeline do modelo já cuidará do OneHotEncoder e StandardScaler.
    
    # Reordenar as colunas para corresponder à ordem original usada no treinamento
    # (X.columns em feature_columns.json).
    try:
        input_df = input_df[FEATURE_COLUMNS]
    except KeyError as e:
        st.error(f"Erro na correspondência de colunas: {e}. O modelo espera um conjunto diferente de colunas de entrada.")
        st.stop()

    prediction = model.predict(input_df)
    prediction_proba = model.predict_proba(input_df)

    st.divider()
    st.subheader("Resultado da Previsão")

    if prediction[0] == 1:
        st.success(f"**PREVISÃO:** O aluno tem uma alta probabilidade de ter um **BOM DESEMPENHO** (Nota \u2265 70).")
        st.markdown(f"Probabilidade de Bom Desempenho: **{prediction_proba[0][1]*100:.2f}%**")
    else:
        st.warning(f"**PREVISÃO:** O aluno tem uma alta probabilidade de ter um **FRACO DESEMPENHO** (Nota < 70).")
        st.markdown(f"Probabilidade de Bom Desempenho: **{prediction_proba[0][1]*100:.2f}%**")

    st.info("Lembre-se que esta é uma previsão baseada no modelo treinado e não uma garantia.")
