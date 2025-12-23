import streamlit as st
import joblib
import numpy as np

st.set_page_config(
    page_title="Estimation Immobilière",
    page_icon="🏠",
    layout="centered"
)

# Charger le modèle
model = joblib.load("model.pkl")

st.title("🏠 Salam aleykoum haytem voici le premier projet de Bilal en machine learning Estimation du prix d'une maison")
st.subheader("Outil de prédiction basé sur le Machine Learning")

st.markdown("""
Entrez les informations ci-dessous pour obtenir une **estimation du prix**.
Les résultats sont donnés à titre indicatif.
""")

st.divider()

# Formulaire
with st.form("prediction_form"):
    surface = st.number_input("Surface (m²)", min_value=10, step=1)
    chambres = st.number_input("Nombre de chambres", min_value=1, step=1)
    age = st.number_input("Âge de la maison (années)", min_value=0, step=1)

    submitted = st.form_submit_button("💰 Estimer le prix")

if submitted:
    X = np.array([[surface, chambres, age]])
    price = model.predict(X)
    st.success(f"💶 Prix estimé : {price[0]:,.0f} €")

st.divider()

st.caption("📊 Modèle entraîné sur des données historiques — erreur moyenne ~3 200 €")
