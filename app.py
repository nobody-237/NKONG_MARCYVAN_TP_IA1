import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# 1. Configuration de la page (doit être le premier appel Streamlit)
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Prédiction du diabète", page_icon="🩺", layout="wide")

MODELS_DIR = Path(__file__).parent / "models"
METADATA_PATH = MODELS_DIR / "metadata.json"


# ---------------------------------------------------------------------------
# 2. Chargement des ressources (mis en cache : lu une seule fois)
# ---------------------------------------------------------------------------
@st.cache_data
def charger_metadata():
    """Lit la « notice » produite par le notebook d'entraînement."""
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


@st.cache_resource
def charger_modele(chemin_relatif):
    """Charge un modèle .pkl. cache_resource évite de le recharger à chaque clic."""
    return joblib.load(Path(__file__).parent / chemin_relatif)


if not METADATA_PATH.exists():
    st.error(
        "Aucun modèle trouvé. Exécutez d'abord le notebook d'entraînement "
        "pour créer le dossier `models/`."
    )
    st.stop()

meta = charger_metadata()
VARIABLES = meta["variables"]
FEATURES = [v["nom"] for v in VARIABLES]
CLASSES = meta["cible"]["classes"]  # {"0": "Non diabétique", "1": "Diabétique"}


# ---------------------------------------------------------------------------
# 3. Barre latérale : choix du critère, puis du modèle
# ---------------------------------------------------------------------------
st.sidebar.header("⚙️ Choix du modèle")

critere = st.sidebar.radio(
    "Critère de sélection",
    options=["accuracy", "recall"],
    format_func=lambda c: "Accuracy (exactitude globale)"
    if c == "accuracy"
    else "Recall (détection des diabétiques)",
    help="Le Recall privilégie les modèles qui ratent le moins de vrais diabétiques.",
)

# Les 5 modèles du critère choisi, triés par rang
candidats = sorted(
    (m for m in meta["modeles"] if m["critere"] == critere),
    key=lambda m: m["rang"],
)
cle = "Accuracy" if critere == "accuracy" else "Recall"

choix = st.sidebar.selectbox(
    "Modèle",
    options=candidats,
    format_func=lambda m: f"#{m['rang']} · {m['nom']} ({cle} = {m['metriques'][cle]:.2f})",
)

# Fiche de performance du modèle choisi
st.sidebar.subheader("Performance sur l'ensemble de test")
c1, c2 = st.sidebar.columns(2)
c1.metric("Accuracy", f"{choix['metriques']['Accuracy']:.1%}")
c2.metric("Recall", f"{choix['metriques']['Recall']:.1%}")
c1.metric("Precision", f"{choix['metriques']['Precision']:.1%}")
c2.metric("F1", f"{choix['metriques']['F1']:.1%}")

mc = choix["matrice_confusion"]
st.sidebar.caption("Matrice de confusion")
st.sidebar.table(
    pd.DataFrame(
        [[mc["TN"], mc["FP"]], [mc["FN"], mc["TP"]]],
        index=["Réel : non diab.", "Réel : diab."],
        columns=["Prédit : non", "Prédit : oui"],
    )
)
st.sidebar.caption(
    f"Modèles entraînés le {meta['date_entrainement']} "
    f"· test sur {meta['taille_test']} patients"
)


# ---------------------------------------------------------------------------
# 4. Extension 1 : Profils de patients types (risque faible, moyen, élevé)
# ---------------------------------------------------------------------------
st.title("🩺 Prédiction du diabète")
st.write(
    "Saisissez les mesures d'un patient, puis lancez la prédiction avec "
    f"le modèle **{choix['nom']}**."
)
st.warning("Outil pédagogique. Ne remplace en aucun cas un avis médical.", icon="⚠️")

PROFILS_TYPES = {
    "Personnalisé (valeurs par défaut)": {v["nom"]: v["defaut"] for v in VARIABLES},
    "Risque faible (jeune, glycémie et IMC normaux)": {
        "Pregnancies": 1,
        "Glucose": 88,
        "BloodPressure": 68,
        "SkinThickness": 22,
        "Insulin": 65,
        "BMI": 22.5,
        "DiabetesPedigreeFunction": 0.210,
        "Age": 24,
    },
    "Risque moyen (paramètres modérés)": {
        "Pregnancies": 3,
        "Glucose": 128,
        "BloodPressure": 76,
        "SkinThickness": 28,
        "Insulin": 110,
        "BMI": 29.8,
        "DiabetesPedigreeFunction": 0.450,
        "Age": 41,
    },
    "Risque élevé (glycémie et IMC élevés)": {
        "Pregnancies": 6,
        "Glucose": 178,
        "BloodPressure": 86,
        "SkinThickness": 35,
        "Insulin": 190,
        "BMI": 36.5,
        "DiabetesPedigreeFunction": 0.780,
        "Age": 54,
    },
}

profil_choisi = st.selectbox(
    "📋 Remplir rapidement avec un patient type (optionnel) :",
    options=list(PROFILS_TYPES.keys()),
)
valeurs_profil = PROFILS_TYPES[profil_choisi]


# ---------------------------------------------------------------------------
# 5. zone principale : formulaire de saisie des 8 variables
# ---------------------------------------------------------------------------
with st.form("saisie_patient"):
    colonnes = st.columns(2)
    valeurs = {}
    for i, v in enumerate(VARIABLES):
        etiquette = v["libelle"] + (f" ({v['unite']})" if v["unite"] else "")
        val_init = valeurs_profil[v["nom"]]
        with colonnes[i % 2]:
            if v["type"] == "int":
                valeurs[v["nom"]] = st.number_input(
                    etiquette,
                    min_value=int(v["min"]),
                    max_value=int(v["max"]),
                    value=int(val_init),
                    step=1,
                    key=f"{profil_choisi}_{v['nom']}",
                )
            else:
                valeurs[v["nom"]] = st.number_input(
                    etiquette,
                    min_value=float(v["min"]),
                    max_value=float(v["max"]),
                    value=float(val_init),
                    step=0.1 if v["max"] > 10 else 0.01,
                    format="%.1f" if v["max"] > 10 else "%.3f",
                    key=f"{profil_choisi}_{v['nom']}",
                )

    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        envoye = st.form_submit_button("🔍 Prédire avec le modèle choisi", type="primary", use_container_width=True)
    with btn_col2:
        comparer = st.form_submit_button("📊 Comparer les 10 modèles sauvegardés", use_container_width=True)


# ---------------------------------------------------------------------------
# 6. extension 2 : Validation médicale (Glucose, BloodPressure ou BMI == 0)
# ---------------------------------------------------------------------------
if envoye or comparer:
    champs_impossibles = []
    if valeurs["Glucose"] == 0:
        champs_impossibles.append("Glucose (0 mg/dL)")
    if valeurs["BloodPressure"] == 0:
        champs_impossibles.append("Pression artérielle (0 mm Hg)")
    if valeurs["BMI"] == 0:
        champs_impossibles.append("Indice de masse corporelle / BMI (0 kg/m²)")

    if champs_impossibles:
        st.warning(
            "⚠️ **Attention (Validation médicale) :** Les valeurs suivantes valent 0, "
            "ce qui est médicalement impossible pour un patient vivant : **"
            + ", ".join(champs_impossibles)
            + "**. Les résultats peuvent être faussés.",
            icon="🩺",
        )


# ---------------------------------------------------------------------------
# 7. prédiction avec le modèle sélectionné / suggestion IA
# ---------------------------------------------------------------------------
if envoye:
    patient = pd.DataFrame([valeurs], columns=FEATURES)

    modele = charger_modele(choix["fichier"])
    classe = int(modele.predict(patient)[0])
    probas = modele.predict_proba(patient)[0]  # [P(classe 0), P(classe 1)]
    p_diab = float(probas[1])

    st.divider()
    st.subheader(f"Résultat — Modèle {choix['nom']}")

    r1, r2, r3 = st.columns(3)
    r1.metric("Prédiction", CLASSES[str(classe)])
    r2.metric("Probabilité d'être diabétique", f"{p_diab:.1%}")
    r3.metric("Confiance dans la prédiction", f"{probas[classe]:.1%}")

    if classe == 1:
        st.error(f"Le modèle **{choix['nom']}** classe ce patient comme **diabétique**.", icon="🔴")
    else:
        st.success(f"Le modèle **{choix['nom']}** classe ce patient comme **non diabétique**.", icon="🟢")

    st.write("Probabilité d'être diabétique")
    st.progress(p_diab, text=f"{p_diab:.1%}")

    st.bar_chart(
        pd.DataFrame({"Probabilité": probas}, index=[CLASSES["0"], CLASSES["1"]]),
        horizontal=True,
        height=180,
    )

    with st.expander("Données envoyées au modèle"):
        st.dataframe(patient, hide_index=True, use_container_width=True)


# ---------------------------------------------------------------------------
# 8. extension 3 : Comparaison des 10 modèles sauvegardés sur le même patient
# ---------------------------------------------------------------------------
if comparer:
    patient = pd.DataFrame([valeurs], columns=FEATURES)
    st.divider()
    st.subheader("📊 Comparaison des 10 modèles sauvegardés")

    lignes_comp = []
    for m in meta["modeles"]:
        mod = charger_modele(m["fichier"])
        prob_1 = float(mod.predict_proba(patient)[0][1])
        pred_cls = int(mod.predict(patient)[0])
        etiquette_mod = f"[{m['critere'].upper()} #{m['rang']}] {m['nom']}"
        lignes_comp.append(
            {
                "Modèle (Critère & Rang)": etiquette_mod,
                "Probabilité diabétique": prob_1,
                "Verdict": CLASSES[str(pred_cls)],
            }
        )

    df_comp = pd.DataFrame(lignes_comp)

    # graphique en barres des probabilités des 10 modèles
    st.bar_chart(
        df_comp.set_index("Modèle (Critère & Rang)")["Probabilité diabétique"],
        horizontal=True,
        height=400,
    )

    # tableau détaillé des probabilités et verdicts
    df_affichage = df_comp.copy()
    df_affichage["Probabilité diabétique"] = df_affichage["Probabilité diabétique"].map(lambda x: f"{x:.1%}")
    st.dataframe(df_affichage, hide_index=True, use_container_width=True)