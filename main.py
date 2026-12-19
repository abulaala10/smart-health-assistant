# app.py - Smart Health Assistant (Streamlit front end)
# EDUCATIONAL STUDENT PROJECT - NOT MEDICAL ADVICE.
# Run with:  streamlit run app.py
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "Src"))
import decision_tree_scratch as dts      # our from-scratch Decision Tree
import expert_system as es               # our from-scratch Expert System

DATA = BASE / "Data"
if not (DATA / "heart_train.csv").exists():   # files uploaded to the repo root instead
    DATA = BASE
RESULT = BASE / "Result"

# ---- settings (match your own results) ----
K_CLUSTERS = 3              # the k you chose in the K-means step
TREE_DEPTH = 3              # best depth from cross-validation
CLUSTER_COLS = ["age", "trestbps", "chol", "thalach", "oldpeak"]
NB_ACCURACY = 0.82          # Naive Bayes accuracy from repeated cross-validation
COST_MAE = 2400             # tuned Random Forest typical error (MAE)
COST_R2_CV = 0.84           # tuned Random Forest cross-validation R2

st.set_page_config(page_title="Smart Health Assistant", page_icon="🩺", layout="wide")


# ---------------------------------------------------------------
# Load data and train all models ONCE (Streamlit caches the result)
# ---------------------------------------------------------------
@st.cache_resource(show_spinner="Loading data and training models...")
def load_models():
    heart = pd.concat([pd.read_csv(DATA / "heart_train.csv"),
                       pd.read_csv(DATA / "heart_test.csv")]).reset_index(drop=True)
    feature_cols = [c for c in heart.columns if c != "target"]
    X, y = heart[feature_cols].values, heart["target"].values

    nb = GaussianNB().fit(X, y)
    tree = dts.DecisionTreeScratch(max_depth=TREE_DEPTH, criterion="gini").fit(X, y)

    scaler = StandardScaler().fit(heart[CLUSTER_COLS])
    km = KMeans(n_clusters=K_CLUSTERS, n_init=10, random_state=42).fit(scaler.transform(heart[CLUSTER_COLS]))
    heart["cluster"] = km.labels_
    profile = heart.groupby("cluster").agg(patients=("age", "size"),
                                           disease_rate=("target", "mean"),
                                           avg_age=("age", "mean"))
    profile["rank"] = profile["disease_rate"].rank(method="first").astype(int)

    ins = pd.concat([pd.read_csv(DATA / "insurance_train.csv"),
                     pd.read_csv(DATA / "insurance_test.csv")]).reset_index(drop=True)
    cost_cols = [c for c in ins.columns if c != "charges"]
    rf = RandomForestRegressor(n_estimators=200, max_depth=5, min_samples_leaf=10,
                               random_state=42).fit(ins[cost_cols], ins["charges"])

    return {"heart": heart, "feature_cols": feature_cols, "nb": nb, "tree": tree,
            "scaler": scaler, "km": km, "profile": profile, "rf": rf, "cost_cols": cost_cols}


# ---------------------------------------------------------------
# The final message shown after EVERY result (same structure each time)
# ---------------------------------------------------------------
BOX = {"emergency": st.error, "soon": st.warning, "monitor": st.info,
       "neutral": st.info, "ok": st.success}


def level_from_facts(facts):
    """Turn the expert system's advice facts into one urgency level."""
    facts = set(facts)
    if "advice_emergency" in facts:
        return "emergency"
    if facts & {"advice_see_doctor_soon", "advice_ml_high_risk", "advice_check_blood_pressure"}:
        return "soon"
    if "advice_rest_and_monitor" in facts:
        return "monitor"
    return "ok"


HEADLINES = {
    "emergency": "Urgent: seek emergency medical care now.",
    "soon": "Please arrange a check-up with a doctor.",
    "monitor": "Rest and monitor your symptoms. See a doctor if they get worse.",
    "ok": "No warning signs were found from the information you gave.",
}


def final_message(level, headline, meaning, next_steps, reliability):
    st.divider()
    st.subheader("Summary")
    BOX[level](f"**{headline}**")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**What this means**")
        st.write(meaning)
    with c2:
        st.markdown("**What to do next**")
        for step in next_steps:
            st.markdown(f"- {step}")
    with c3:
        st.markdown("**How reliable is this?**")
        st.write(reliability)
    st.caption(es.DISCLAIMER)


def show_expert_details(result):
    with st.expander("Why this advice? (rules that fired)"):
        st.write("**Starting facts:** " + (", ".join(result["start_facts"]) or "none"))
        if result["explanation"]:
            for line in result["explanation"]:
                st.markdown(f"- `{line}`")
        else:
            st.write("No rules fired.")


# ---------------------------------------------------------------
# Tab 1: heart disease risk
# ---------------------------------------------------------------
HEART_DEFAULTS = {"h_age": 55, "h_sex": "Male", "h_cp": 0, "h_trestbps": 130, "h_chol": 240,
                  "h_fbs": "No", "h_restecg": 0, "h_thalach": 150, "h_exang": "No",
                  "h_oldpeak": 1.0, "h_slope": 1, "h_ca": 0, "h_thal": 2}


def fill_sample(models):
    """Button callback: copy a random dataset patient into the form."""
    row = models["heart"].sample(1).iloc[0]
    st.session_state.update({
        "h_age": int(row["age"]), "h_sex": "Male" if row["sex"] == 1 else "Female",
        "h_cp": int(row["cp"]), "h_trestbps": int(row["trestbps"]), "h_chol": int(row["chol"]),
        "h_fbs": "Yes" if row["fbs"] == 1 else "No", "h_restecg": int(row["restecg"]),
        "h_thalach": int(row["thalach"]), "h_exang": "Yes" if row["exang"] == 1 else "No",
        "h_oldpeak": float(row["oldpeak"]), "h_slope": int(row["slope"]),
        "h_ca": int(row["ca"]), "h_thal": int(row["thal"]),
    })
    st.session_state["sample_used"] = True


def heart_tab(models):
    st.subheader("Heart disease risk check")
    st.write("Enter the patient's values, or load a sample patient from the dataset to try the app.")
    for key, value in HEART_DEFAULTS.items():
        st.session_state.setdefault(key, value)
    st.button("Load a sample patient", on_click=fill_sample, args=(models,))

    with st.form("heart_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input("Age (years)", 1, 120, key="h_age")
            sex = st.selectbox("Sex", ["Male", "Female"], key="h_sex")
            trestbps = st.number_input("Resting blood pressure (mm Hg)", 80, 250, key="h_trestbps")
            chol = st.number_input("Cholesterol (mg/dl)", 100, 600, key="h_chol")
            thalach = st.number_input("Maximum heart rate achieved", 60, 220, key="h_thalach")
        with c2:
            fbs = st.selectbox("Fasting blood sugar above 120 mg/dl?", ["No", "Yes"], key="h_fbs")
            exang = st.selectbox("Chest pain during exercise?", ["No", "Yes"], key="h_exang")
            oldpeak = st.number_input("ST depression (oldpeak)", 0.0, 7.0, step=0.1, key="h_oldpeak")
            cp = st.selectbox("Chest pain type (dataset code)", [0, 1, 2, 3], key="h_cp")
        with c3:
            restecg = st.selectbox("Resting ECG result (dataset code)", [0, 1, 2], key="h_restecg")
            slope = st.selectbox("Slope of peak exercise ST segment (code)", [0, 1, 2], key="h_slope")
            ca = st.selectbox("Number of major vessels coloured", [0, 1, 2, 3, 4], key="h_ca")
            thal = st.selectbox("Thal (dataset code)", [0, 1, 2, 3], key="h_thal")
        submitted = st.form_submit_button("Check heart risk", type="primary")

    if not submitted:
        return

    patient = {"age": age, "sex": 1 if sex == "Male" else 0, "cp": cp, "trestbps": trestbps,
               "chol": chol, "fbs": 1 if fbs == "Yes" else 0, "restecg": restecg,
               "thalach": thalach, "exang": 1 if exang == "Yes" else 0, "oldpeak": oldpeak,
               "slope": slope, "ca": ca, "thal": thal}
    x = np.array([[patient[c] for c in models["feature_cols"]]], dtype=float)

    nb_prob = float(models["nb"].predict_proba(x)[0][1])
    tree_pred = int(models["tree"].predict(x)[0])

    cluster_row = pd.DataFrame([[patient[c] for c in CLUSTER_COLS]], columns=CLUSTER_COLS)
    cluster_id = int(models["km"].predict(models["scaler"].transform(cluster_row))[0])
    info = models["profile"].loc[cluster_id]

    es_patient = {"age": age, "systolic_bp": trestbps, "cholesterol": chol}
    extra = {"ml_high_risk"} if nb_prob >= 0.5 else set()
    result = es.run_expert_system(es_patient, extra_facts=extra)

    st.divider()
    st.subheader("Results")
    m1, m2, m3 = st.columns(3)
    m1.metric("Naive Bayes score", f"{nb_prob:.0%}")
    m2.metric("Decision Tree (our code)", "Likely" if tree_pred == 1 else "Less likely")
    m3.metric("Patient group (K-means)", f"{int(info['rank'])} of {K_CLUSTERS}")
    st.progress(min(max(nb_prob, 0.0), 1.0), text="Model score for heart disease")
    st.caption(f"Group {int(info['rank'])} (1 = lowest past disease rate): {int(info['patients'])} similar "
               f"patients in our data, {info['disease_rate']:.0%} had heart disease, average age {info['avg_age']:.0f}.")
    if st.session_state.get("sample_used"):
        st.caption("Demo note: sample patients come from the training data, so this is not a fair test.")
    show_expert_details(result)

    level = level_from_facts(result["all_facts"])
    if tree_pred == 1 or nb_prob >= 0.5:
        level = "soon" if level in ("ok", "monitor") else level
    headline = HEADLINES[level]
    meaning = (f"The Naive Bayes model gave a {nb_prob:.0%} score and our Decision Tree says heart disease is "
               f"{'likely' if tree_pred == 1 else 'less likely'}. Patients with similar measurements had a "
               f"{info['disease_rate']:.0%} heart disease rate in our data. This is a pattern in past data, not a diagnosis.")
    reliability = (f"The Naive Bayes model was right about {NB_ACCURACY:.0%} of the time in our repeated tests on "
                   f"302 patients, so roughly 1 prediction in {round(1 / (1 - NB_ACCURACY))} can be wrong. "
                   "The dataset is small and the tool has not been clinically validated.")
    final_message(level, headline, meaning, result["advice"], reliability)


# ---------------------------------------------------------------
# Tab 2: medical cost estimate
# ---------------------------------------------------------------
def cost_tab(models):
    st.subheader("Medical cost estimate")
    st.write("Estimates yearly medical charges from a US insurance dataset (a learning exercise).")
    with st.form("cost_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input("Age", 18, 100, 35)
            sex = st.selectbox("Sex", ["male", "female"])
        with c2:
            bmi = st.number_input("BMI", 10.0, 60.0, 27.0, step=0.1)
            children = st.number_input("Number of children", 0, 10, 0)
        with c3:
            smoker = st.selectbox("Smoker", ["no", "yes"])
            region = st.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"])
        submitted = st.form_submit_button("Estimate cost", type="primary")

    if not submitted:
        return

    row = {c: 0 for c in models["cost_cols"]}
    row.update({"age": age, "bmi": bmi, "children": children})
    row["sex_male"] = 1 if sex == "male" else 0
    row["smoker_yes"] = 1 if smoker == "yes" else 0
    if f"region_{region}" in row:
        row[f"region_{region}"] = 1
    estimate = float(models["rf"].predict(pd.DataFrame([row])[models["cost_cols"]])[0])
    low, high = max(estimate - COST_MAE, 0), estimate + COST_MAE

    st.divider()
    st.subheader("Results")
    st.metric("Estimated yearly charges (US dollars)", f"{estimate:,.0f}")
    st.caption(f"Likely range: about {low:,.0f} to {high:,.0f}")

    meaning = (f"For these details the model estimates about {estimate:,.0f} US dollars per year. "
               "In this dataset, smoking is the strongest pattern linked to higher charges, but that "
               "does not prove it is the only cause.")
    steps = ["Use this only as a rough learning example.",
             "Ask a real insurer or hospital for actual costs.",
             "Talk to a doctor for any health concern."]
    reliability = (f"Typical error is about {COST_MAE:,} US dollars (R2 about {COST_R2_CV} in cross-validation). "
                   "Trained on US insurance data, so it does not reflect Pakistani hospital costs.")
    final_message("neutral", f"Estimated yearly charges: about {estimate:,.0f} US dollars.",
                  meaning, steps, reliability)


# ---------------------------------------------------------------
# Tab 3: expert system (symptoms)
# ---------------------------------------------------------------
SYMPTOMS = [("smoker", "I smoke"), ("chest_pain", "Chest pain"),
            ("shortness_of_breath", "Shortness of breath"), ("fainting", "Fainted recently"),
            ("fever", "Fever"), ("cough", "Cough"), ("body_ache", "Body aches"),
            ("excessive_thirst", "Unusually thirsty"), ("frequent_urination", "Urinating much more often")]


def symptom_tab():
    st.subheader("Symptom and measurement advice (expert system)")
    st.write("Rule-based advice with an explanation of which rules fired. Enter 0 for any measurement you do not know.")
    with st.form("symptom_form"):
        c1, c2 = st.columns(2)
        with c1:
            age = st.number_input("Age", 1, 120, 40, key="s_age")
            bp = st.number_input("Systolic blood pressure (top number, mm Hg)", 0, 260, 0, key="s_bp")
            chol = st.number_input("Total cholesterol (mg/dl)", 0, 600, 0, key="s_chol")
            glucose = st.number_input("Fasting blood sugar (mg/dl)", 0, 600, 0, key="s_glu")
            bmi = st.number_input("BMI", 0.0, 60.0, 0.0, step=0.1, key="s_bmi")
        with c2:
            st.write("Symptoms and habits")
            checks = {key: st.checkbox(label, key=f"s_{key}") for key, label in SYMPTOMS}
        submitted = st.form_submit_button("Get advice", type="primary")

    if not submitted:
        return

    patient = {"age": age, "systolic_bp": bp, "cholesterol": chol,
               "fasting_glucose": glucose, "bmi": bmi, **checks}
    result = es.run_expert_system(patient)
    level = level_from_facts(result["all_facts"])

    st.divider()
    st.subheader("Results")
    show_expert_details(result)

    meaning = ("The expert system applied its IF-THEN rules to the facts you gave and chained them "
               "together. Open 'Why this advice?' to see each rule that fired.")
    reliability = ("Rule-based advice covers only a small set of conditions and uses simplified "
                   "thresholds written by a student. It cannot diagnose anything.")
    final_message(level, HEADLINES[level], meaning, result["advice"], reliability)


# ---------------------------------------------------------------
# Tab 4: about
# ---------------------------------------------------------------
def about_tab():
    st.subheader("About this project")
    st.write("Smart Health Assistant is an educational semester project for BS Artificial Intelligence. "
             "It combines machine learning models and a rule-based expert system.")
    st.markdown("**What is inside**\n"
                "- Decision Tree written from scratch (compared with scikit-learn's tree)\n"
                "- Gaussian Naive Bayes\n"
                "- Linear Regression and Random Forest for cost estimation\n"
                "- K-means clustering of patients\n"
                "- Expert system with forward chaining and explanations")
    for title, name in [("Classification comparison (repeated cross-validation)", "model_comparison_repeated_cv.csv"),
                        ("Regression comparison", "model_comparison_regression.csv"),
                        ("K-means cluster profile", "kmeans_cluster_profile.csv")]:
        path = RESULT / name
        if path.exists():
            st.markdown(f"**{title}**")
            st.dataframe(pd.read_csv(path), hide_index=True)
    st.markdown("**Limitations**\n"
                "- Small heart dataset (302 patients after removing duplicates)\n"
                "- Cost data is from US insurance records, not Pakistani hospitals\n"
                "- The heart and cost datasets describe different people\n"
                "- Rules and thresholds are simplified and written by a student\n"
                "- Not clinically validated")


# ---------------------------------------------------------------
# Page layout
# ---------------------------------------------------------------
def main():
    st.title("🩺 Smart Health Assistant")
    st.caption("An educational AI project: machine learning plus a rule-based expert system.")
    with st.sidebar:
        st.header("Important")
        st.warning(es.DISCLAIMER)
        st.write("If you think you are having a medical emergency, contact your local emergency services immediately.")
    needed = ["heart_train.csv", "heart_test.csv", "insurance_train.csv", "insurance_test.csv"]
    missing = [name for name in needed if not (DATA / name).exists()]
    if missing:
        st.error("Required data files are missing from the Data folder: " + ", ".join(missing))
        st.stop()

    models = load_models()
    tab1, tab2, tab3, tab4 = st.tabs(["Heart risk", "Cost estimate", "Symptom advice", "About"])
    with tab1:
        heart_tab(models)
    with tab2:
        cost_tab(models)
    with tab3:
        symptom_tab()
    with tab4:
        about_tab()


main()
