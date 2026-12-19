# main.py - Smart Health Assistant (EDUCATIONAL PROJECT - NOT MEDICAL ADVICE)
# Joins the modules: heart risk (ML), cost estimate (regression), clusters (K-means),
# expert system (rules). DFS and A* are placeholders until we build them.
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "Src"))          # so we can import our own modules
import decision_tree_scratch as dts            # our from-scratch Decision Tree
import expert_system as es                     # our from-scratch Expert System

DATA = BASE / "Data"

# ---- settings you can change ----
K_CLUSTERS = 3                                 # set this to the k YOU chose in the K-means step
CLUSTER_COLS = ["age", "trestbps", "chol", "thalach", "oldpeak"]
TREE_DEPTH = 3                                 # best depth from cross-validation
COST_TYPICAL_ERROR = 2400                      # tuned Random Forest MAE from our results

# (column name, question, lowest allowed, highest allowed, whole number?)
HEART_FIELDS = [
    ("age", "Age in years", 1, 120, True),
    ("sex", "Sex (1 = male, 0 = female)", 0, 1, True),
    ("cp", "Chest pain type code (0 to 3, as in the dataset)", 0, 3, True),
    ("trestbps", "Resting blood pressure (mm Hg)", 80, 250, True),
    ("chol", "Cholesterol (mg/dl)", 100, 600, True),
    ("fbs", "Fasting blood sugar above 120 mg/dl (1 = yes, 0 = no)", 0, 1, True),
    ("restecg", "Resting ECG result code (0 to 2)", 0, 2, True),
    ("thalach", "Maximum heart rate achieved", 60, 220, True),
    ("exang", "Chest pain during exercise (1 = yes, 0 = no)", 0, 1, True),
    ("oldpeak", "ST depression (oldpeak)", 0, 7, False),
    ("slope", "Slope of peak exercise ST segment code (0 to 2)", 0, 2, True),
    ("ca", "Number of major vessels coloured (0 to 4)", 0, 4, True),
    ("thal", "Thal code (0 to 3)", 0, 3, True),
]

SYMPTOMS = [
    ("smoker", "Do you smoke?"),
    ("chest_pain", "Do you have chest pain?"),
    ("shortness_of_breath", "Do you have shortness of breath?"),
    ("fainting", "Have you fainted recently?"),
    ("fever", "Do you have a fever?"),
    ("cough", "Do you have a cough?"),
    ("body_ache", "Do you have body aches?"),
    ("excessive_thirst", "Do you feel unusually thirsty?"),
    ("frequent_urination", "Are you urinating much more often than usual?"),
]


# ---------------------------------------------------------------
# Safe input helpers (keep asking until the answer is valid)
# ---------------------------------------------------------------
def ask_number(prompt, low, high, whole=False):
    while True:
        text = input(f"{prompt} [{low}-{high}]: ").strip()
        try:
            value = float(text)
        except ValueError:
            print("  Please type a number.")
            continue
        if not low <= value <= high:
            print(f"  Please enter a value between {low} and {high}.")
            continue
        return int(value) if whole else value


def ask_yes_no(prompt):
    while True:
        text = input(f"{prompt} (y/n): ").strip().lower()
        if text in ("y", "yes"):
            return True
        if text in ("n", "no"):
            return False
        print("  Please type y or n.")


def ask_choice(prompt, options):
    while True:
        text = input(f"{prompt} {options}: ").strip().lower()
        if text in options:
            return text
        print(f"  Please choose one of: {', '.join(options)}")


def show_disclaimer():
    print("\n" + es.DISCLAIMER)


# ---------------------------------------------------------------
# Load data and train every model once, when the app starts
# ---------------------------------------------------------------
def load_and_train():
    print("Loading data and training models, please wait...")

    # --- heart data (train + test joined: the final app uses all 302 patients) ---
    heart = pd.concat([pd.read_csv(DATA / "heart_train.csv"),
                       pd.read_csv(DATA / "heart_test.csv")]).reset_index(drop=True)
    feature_cols = [c for c in heart.columns if c != "target"]
    X = heart[feature_cols].values
    y = heart["target"].values

    nb = GaussianNB().fit(X, y)                                              # Naive Bayes
    tree = dts.DecisionTreeScratch(max_depth=TREE_DEPTH, criterion="gini").fit(X, y)   # OUR tree

    # --- K-means on the continuous columns only ---
    scaler = StandardScaler().fit(heart[CLUSTER_COLS])
    km = KMeans(n_clusters=K_CLUSTERS, n_init=10, random_state=42).fit(scaler.transform(heart[CLUSTER_COLS]))
    heart["cluster"] = km.labels_
    profile = heart.groupby("cluster").agg(patients=("age", "size"),
                                           disease_rate=("target", "mean"),
                                           avg_age=("age", "mean"))
    profile["rank"] = profile["disease_rate"].rank(method="first").astype(int)  # 1 = lowest rate

    # --- insurance cost model (tuned Random Forest, all rows) ---
    ins = pd.concat([pd.read_csv(DATA / "insurance_train.csv"),
                     pd.read_csv(DATA / "insurance_test.csv")]).reset_index(drop=True)
    cost_cols = [c for c in ins.columns if c != "charges"]
    rf = RandomForestRegressor(n_estimators=200, max_depth=5, min_samples_leaf=10,
                               random_state=42).fit(ins[cost_cols], ins["charges"])

    print("Ready.\n")
    return {"heart": heart, "feature_cols": feature_cols, "nb": nb, "tree": tree,
            "scaler": scaler, "km": km, "profile": profile,
            "rf": rf, "cost_cols": cost_cols}


# ---------------------------------------------------------------
# Menu option 1: heart risk (ML) + cluster + expert system advice
# ---------------------------------------------------------------
def heart_check(app):
    print("\n--- Heart disease risk check ---")
    print("1) Use a sample patient from the dataset (demo)")
    print("2) Enter the values myself")
    mode = ask_choice("Choose", ["1", "2"])

    sample_label = None
    if mode == "1":
        row = app["heart"].sample(1).iloc[0]
        patient = {c: float(row[c]) for c in app["feature_cols"]}
        sample_label = int(row["target"])
        print("\nSample patient:", {k: (int(v) if float(v).is_integer() else v) for k, v in patient.items()})
    else:
        patient = {}
        for name, question, low, high, whole in HEART_FIELDS:
            patient[name] = ask_number(question, low, high, whole)

    x = np.array([[patient[c] for c in app["feature_cols"]]], dtype=float)

    # 1) the two classifiers
    nb_prob = app["nb"].predict_proba(x)[0][1]
    tree_pred = int(app["tree"].predict(x)[0])
    print("\n[Machine learning]")
    print(f"  Naive Bayes score for heart disease : {nb_prob:.0%}")
    print(f"  Our scratch Decision Tree says      : {'heart disease likely' if tree_pred == 1 else 'heart disease less likely'}")
    if sample_label is not None:
        print(f"  (Demo only: this patient was in the training data. Recorded answer = {sample_label}.)")

    # 2) K-means group
    cluster_row = pd.DataFrame([[patient[c] for c in CLUSTER_COLS]], columns=CLUSTER_COLS)
    cluster_id = int(app["km"].predict(app["scaler"].transform(cluster_row))[0])
    info = app["profile"].loc[cluster_id]
    print("\n[Patient group (K-means)]")
    print(f"  Group {int(info['rank'])} of {K_CLUSTERS} (1 = lowest past disease rate). "
          f"{int(info['patients'])} similar patients, {info['disease_rate']:.0%} had heart disease, "
          f"average age {info['avg_age']:.0f}.")

    # 3) expert system, with the ML result passed in as an extra fact
    es_patient = {"age": patient["age"], "systolic_bp": patient["trestbps"], "cholesterol": patient["chol"]}
    extra = {"ml_high_risk"} if nb_prob >= 0.5 else set()
    print("\n[Expert system advice]")
    es.print_report(es.run_expert_system(es_patient, extra_facts=extra))


# ---------------------------------------------------------------
# Menu option 2: medical cost estimate (regression)
# ---------------------------------------------------------------
def cost_estimate(app):
    print("\n--- Medical cost estimate ---")
    age = ask_number("Age", 18, 100, True)
    sex = ask_choice("Sex", ["male", "female"])
    bmi = ask_number("BMI", 10, 60)
    children = ask_number("Number of children", 0, 10, True)
    smoker = ask_choice("Smoker", ["yes", "no"])
    region = ask_choice("Region", ["northeast", "northwest", "southeast", "southwest"])

    row = {c: 0 for c in app["cost_cols"]}                      # one-hot columns start at 0
    row.update({"age": age, "bmi": bmi, "children": children})
    row["sex_male"] = 1 if sex == "male" else 0
    row["smoker_yes"] = 1 if smoker == "yes" else 0
    if f"region_{region}" in row:                               # northeast is the dropped column
        row[f"region_{region}"] = 1

    estimate = app["rf"].predict(pd.DataFrame([row])[app["cost_cols"]])[0]
    print(f"\nEstimated yearly medical charges: about {estimate:,.0f} (US dollars)")
    print(f"Typical error of this model: about +/- {COST_TYPICAL_ERROR:,}.")
    print("Note: trained on US insurance data, so this is NOT a real cost for Pakistan.")
    show_disclaimer()


# ---------------------------------------------------------------
# Menu option 3: expert system on its own
# ---------------------------------------------------------------
def expert_check():
    print("\n--- Expert system (symptoms and measurements) ---")
    print("Type 0 for any measurement you do not know.")
    p = {"age": ask_number("Age", 1, 120, True),
         "systolic_bp": ask_number("Systolic blood pressure (top number, mm Hg)", 0, 260),
         "cholesterol": ask_number("Total cholesterol (mg/dl)", 0, 600),
         "fasting_glucose": ask_number("Fasting blood sugar (mg/dl)", 0, 600),
         "bmi": ask_number("BMI", 0, 60)}
    for key, question in SYMPTOMS:
        p[key] = ask_yes_no(question)
    print()
    es.print_report(es.run_expert_system(p))


def not_built_yet(name):
    print(f"\n{name} is not built yet. It will be added in a later step.")


# ---------------------------------------------------------------
# Main menu
# ---------------------------------------------------------------
def main():
    print("=" * 60)
    print(" SMART HEALTH ASSISTANT  (educational student project)")
    print("=" * 60)
    print(es.DISCLAIMER)
    print()
    app = load_and_train()

    while True:
        print("\nMENU")
        print(" 1) Heart disease risk (ML + patient group + advice)")
        print(" 2) Medical cost estimate")
        print(" 3) Expert system advice from symptoms")
        print(" 4) Diagnostic reasoning search (DFS)   [coming soon]")
        print(" 5) Nearest hospital route (A*)         [coming soon]")
        print(" 0) Exit")
        choice = input("Choose an option: ").strip()

        if choice == "1":
            heart_check(app)
        elif choice == "2":
            cost_estimate(app)
        elif choice == "3":
            expert_check()
        elif choice == "4":
            not_built_yet("DFS")
        elif choice == "5":
            not_built_yet("A*")
        elif choice == "0":
            print("\nGoodbye. Remember: see a doctor for any health concern.")
            break
        else:
            print("Please choose a number from the menu.")


if __name__ == "__main__":
    main()