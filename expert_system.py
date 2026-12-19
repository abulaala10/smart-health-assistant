# expert_system.py
# Rule-based Expert System built from scratch (no sklearn).
# Part 1: facts from patient data   Part 2: rule base   Part 3: forward chaining + explanation
# EDUCATIONAL ONLY - these simplified rules are NOT medical advice.

DISCLAIMER = ("DISCLAIMER: This is an educational student project, not medical advice. "
              "Always consult a qualified doctor about your health.")


# ---------------------------------------------------------------
# Part 1: turn raw patient data into simple "facts"
# ---------------------------------------------------------------
def patient_to_facts(p):
    """p is a dict like {"age": 58, "systolic_bp": 150, ...}. Returns a set of fact names."""
    facts = set()

    # measurements -> facts (simplified teaching thresholds)
    if p.get("age", 0) >= 55:
        facts.add("age_over_55")
    if p.get("systolic_bp", 0) >= 140:
        facts.add("high_blood_pressure")
    if p.get("cholesterol", 0) >= 240:
        facts.add("high_cholesterol")
    if p.get("fasting_glucose", 0) >= 126:
        facts.add("high_blood_sugar")
    if p.get("bmi", 0) >= 30:
        facts.add("obesity")

    # yes/no symptoms and habits -> facts
    for key in ["smoker", "chest_pain", "shortness_of_breath", "fainting",
                "fever", "cough", "body_ache", "sore_throat", "excessive_thirst",
                "frequent_urination"]:
        if p.get(key, False):
            facts.add(key)
    return facts


# ---------------------------------------------------------------
# Part 2: the rule base (a Python list)
# Each rule: id, if (ALL of these facts must be true), then (new fact), why (plain-English reason)
# Rules whose "then" starts with "advice_" give the final advice.
# ---------------------------------------------------------------
RULES = [
    # --- stage 1: combine basic facts into higher-level facts ---
    {"id": "R1", "if": ["high_blood_pressure", "high_cholesterol"],
     "then": "multiple_heart_risk_factors",
     "why": "High blood pressure together with high cholesterol raises heart risk."},
    {"id": "R2", "if": ["smoker", "high_blood_pressure"],
     "then": "multiple_heart_risk_factors",
     "why": "Smoking together with high blood pressure raises heart risk."},
    {"id": "R3", "if": ["obesity", "high_blood_sugar"],
     "then": "metabolic_risk",
     "why": "Obesity together with high blood sugar suggests metabolic (diabetes) risk."},
    {"id": "R4", "if": ["excessive_thirst", "frequent_urination"],
     "then": "possible_high_blood_sugar_symptoms",
     "why": "Excessive thirst with frequent urination can be a sign of high blood sugar."},
    {"id": "R5", "if": ["fever", "cough", "body_ache"],
     "then": "possible_flu_like_illness",
     "why": "Fever, cough and body aches together look like a flu-like illness."},
    {"id": "R6", "if": ["chest_pain", "shortness_of_breath"],
     "then": "possible_cardiac_emergency",
     "why": "Chest pain with shortness of breath can be a warning sign of a heart emergency."},
    {"id": "R7", "if": ["chest_pain", "fainting"],
     "then": "possible_cardiac_emergency",
     "why": "Chest pain with fainting can be a warning sign of a heart emergency."},

    # --- stage 2: chain higher-level facts into more conclusions ---
    {"id": "R8", "if": ["multiple_heart_risk_factors", "age_over_55"],
     "then": "high_heart_risk",
     "why": "Several heart risk factors at age 55 or older mean higher overall heart risk."},
    {"id": "R9", "if": ["multiple_heart_risk_factors", "chest_pain"],
     "then": "high_heart_risk",
     "why": "Several heart risk factors plus chest pain mean higher overall heart risk."},

    # --- stage 3: final advice ---
    {"id": "R10", "if": ["possible_cardiac_emergency"],
     "then": "advice_emergency",
     "why": "A possible heart emergency needs urgent care."},
    {"id": "R11", "if": ["high_heart_risk"],
     "then": "advice_see_doctor_soon",
     "why": "High heart risk should be checked by a doctor."},
    {"id": "R12", "if": ["metabolic_risk"],
     "then": "advice_see_doctor_soon",
     "why": "Possible diabetes risk should be checked by a doctor."},
    {"id": "R13", "if": ["possible_high_blood_sugar_symptoms"],
     "then": "advice_see_doctor_soon",
     "why": "These symptoms should be checked with a blood sugar test."},
    {"id": "R14", "if": ["possible_flu_like_illness"],
     "then": "advice_rest_and_monitor",
     "why": "Flu-like illness usually needs rest and fluids, and a doctor if it worsens."},
    {"id": "R15", "if": ["high_blood_pressure"],
     "then": "advice_check_blood_pressure",
     "why": "High blood pressure readings should be re-checked and discussed with a doctor."},
    {"id": "R16", "if": ["ml_high_risk"],
     "then": "advice_ml_high_risk",
     "why": "The machine learning model estimated a high heart disease risk."}, 
]

ADVICE_TEXT = {
    "advice_emergency": "URGENT: seek emergency medical care or call your local emergency number NOW.",
    "advice_see_doctor_soon": "See a doctor soon for a proper check-up.",
    "advice_check_blood_pressure": "Re-check your blood pressure and discuss it with a doctor.",
    "advice_rest_and_monitor": "Rest, drink fluids, and see a doctor if symptoms get worse or last more than a few days.",
    "advice_ml_high_risk": "A machine learning model estimated a higher heart disease risk for these values; please have it checked by a doctor.",
}
# Order for showing advice, most serious first
ADVICE_ORDER = ["advice_emergency", "advice_see_doctor_soon", "advice_ml_high_risk",
                "advice_check_blood_pressure", "advice_rest_and_monitor"]


# ---------------------------------------------------------------
# Part 3: forward chaining engine
# ---------------------------------------------------------------
def forward_chain(initial_facts, rules=RULES):
    """
    Keep applying rules until nothing new can be concluded.
    Returns (all_facts, fired_rules). fired_rules keeps the ORDER rules fired in.
    """
    facts = set(initial_facts)
    fired = []                        # rules that added a new fact, in order
    changed = True
    while changed:                    # repeat until a full pass adds nothing
        changed = False
        for rule in rules:
            all_conditions_true = all(c in facts for c in rule["if"])
            is_new = rule["then"] not in facts
            if all_conditions_true and is_new:
                facts.add(rule["then"])
                fired.append(rule)
                changed = True
    return facts, fired


def explain(fired):
    """Return text lines saying which rules fired and why."""
    lines = []
    for r in fired:
        lines.append(f"{r['id']}: IF {' AND '.join(r['if'])} THEN {r['then']}  ({r['why']})")
    return lines


def get_advice(facts):
    """Collect advice texts, most serious first. Always ends with the see-a-doctor reminder."""
    advice = [ADVICE_TEXT[a] for a in ADVICE_ORDER if a in facts]
    if not advice:
        advice.append("No specific warning signs found from the information given. "
                      "Keep healthy habits (balanced diet, exercise, regular check-ups).")
    advice.append("If you feel unwell, or symptoms are serious or getting worse, see a doctor.")
    return advice


def run_expert_system(patient, extra_facts=None):
    """
    Full pipeline for one patient.
    extra_facts lets us add facts from elsewhere, e.g. {"ml_high_risk"} from a trained model.
    """
    facts = patient_to_facts(patient)
    if extra_facts:
        facts |= set(extra_facts)
    all_facts, fired = forward_chain(facts)
    return {
        "start_facts": sorted(facts),
        "all_facts": sorted(all_facts),
        "fired_rules": fired,
        "explanation": explain(fired),
        "advice": get_advice(all_facts),
        "disclaimer": DISCLAIMER,
    }


def print_report(result):
    print("Starting facts:", ", ".join(result["start_facts"]) or "(none)")
    print("\nRules that fired (in order):")
    for line in result["explanation"] or ["(no rules fired)"]:
        print("  ", line)
    print("\nAdvice:")
    for a in result["advice"]:
        print("  -", a)
    print("\n" + result["disclaimer"])


if __name__ == "__main__":
    demo = {"age": 60, "systolic_bp": 155, "cholesterol": 260, "smoker": True}
    print_report(run_expert_system(demo))