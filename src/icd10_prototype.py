import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Навчальний набір даних (атрибути з ПР-2)
data = [
    # J06.9 — Гострі інфекції верхніх дихальних шляхів неуточнені
    ("першіння в горлі, нежить, чхання, легка слабкість", 37.2, 28, "therapist", "J06.9"),
    ("закладеність носа, біль у горлі, сухий покашлювання", 37.4, 34, "therapist", "J06.9"),
    ("нежить, першіння в горлі, чхання, помірна слабкість", 37.1, 8, "pediatrician", "J06.9"),
    ("біль у горлі, закладеність носа, легкий кашель без задишки", 37.3, 41, "therapist", "J06.9"),
    ("нежить, чхання, першіння у горлі", 37.0, 19, "therapist", "J06.9"),
    ("закладеність носа та біль у горлі два дні", 37.2, 6, "pediatrician", "J06.9"),

    # J18.9 — Пневмонія неуточнена
    ("висока температура, вологий кашель, задишка, біль у грудях при вдиху", 39.1, 45, "pulmonologist", "J18.9"),
    ("лихоманка, кашель з мокротинням, задишка при навантаженні, слабкість", 38.9, 52, "therapist", "J18.9"),
    ("температура тримається 4 дні, вологий кашель, задишка, озноб", 39.3, 39, "pulmonologist", "J18.9"),
    ("кашель з мокротинням, задишка, висока температура, біль у грудях", 38.8, 61, "therapist", "J18.9"),
    ("озноб, вологий кашель, задишка, слабкість", 39.0, 47, "pulmonologist", "J18.9"),
    ("висока температура, задишка, вологий кашель", 38.7, 33, "therapist", "J18.9"),

    # J45.9 — Астма неуточнена
    ("свистяче дихання, напади задухи, сухий кашель вночі, стиснення в грудях", 36.7, 25, "pulmonologist", "J45.9"),
    ("ускладнене дихання зі свистом, задуха після пилу або холоду", 36.8, 14, "pediatrician", "J45.9"),
    ("напади задухи, свистяче дихання, нічний кашель", 36.6, 37, "pulmonologist", "J45.9"),
    ("задуха, свист при видиху, відчуття стиснення у грудях", 36.9, 29, "therapist", "J45.9"),
    ("сухий кашель вночі, свистяче дихання, задуха", 36.7, 11, "pediatrician", "J45.9"),
    ("напади задухи та свистяче дихання", 36.8, 44, "pulmonologist", "J45.9"),

    # I10 — Есенціальна (первинна) гіпертензія
    ("головний біль у потилиці, запаморочення, шум у вухах, підвищений тиск", 36.6, 56, "cardiologist", "I10"),
    ("тисне в потилиці, запаморочення, мушки перед очима, високий тиск", 36.7, 63, "therapist", "I10"),
    ("головний біль у потилиці, серцебиття, запаморочення", 36.6, 49, "cardiologist", "I10"),
    ("запаморочення, шум у вухах, біль у потилиці зранку", 36.5, 58, "therapist", "I10"),
    ("головний біль у потилиці, підвищений тиск, слабкість", 36.7, 51, "cardiologist", "I10"),
    ("шум у вухах, запаморочення, біль у потилиці", 36.6, 60, "therapist", "I10"),

    # K29.7 — Гастрит неуточнений
    ("печія, біль у верхній частині живота натщесерце, нудота", 36.7, 31, "therapist", "K29.7"),
    ("біль в епігастрії після їжі, печія, кисла відрижка, нудота", 36.8, 27, "therapist", "K29.7"),
    ("печія, нудота, дискомфорт і біль у верхній частині живота", 36.6, 36, "therapist", "K29.7"),
    ("біль у верхній частині живота, печія, відрижка", 36.7, 23, "therapist", "K29.7"),
    ("нудота, печія, пекучий біль у животі вище пупка", 36.8, 42, "therapist", "K29.7"),
    ("печія та біль у верхній частині живота", 36.7, 35, "therapist", "K29.7"),
]

df = pd.DataFrame(
    data,
    columns=["complaints_text", "body_temp", "patient_age", "doctor_specialty", "icd10_code"],
)

# 2. Препроцесинг та класифікатор
preprocessor = ColumnTransformer(
    transformers=[
        ("text", TfidfVectorizer(ngram_range=(1, 2), lowercase=True), "complaints_text"),
        ("num", StandardScaler(), ["body_temp", "patient_age"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["doctor_specialty"]),
    ]
)

model = Pipeline(
    steps=[
        ("prep", preprocessor),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ]
)

X = df[["complaints_text", "body_temp", "patient_age", "doctor_specialty"]]
y = df["icd10_code"]
model.fit(X, y)

SYMPTOM_KEYWORDS = [
    "нежить", "горлі", "чхання", "закладеність", "кашель",
    "висока температура", "лихоманка", "мокротинням", "задишка", "озноб",
    "свистяче дихання", "задухи", "свистом", "стиснення",
    "головний біль", "потилиці", "запаморочення", "шум у вухах", "тиск",
    "печія", "живота", "нудота", "відрижка",
]


def extract_symptoms(text: str) -> list[str]:
    text_l = text.lower()
    found = [kw for kw in SYMPTOM_KEYWORDS if kw in text_l]
    return found if found else ["симптоми не розпізнано чітко"]


def predict_icd10(
    complaints_text: str | None,
    body_temp: float | None,
    patient_age: int | None,
    doctor_specialty: str,
    auto_threshold: float = 0.75,
    review_threshold: float = 0.50,
) -> dict:
    # Fallback при відсутності критичних вхідних даних
    if not complaints_text or not complaints_text.strip() or body_temp is None or patient_age is None:
        return {
            "status": "fallback_missing_data",
            "mode": "manual_icd10_search",
            "message": "Недостатньо даних для підказки. Перехід на ручний пошук по МКХ-10.",
            "top_suggestions": [],
            "highlighted_symptoms": [],
        }

    sample = pd.DataFrame([{
        "complaints_text": complaints_text,
        "body_temp": float(body_temp),
        "patient_age": int(patient_age),
        "doctor_specialty": doctor_specialty,
    }])

    probs = model.predict_proba(sample)[0]
    classes = model.classes_
    top_idx = np.argsort(probs)[::-1][:3]

    top_suggestions = [
        {"code": str(classes[i]), "confidence": round(float(probs[i]), 3)}
        for i in top_idx
    ]
    best_conf = top_suggestions[0]["confidence"]
    symptoms = extract_symptoms(complaints_text)

    if best_conf >= auto_threshold:
        status = "quick_suggestions"
        mode = "fast_assist"
        message = "Висока впевненість: виведено швидкі підказки МКХ-10 у точці DP-03."
    elif best_conf >= review_threshold:
        status = "careful_human_review"
        mode = "assisted_review"
        message = "Середня впевненість: потрібна обережна перевірка лікарем у точці DP-03."
    else:
        status = "low_confidence_fallback"
        mode = "manual_icd10_search"
        message = "Низька впевненість: автопідказку відхилено, рекомендовано ручний пошук по МКХ-10."

    return {
        "status": status,
        "mode": mode,
        "message": message,
        "top_suggestions": top_suggestions,
        "highlighted_symptoms": symptoms,
    }


if __name__ == "__main__":
    test_cases = [
        ("нежить, першіння в горлі, чхання", 37.1, 30, "therapist", "J06.9"),
        ("висока температура, вологий кашель, задишка, озноб", 39.1, 48, "pulmonologist", "J18.9"),
        ("свистяче дихання, напади задухи, нічний кашель", 36.7, 26, "pulmonologist", "J45.9"),
        ("головний біль у потилиці, запаморочення, шум у вухах", 36.6, 57, "cardiologist", "I10"),
        ("печія, біль у верхній частині живота, нудота", 36.7, 32, "therapist", "K29.7"),
        ("сухий кашель, субфебрилітет, легка слабкість", 37.5, 38, "therapist", "J06.9"),
        ("задишка, сухий кашель, серцебиття при ходьбі", 36.8, 62, "cardiologist", "I10"),
        ("закладеність носа, чхання після прибирання", 36.6, 22, "therapist", "manual_or_allergy"),
        ("", 37.0, 29, "therapist", "fallback_missing_data"),
        ("біль у верхній частині живота після їжі, печія", 36.7, 35, "therapist", "K29.7"),
    ]

    for idx, (text, temp, age, spec, expected) in enumerate(test_cases, start=1):
        res = predict_icd10(text, temp, age, spec)
        top_str = (
            ", ".join(f"{s['code']} ({s['confidence']})" for s in res["top_suggestions"])
            if res["top_suggestions"]
            else "немає підказок"
        )
        print(f"#{idx:02d} | status={res['status']} | top3=[{top_str}] | expected={expected}")