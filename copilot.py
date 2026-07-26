from google import genai


client = genai.Client()


MODEL_PERFORMANCE = {
    "water_temperature": {
        "display_name": "Water temperature",
        "model": "Classical reservoir",
        "accuracy": 0.9743,
        "threshold": 0.76,
    },
    "dissolved_oxygen": {
        "display_name": "Dissolved oxygen",
        "model": "Classical reservoir",
        "accuracy": 0.9768,
        "threshold": 0.62,
    },
    "salinity": {
        "display_name": "Salinity",
        "model": "QRC",
        "accuracy": 0.7934,
        "threshold": 0.80,
    },
    "ph": {
        "display_name": "pH",
        "model": "Classical reservoir",
        "accuracy": 0.9841,
        "threshold": 0.46,
    },
}


FACTOR_ALIASES = {
    "temperature": "water_temperature",
    "water temperature": "water_temperature",
    "water_temperature": "water_temperature",
    "dissolved oxygen": "dissolved_oxygen",
    "dissolved_oxygen": "dissolved_oxygen",
    "oxygen": "dissolved_oxygen",
    "do": "dissolved_oxygen",
    "salinity": "salinity",
    "ph": "ph",
    "pH": "ph",
}


def get_model_performance(top_driver):
    normalized_driver = str(top_driver).strip().lower()
    factor = FACTOR_ALIASES.get(normalized_driver)

    if factor is None:
        return {
            "display_name": str(top_driver),
            "model": "Unknown",
            "accuracy": None,
            "threshold": None,
        }

    return MODEL_PERFORMANCE[factor]


def generate_copilot_advice(result):
    performance = get_model_performance(result["top_driver"])

    accuracy_text = (
        f'{performance["accuracy"]:.2%}'
        if performance["accuracy"] is not None
        else "Not available"
    )

    threshold_text = (
        f'{performance["threshold"]:.2f}'
        if performance["threshold"] is not None
        else "Not available"
    )

    prompt = f"""
You are an AI Copilot helping a shrimp farmer.

A separate risk model has already calculated the following result:

Pond: {result["pond_id"]}
Risk level: {result["risk_level"]}
Risk score: {result["risk_score"]:.0%}
Main risk factor: {performance["display_name"]}
Selected prediction method: {performance["model"]}
Validation accuracy: {accuracy_text}
Alert threshold: {threshold_text}
Temperature: {result["temperature"]} °C
Rainfall: {result["rainfall"]} mm
Humidity: {result["humidity"]}%

The validation accuracy describes historical model performance.
It is not the confidence of this individual prediction.

Do not change or recalculate the prediction.

Explain the result using simple language.

Return exactly these three short bullet points:
- Risk explanation:
- Main reason: Include the selected prediction method and validation accuracy.
- Recommended action:
"""

    response = client.models.generate_content(
        model="gemini-flash-latest",
        contents=prompt,
    )

    return response.text