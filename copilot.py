import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai


# Load the local .env file and override any stale Windows
# environment variable left from previous testing.
ENV_PATH = Path(__file__).with_name(".env")
load_dotenv(ENV_PATH, override=True)


def get_api_key():
    """Load Gemini key locally or from Streamlit secrets."""

    api_key = (
        os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
    )

    if api_key:
        return api_key.strip()

    # Used when deployed through Streamlit Community Cloud.
    try:
        import streamlit as st

        cloud_key = st.secrets.get("GEMINI_API_KEY")

        if cloud_key:
            return str(cloud_key).strip()

    except Exception:
        pass

    return None


def get_gemini_client():
    """Create the Gemini client when advice is requested."""

    api_key = get_api_key()

    if not api_key:
        raise ValueError(
            "No Gemini API key was found. Add "
            "GEMINI_API_KEY to the local .env file "
            "or Streamlit deployment secrets."
        )

    return genai.Client(api_key=api_key)


def generate_copilot_advice(result):
    """Generate farmer-friendly advice from risk results."""

    condition_lines = []

    for condition in result["conditions"]:
        status = (
            "AT RISK"
            if condition["alert_label"]
            else "NORMAL"
        )

        condition_lines.append(
            f'- {condition["display_name"]}: '
            f'{condition["reading"]:.2f} '
            f'{condition["unit"]}, {status}'
        )

    condition_summary = "\n".join(condition_lines)

    prompt = f"""
You are an AI Copilot helping a shrimp farmer.

A separate risk model has already classified these
pond conditions:

Pond: {result["pond_id"]}
Date: {result["date"]}
Overall status: {result["risk_level"]}

Water-condition results:
{condition_summary}

Do not change or recalculate the classifications.
Do not mention models, thresholds, probabilities,
validation accuracy, or technical machine-learning terms.

Focus only on:
1. Which water conditions are dangerous.
2. Why those conditions may harm the shrimp.
3. What the farmer should do immediately.

If every condition is normal, explain that the pond is
currently stable and recommend continued monitoring.

Explain the result in simple Vietnamese suitable for
a shrimp farmer.

Return exactly these three short bullet points:
- Giải thích rủi ro:
- Nguyên nhân chính:
- Hành động đề xuất:
"""

    client = get_gemini_client()

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash",
            contents=prompt,
        )

        return response.text

    finally:
        client.close()