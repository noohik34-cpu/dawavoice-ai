import gradio as gr
from google import genai
from google.genai import types
from gtts import gTTS
from io import BytesIO
import tempfile
import os

def dawa_voice(image, language):
    api_key = os.environ.get("GEMINI_API_KEY")

    if not api_key:
        return "App configuration error. Please contact the app owner.", None

    if image is None:
        return "Please upload a medicine photo first.", None

    try:
        client = genai.Client(api_key=api_key)

        buffer = BytesIO()
        image.convert("RGB").save(buffer, format="JPEG")
        image_bytes = buffer.getvalue()

        prompt = f"""
You are DAWAVOICE AI, a cautious medicine information assistant.

Respond in {language}.

Read the uploaded medicine package or strip.
Include:
1. Medicine name and active ingredient, if readable.
2. Strength, if readable.
3. Common uses and benefits.
4. Possible common side effects.
5. Serious warning signs.
6. Precautions and important interactions.
7. What needs confirmation by a pharmacist.

Safety rules:
- Never guess a medicine name.
- Say clearly if identification is uncertain.
- Do not prescribe or recommend taking medicine.
- Do not invent dosage instructions.
- Do not claim information is officially verified.
- Explain that effects depend on the ingredient and person.
- Advise confirmation with a pharmacist or doctor.
- For emergencies, advise urgent medical care.

Educational information only, not a diagnosis or prescription.
"""

        response = client.models.generate_content(
            model="gemini-3.8-flash",
            contents=[
                prompt,
                types.Part.from_bytes(
                    data=image_bytes,
                    mime_type="image/jpeg"
                )
            ]
        )

        result = response.text or "Information could not be generated."

        speech_text = result.replace("#", "").replace("*", "")
        tts_language = "hi" if language == "Hindi" else "en"

        with tempfile.NamedTemporaryFile(
            suffix=".mp3", delete=False
        ) as audio:
            audio_file = audio.name

        gTTS(text=speech_text, lang=tts_language).save(audio_file)

        return result, audio_file

    except Exception:
        return (
            "Sorry, something went wrong. Please try again later "
            "or contact the app owner.",
            None
        )


with gr.Blocks(title="DAWAVOICE AI") as app:
    gr.Markdown("""
    # 💊 DAWAVOICE AI
    ### Smart Medicine Information Assistant

    Upload a medicine photo to learn about its uses,
    possible side effects and precautions.
    """)

    medicine_image = gr.Image(
        label="Upload Medicine Photo",
        type="pil"
    )

    language = gr.Dropdown(
        choices=["Hindi", "English"],
        value="Hindi",
        label="Choose Language"
    )

    submit = gr.Button(
        "Identify Medicine",
        variant="primary"
    )

    output = gr.Markdown(label="Medicine Information")

    audio = gr.Audio(
        label="Listen to Medicine Information",
        type="filepath"
    )

    submit.click(
        fn=dawa_voice,
        inputs=[medicine_image, language],
        outputs=[output, audio]
    )

    gr.Markdown("""
    ⚠️ Educational use only. Always confirm medicine
    information with a qualified pharmacist or doctor.
    Do not use this app to decide your own treatment.
    """)


if __name__ == "__main__":
    app.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860))
    )
