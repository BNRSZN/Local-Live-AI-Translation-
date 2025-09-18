import json
import pyaudio
import vosk
import sounddevice as sd
from flask import Flask, render_template, Response
import argostranslate.package
import argostranslate.translate

from_code = "en"
to_code = "es"

app = Flask(__name__)

model = vosk.Model("vosk-model-en-us-0.22")
recognizer = vosk.KaldiRecognizer(model, 16000)

p = pyaudio.PyAudio()

devices = sd.query_devices()
found_devices = {}
for device in devices:
    found_devices[int(device["index"])] = device["name"]

argostranslate.package.install_from_path("translate-en_es-1_0.argosmodel")

# List to store transcriptions
transcriptions = []

def get_microphone_stream(mic_id):
    return p.open(
        format=pyaudio.paInt16,
        channels=1,
        rate=16000,
        input=True,
        input_device_index=mic_id,
        frames_per_buffer=4000,
    )


def recognize_audio_stream(audio_stream):
    if recognizer.AcceptWaveform(audio_stream):
        result = recognizer.Result()
        return json.loads(result).get("text", "")
    else:
        partial_result = recognizer.PartialResult()
        return json.loads(partial_result).get("partial", "")


def save_transcriptions():
    """Appends all transcriptions to a file instead of overwriting."""
    with open("transcriptions.txt", "a", encoding="utf-8") as file:  # "a" for append mode
        for entry in transcriptions:
            file.write(f"{entry['text']} -> {entry['translated_text']}\n")
    print("Transcriptions saved to 'transcriptions.txt'.")


@app.route("/")
def index():
    return render_template("index.html", devices=found_devices)


@app.route("/<microphone_id>")
def asr(microphone_id):
    return render_template(
        "stream.html",
        mic_id=int(microphone_id),
        mic_name=found_devices[int(microphone_id)],
    )


@app.route("/stream/<microphone_id>")
def stream(microphone_id):
    def generate():
        mic_stream = get_microphone_stream(int(microphone_id))
        try:
            while True:
                audio_data = mic_stream.read(4000)
                text = recognize_audio_stream(audio_data)

                if text:
                    translated_text = argostranslate.translate.translate(
                        text, from_code, to_code
                    )

                    # Store transcription
                    transcriptions.append({
                        "text": text,
                        "translated_text": translated_text
                    })

                    # If user says "save my transcription", save and clear list
                    if "save my transcription" in text.lower():
                        save_transcriptions()
                        transcriptions.clear()

                    contents = json.dumps({
                        "text": text,
                        "translated_text": translated_text
                    })

                    yield f"data: {contents}\n\n"
        finally:
            print("Closing stream...")
            mic_stream.close()

    return Response(generate(), content_type="text/event-stream")


if __name__ == "__main__":
    app.run(debug=True, port=5001)  # Runs on port 5001)

