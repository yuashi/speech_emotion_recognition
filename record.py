import sounddevice as sd
import numpy as np
import torch
from transformers import Wav2Vec2ForSequenceClassification, Wav2Vec2Processor

SAMPLE_RATE = 16000
DURATION = 5  # seconds

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def record_audio():
    print("Speak...")
    audio = sd.rec(int(DURATION * SAMPLE_RATE),
                   samplerate=SAMPLE_RATE,
                   channels=1,
                   dtype="float32")
    sd.wait()
    print("Recording complete")

    return audio.squeeze()


def predict_emotion(audio,model):

    processor=Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")

    inputs = processor(
        audio,
        sampling_rate=16000,
        return_tensors="pt",
        padding=True
    )

    input_values = inputs.input_values.to(device)

    with torch.no_grad():
        logits = model(input_values).logits

    predicted_id = torch.argmax(logits, dim=-1).item()

    emotions = [
        "angry",
        "disgust",
        "fear",
        "happy",
        "neutral",
        "pleasant surprise",
        "sad"
    ]

    return emotions[predicted_id]