import torch
from transformers import Wav2Vec2ForSequenceClassification, Wav2Vec2Processor

from record import record_audio, predict_emotion

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = Wav2Vec2ForSequenceClassification.from_pretrained("./model/results/checkpoint-420")
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")

model.to(device)
model.eval()

while True:
    key = input("Press ENTER to record or type q to quit: ")

    if key == "q":
        break

    audio = record_audio()
    emotion = predict_emotion(audio)

    print("Predicted emotion:", emotion)