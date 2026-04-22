import os
import time
import cv2
import sounddevice as sd
import numpy as np
import soundfile as sf
import torch
import gc
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from PIL import Image

# --- OPTIMIZED CONFIG FOR MAC M4 (NO LAG) ---
device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Running on device: {device}")

# --- 1. INITIALIZE CAMERA FIRST ---
print("Initializing Camera...")
cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

# Warm up camera
for _ in range(5):
    cap.read()
print("Camera is LIVE.")

# --- 2. LOAD FAST MODELS ---
print("Loading Fast Models (Moondream + Whisper-Tiny)...")

# A. Vision: Moondream2 (Fastest VLM for laptops)
model_id = "vikhyatk/moondream2"
model = AutoModelForCausalLM.from_pretrained(
    model_id, 
    trust_remote_code=True, 
    torch_dtype=torch.float16
).to(device)
tokenizer = AutoTokenizer.from_pretrained(model_id)

# B. Speech: Whisper-Tiny (Fastest STT)
asr_pipeline = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-tiny", # Tiny is super fast on M4
    device=device
)

print("Models loaded. Ready to talk.")

# --- HELPER FUNCTIONS ---

def speak_text(text):
    safe_text = text.replace('"', '')
    os.system(f'say "{safe_text}"')

def record_audio(filename, duration=4):
    fs = 44100
    print(f"Listening for {duration} seconds... Speak NOW!")
    recording = sd.rec(int(duration * fs), samplerate=fs, channels=1)
    sd.wait()
    sf.write(filename, recording, fs)

def get_frame():
    ret, frame = cap.read()
    if ret:
        return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    return None

def ask_vision_model(image, question):
    # Moondream specific API
    enc_image = model.encode_image(image)
    answer = model.answer_question(enc_image, question, tokenizer)
    return answer

# --- MAIN LOOP ---

print("\n--- META GLASSES READY ---")
print("Camera is ON. Press ENTER to ask a question.")

try:
    while True:
        cmd = input("Press Enter to record (or type 'exit'): ")
        if cmd.lower() == 'exit':
            break

        # 1. Record Audio
        audio_file = "question.wav"
        record_audio(audio_file, duration=4)

        # 2. Transcribe
        print("Transcribing...")
        data, sr = sf.read(audio_file)
        # Using tiny model + english force prevents hallucination
        result = asr_pipeline(data, generate_kwargs={"language": "english"})
        question_text = result["text"].strip()
        
        print(f"You asked: {question_text}")

        if len(question_text) < 3:
            print("Too quiet.")
            continue

        # 3. Capture & Answer
        print("Thinking...")
        frame = get_frame()
        
        if frame:
            answer = ask_vision_model(frame, question_text)
            print(f"AI: {answer}")
            speak_text(answer)
        else:
            print("Camera error.")
        
        # Clear memory to prevent buildup
        torch.mps.empty_cache()

finally:
    cap.release()
    print("Goodbye.")