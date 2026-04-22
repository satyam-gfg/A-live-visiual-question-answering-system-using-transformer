import cv2
import sounddevice as sd
import numpy as np

print("--- Testing Microphone ---")
print("Recording 3 seconds of audio...")
fs = 44100
recording = sd.rec(int(3 * fs), samplerate=fs, channels=1)
sd.wait()
print(f"Audio recorded. Max volume: {np.max(recording)}")

if np.max(recording) < 0.01:
    print("ERROR: Microphone is too quiet or muted.")
else:
    print("SUCCESS: Microphone is working!")

print("\n--- Testing Camera ---")
cap = cv2.VideoCapture(0)
ret, frame = cap.read()
cap.release()

if ret:
    print("SUCCESS: Camera captured a frame!")
    cv2.imwrite("test_photo.jpg", frame)
    print("Saved 'test_photo.jpg' to disk. Open it to check.")
else:
    print("ERROR: Could not open camera.")