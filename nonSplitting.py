import tkinter as tk
from tkinter import ttk
import threading
import time
import sounddevice as sd
import soundfile as sf
import requests
import os
import pygame
import tempfile
from groq import Groq  # Assuming Groq API is available as a Python package

# Remplacez par votre véritable clé API


def convert_speech_to_text(audio_file_path, api_key):
    start_time = time.time()
    with open(audio_file_path, "rb") as audio_file:
        files = {"file": audio_file}
        headers = {"Authorization": f"Bearer {api_key}"}
        data = {"model": "whisper-1", "response_format": "json"} 

        response = requests.post("https://api.openai.com/v1/audio/transcriptions", headers=headers, files=files, data=data)

    end_time = time.time()
    stt_time = end_time - start_time
    print(f"STT took {stt_time:.2f} seconds")                                                                                                                     

    if response.status_code == 200:
        return response.json()["text"]
    else:
        return f"Error: {response.status_code} - {response.text}"

def convert_text_to_speech(text, api_key):
    start_time = time.time()
    url = "https://api.openai.com/v1/audio/speech"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    data = {"model": "tts-1", "input": text, "voice": "fable", "response_format": "mp3"}

    response = requests.post(url, headers=headers, json=data)

    end_time = time.time()
    tts_time = end_time - start_time
    print(f"TTS took {tts_time:.2f} seconds")

    if response.status_code == 200:
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as temp_audio_file:
            temp_audio_file.write(response.content)
            audio_file_path = temp_audio_file.name

        return audio_file_path
    else:
        return None

def groq_response(user_input):
    try:
        start_time = time.time()
        client = Groq()

        chat_completion = client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": user_input,
                }
            ],
            model="Llama3-70b-8192",
        )

        response = chat_completion.choices[0].message.content
        end_time = time.time()
        print(f"Appel API Groq took {end_time - start_time:.2f} seconds")

        return response
    except Exception as e:
        print(f"Erreur lors de l'appel à l'API Groq : {e}")
        return None

def play_audio(file_path):
    pygame.mixer.init()
    pygame.mixer.music.load(file_path)
    pygame.mixer.music.play()
    while pygame.mixer.music.get_busy():
        time.sleep(0.1)
    pygame.mixer.music.stop()
    pygame.mixer.quit()

    try:
        os.remove(file_path)
    except Exception as e:
        print(f"Error deleting {file_path}: {e}")

class CallBotGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Call Bot")
        self.create_widgets()

    def create_widgets(self):
        self.dialogue_frame = ttk.Frame(self.root, padding="20")
        self.dialogue_frame.grid(row=0, column=0, sticky="nsew")

        self.dialogue_label = ttk.Label(self.dialogue_frame, text="Dialogue:")
        self.dialogue_label.grid(row=0, column=0, sticky="w")

        self.dialogue_text = tk.Text(self.dialogue_frame, width=70, height=20)
        self.dialogue_text.grid(row=1, column=0, padx=5, pady=5)

        self.start_conversation()

    def recognize_speech(self):
        fs = 44100
        seconds = 4
        print("Recording audio...")
        audio = sd.rec(int(seconds * fs), samplerate=fs, channels=1)
        sd.wait()

        audio_file = "temp.wav"
        sf.write(audio_file, audio, fs)

        text = convert_speech_to_text(audio_file, api_key)
        os.remove(audio_file)

        return text

    def bot_conversation(self):
        self.dialogue_text.insert(tk.END, "Bot: Comment puis-je vous aider aujourd'hui ?\n")
        response_audio = convert_text_to_speech("Comment puis-je vous aider aujourd'hui ?", api_key)
        if response_audio:
            play_audio(response_audio)

        while True:
            user_input = self.recognize_speech()
            self.dialogue_text.insert(tk.END, f"Vous: {user_input}\n")

            if user_input.lower() == "au revoir":
                break

            response = groq_response(user_input)
            if response:
                self.dialogue_text.insert(tk.END, f"Bot: {response}\n")
                response_audio = convert_text_to_speech(response, api_key)
                if response_audio:
                    play_audio(response_audio)
            else:
                self.dialogue_text.insert(tk.END, "Bot: Désolé, une erreur est survenue lors de l'appel à l'API Groq.\n")

    def start_conversation(self):
        thread = threading.Thread(target=self.bot_conversation)
        thread.daemon = True
        thread.start()

if __name__ == "__main__":
    root = tk.Tk()
    app = CallBotGUI(root)
    root.mainloop()
