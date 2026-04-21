import tkinter as tk
from tkinter import ttk
import threading
import queue
import time
import sounddevice as sd
import soundfile as sf
import os
import tempfile
import re
import speech_recognition as sr
from groq import Groq
import asyncio
import aiohttp
from pydub import AudioSegment
import numpy as np
import requests


async def convert_text_to_speech_stream(text, api_key):
    url = "https://api.openai.com/v1/audio/speech"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    data = {"model": "tts-1", "input": text, "voice": "fable", "response_format": "mp3"}

    async with aiohttp.ClientSession() as session:
        async with session.post(url, headers=headers, json=data) as response:
            if response.status == 200:
                return await response.read()
    return None

def play_audio_from_memory(audio_data):
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as temp_file:
        temp_file.write(audio_data)
        temp_file_path = temp_file.name

    try:
        # Use pydub to read the MP3 file and convert it to an array
        audio_segment = AudioSegment.from_mp3(temp_file_path)

        # Convert the audio segment to a NumPy array
        audio = np.array(audio_segment.get_array_of_samples())
        fs = audio_segment.frame_rate

        # Ensure the audio is in the correct format (float32)
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32) / np.max(np.abs(audio))  # Normalize to the range [-1.0, 1.0]

        sd.play(audio, samplerate=fs)
        sd.wait()  # Wait until audio is finished playing
    except Exception as e:
        print(f"Erreur lors de la lecture de l'audio : {e}")
    finally:
        os.remove(temp_file_path)  # Ensure the temporary file is removed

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

def groq_response(user_input):
    try:
        start_time = time.time()
        client = Groq()

        chat_completion = client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content":"Donne-moi une réponse dans 4 lignes claire  précise et en français  :" +user_input,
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

def split_text_into_sentences(text):
    # Utilise une expression régulière pour diviser le texte en phrases
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return sentences

def convert_and_queue_chunks(text, api_key, audio_queue):
    sentences = split_text_into_sentences(text)

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    for sentence in sentences:
        audio_data = loop.run_until_complete(convert_text_to_speech_stream(sentence, api_key))
        if audio_data:
            audio_queue.put(audio_data)

    # Indiquer la fin de la conversion en plaçant None dans la queue
    audio_queue.put(None)

def play_from_queue(audio_queue):
    while True:
        audio_data = audio_queue.get()
        if audio_data is None:
            break
        print("Thread de lecture: Lecture de l'audio en cours")
        play_audio_from_memory(audio_data)
        time.sleep(0.01)  # Pause entre les audios

def bot_conversation(dialogue_text):
    dialogue_text.insert(tk.END, "Bot: Comment puis-je vous aider aujourd'hui ?\n")
    initial_response = "Comment puis-je vous aider aujourd'hui ?"
    
    audio_queue = queue.Queue()

    # Démarrer les threads pour la conversion et la lecture
    convert_thread = threading.Thread(target=convert_and_queue_chunks, args=(initial_response, api_key, audio_queue))
    play_thread = threading.Thread(target=play_from_queue, args=(audio_queue,))

    convert_thread.start()
    play_thread.start()

    while True:
        # Attendre la fin de la lecture avant de continuer
        play_thread.join()

        user_input = recognize_speech()
        dialogue_text.insert(tk.END, f"Vous: {user_input}\n")

        if user_input.lower() == "au revoir":
            break

        response = groq_response(user_input)
        if response:
            dialogue_text.insert(tk.END, f"Bot: {response}\n")

            # Mesurer le temps avant de commencer à lire la réponse
       

            # Démarrer les threads pour la conversion et la lecture de la réponse
            audio_queue = queue.Queue()  # Nouvelle queue pour chaque réponse
            convert_thread = threading.Thread(target=convert_and_queue_chunks, args=(response, api_key, audio_queue))
            play_thread = threading.Thread(target=play_from_queue, args=(audio_queue,))

            convert_thread.start()
            play_thread.start()

            # Attendre la fin de la lecture avant de continuer
            play_thread.join()

            
        else:
            dialogue_text.insert(tk.END, "Bot: Une erreur est survenue. Veuillez réessayer.\n")

def recognize_speech():
    fs = 44100
    seconds = 4
    print("Recording audio...")
    audio = sd.rec(int(seconds * fs), samplerate=fs, channels=1)
    sd.wait()

    audio_file = "temp.wav"
    sf.write(audio_file, audio, fs)

    result = convert_speech_to_text(audio_file, api_key)

    os.remove(audio_file)
    return result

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

        self.dialogue_text = tk.Text(self.dialogue_frame, width=50, height=10)
        self.dialogue_text.grid(row=1, column=0, padx=5, pady=5)

        self.start_conversation()

    def start_conversation(self):
        thread = threading.Thread(target=bot_conversation, args=(self.dialogue_text,))
        thread.daemon = True
        thread.start()

if __name__ == "__main__":
    root = tk.Tk()
    app = CallBotGUI(root)
    root.mainloop()
