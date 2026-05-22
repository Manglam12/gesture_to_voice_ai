import pyttsx3
import threading

class TTSThread:
    def __init__(self):
        self.engine = pyttsx3.init()
        self.is_speaking = False

    def _speak(self, text):
        self.is_speaking = True
        self.engine.say(text)
        self.engine.runAndWait()
        self.is_speaking = False

    def speak_async(self, text):
        # Only start a new audio thread if it's not currently speaking
        if not self.is_speaking:
            thread = threading.Thread(target=self._speak, args=(text,), daemon=True)
            thread.start()