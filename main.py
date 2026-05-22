import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import pyttsx3
import threading
import os
import google.generativeai as genai

# ==========================================
# 1. ONLINE AI (GEMINI) SETUP
# ==========================================
# YAHAN APNI GOOGLE API KEY DAALEIN
GOOGLE_API_KEY = "AIzaSyDc6nm7dz6sj4fr1HsZGFvE-B7kpLdTRjU" 
genai.configure(api_key=GOOGLE_API_KEY)
llm_model = genai.GenerativeModel('gemini-1.5-flash')

# ==========================================
# 2. AUDIO (TTS) SETUP
# ==========================================
engine = pyttsx3.init()
is_speaking = False

def speak_text(text):
    global is_speaking
    if not is_speaking:
        is_speaking = True
        print(f"🔊 System Speaking: {text}")
        engine.say(text)
        engine.runAndWait()
        is_speaking = False

# ==========================================
# 3. ONLINE SENTENCE GENERATOR (Human Brain)
# ==========================================
def generate_human_sentence_and_speak(words_list):
    # Agar sirf 1 word hai, toh direct bol do
    if len(words_list) == 1:
        speak_text(words_list[0])
        return

    # Agar 1 se zyada words hain, toh AI se natural sentence banwao
    prompt = f"Convert these broken sign language keywords into a natural, polite spoken sentence in Hindi (written in English/Hinglish alphabet). Keywords: {', '.join(words_list)}. Just give the final sentence, nothing else."
    
    try:
        response = llm_model.generate_content(prompt)
        natural_sentence = response.text.strip()
        speak_text(natural_sentence)
    except Exception as e:
        print("Online AI Error:", e)
        # Agar internet nahi chala, toh tute hue words hi bol do
        speak_text(" ".join(words_list))

# ==========================================
# 4. MAIN SYSTEM
# ==========================================
def main():
    model_path = 'models/gesture_model.h5'
    if not os.path.exists(model_path):
        print("Model nahi mila! Pehle gesture_model.py run karein.")
        return

    local_ai_model = tf.keras.models.load_model(model_path)
    # Aapke train kiye hue basic words
    gesture_dict = {
        0: "Hello", 1: "Water", 2: "Help", 3: "Food", 4: "Bathroom",
        5: "Sleep", 6: "Medicine", 7: "Pain", 8: "Yes", 9: "No",
        10: "Thank You", 11: "Sorry", 12: "Please", 13: "Good", 14: "Bad",
        15: "Happy", 16: "Sad", 17: "Angry", 18: "I / Me", 19: "You",
        20: "Mother", 21: "Father", 22: "Doctor", 23: "Police", 24: "Emergency",
        25: "Stop", # Note: 'q' was skipped, so 'r' is index 27, but let's map directly
        27: "Go", 28: "Come here", 29: "Wait", 30: "What?", 
        31: "Where?", 32: "Why?", 33: "Time", 34: "Money", 35: "Love"
    }
    
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
    mp_draw = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(0)
    
    # --- SENTENCE BUILDING VARIABLES ---
    collected_words = []      # Jo words aap bolenge, woh yahan jama honge
    last_detected_word = ""   # Ek hi word ko baar-baar add hone se rokne ke liye
    no_hand_frames = 0        # Haath kab neeche gaya, yeh ginne ke liye
    
    print("\n🚀 Human-Like AI Started!")
    print("Ishaare karein. Sentence complete hone par haath neeche kar lein (1 second ke liye).")

    while cap.isOpened():
        success, frame = cap.read()
        if not success: break
            
        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        normalized_landmarks = []

        if results.multi_hand_landmarks:
            no_hand_frames = 0 # Haath dikh raha hai, timer reset
            
            for hand_landmarks in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                
                # Smart Normalization
                base_x = hand_landmarks.landmark[0].x
                base_y = hand_landmarks.landmark[0].y
                base_z = hand_landmarks.landmark[0].z
                
                temp_list = []
                for lm in hand_landmarks.landmark:
                    temp_list.extend([lm.x - base_x, lm.y - base_y, lm.z - base_z])
                
                max_val = max(list(map(abs, temp_list)))
                if max_val == 0: max_val = 1
                normalized_landmarks = [n / max_val for n in temp_list]

        if normalized_landmarks:
            input_data = np.array([normalized_landmarks])
            prediction = local_ai_model.predict(input_data, verbose=0)
            
            class_id = np.argmax(prediction)
            confidence = np.max(prediction)

            if confidence > 0.40:
                detected_word = gesture_dict.get(class_id, "")
                
                # Word ko Buffer mein add karna (Agar naya word hai)
                if detected_word and detected_word != last_detected_word:
                    collected_words.append(detected_word)
                    last_detected_word = detected_word
                    print(f"Word added: {detected_word} | Current Sentence: {collected_words}")
                    
        else:
            # Agar haath nahi dikh raha hai, toh counter badhao
            no_hand_frames += 1
            
            # Agar 30 frames (~1 second) tak haath na dikhe, aur buffer mein words hon
            if no_hand_frames > 30 and len(collected_words) > 0:
                print(f"👉 Sentence complete. Online AI ko bhej rahe hain: {collected_words}")
                
                # Background mein Online AI ko bhejo taaki camera na atke
                threading.Thread(target=generate_human_sentence_and_speak, args=(collected_words,), daemon=True).start()
                
                # Buffer clear karo agle sentence ke liye
                collected_words = []
                last_detected_word = ""

        # Screen par current words dikhayein
        display_text = " + ".join(collected_words)
        cv2.putText(frame, display_text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

        cv2.imshow('Real-World AI Communicator', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()