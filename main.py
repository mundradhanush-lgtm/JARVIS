import os
import warnings
warnings.filterwarnings("ignore", message="FP16 is not supported on CPU")

import shlex
import urllib.parse
import webbrowser
from datetime import timedelta, datetime
import tempfile
import requests
import speech_recognition as sr
import re
import json
import time
from bs4 import BeautifulSoup
from faster_whisper import WhisperModel
from vosk import Model, KaldiRecognizer
import sounddevice as sd
from vosk import SetLogLevel
SetLogLevel(-1)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import numpy as np
import joblib
import sqlite3
import threading
import subprocess
import tkinter as tk
from tkinter import scrolledtext

# API Keys and clients
try:
    from api_keys import gnewsapi, groq_client, gemini_client
except ModuleNotFoundError:
    print("api_keys not found.")
    raise SystemExit

# SETTINGS (ALL VALUES ARE IN SECONDS)
VOICE_RATE = 100

COMMAND_TIMEOUT_SECONDS = 15      # Wait 15 seconds for command speech to start
COMMAND_PHRASE_LIMIT_SECONDS = 30 # Listen to command for max 30 seconds

pending_action = None

# =================================================
# JARVIS GUI
# =================================================

gui_root = None
gui_status_label = None
gui_conversation = None
gui_clock_label = None

# These are initialized in the MAIN PROGRAM
recognizer = None
whisper_model = None
vosk_model = None

# Prevent two commands from being processed at
# exactly the same time.
command_lock = threading.Lock()

# Used to shut down the voice loop cleanly.
voice_stop_event = threading.Event()

# -------------------------------------------------
# PERSISTENT MEMORY DATABASE
# -------------------------------------------------

DB_PATH = "jarvis_memory.db"

def init_memory_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS memory (
            key TEXT PRIMARY KEY,
            value TEXT
        )
        """
    )

    conn.commit()
    conn.close()

# -------------------------------------------------
# Training examples (machine learning, not rules)
# -------------------------------------------------

training_data = [
    # OPEN
    ("open youtube", "open_app"),
    ("open google", "open_app"),
    ("open safari", "open_app"),
    ("open chrome", "open_app"),
    ("launch an application", "open_app"),
    ("start an application", "open_app"),
    ("open a website", "open_app"),
    ("go to a website", "open_app"),
    ("launch something", "open_app"),

    # PLAY
    ("play a song", "play"),
    ("play music", "play"),
    ("play a video", "play"),
    ("play something", "play"),
    ("listen to a song", "play"),
    ("listen to music", "play"),
    ("watch a video", "play"),

    # WEATHER
    ("weather", "weather"),
    ("weather information", "weather"),
    ("temperature", "weather"),
    ("what is the temperature", "weather"),
    ("how is the weather", "weather"),
    ("is it raining", "weather"),
    ("will it rain", "weather"),
    ("weather forecast", "weather"),
    ("forecast", "weather"),

    # DATETIME
    ("can you tell me the time", "datetime"),
    ("could you tell me the time", "datetime"),
    ("what is the current time", "datetime"),
    ("what is the current date", "datetime"),
    ("tell me what time it is", "datetime"),
    ("tell me what today's date is", "datetime"),
    ("what time do we have", "datetime"),
    ("what date is it today", "datetime"),

    # SEARCH
    ("search for something", "search"),
    ("search the internet", "search"),
    ("search google", "search"),
    ("look something up", "search"),
    ("find information", "search"),
    ("look for something", "search"),
    ("google something", "search"),

    # NEWS
    ("latest news", "news"),
    ("today's news", "news"),
    ("give me the news", "news"),
    ("news headlines", "news"),
    ("latest headlines", "news"),
    ("recent news", "news"),
    ("news about something", "news"),

    # EXIT
    ("goodbye", "exit"),
    ("bye", "exit"),
    ("shutdown", "exit"),
    ("shut down", "exit"),
    ("quit", "exit"),
    ("exit", "exit"),

    # GENERAL
    ("hello", "general"),
    ("hi", "general"),
    ("how are you", "general"),
    ("tell me something", "general"),
    ("tell me a joke", "general"),
    ("who are you", "general"),
    ("what can you do", "general"),
    ("who created you", "general"),
]

# -------------------------------------------------
# LOAD OR TRAIN LOCAL ML MODEL
# -------------------------------------------------

MODEL_PATH = "intent_model.joblib"
VECTORIZER_PATH = "intent_vectorizer.joblib"

if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):

    intent_model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

else:

    X_train = [t for t, _ in training_data]
    y_train = [i for _, i in training_data]

    vectorizer = TfidfVectorizer()
    X_vec = vectorizer.fit_transform(X_train)

    intent_model = LogisticRegression(max_iter=1000)
    intent_model.fit(X_vec, y_train)

    joblib.dump(intent_model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)

# =================================================
# ALARM + REMINDER STATE
# =================================================

alarm_thread = None
alarm_ringing = False
alarm_time = None
alarm_process = None

reminder_thread = None
reminder_active = False
reminder_time = None
reminder_text = ""

# Signals that the reminder has completely finished
reminder_finished_event = threading.Event()

alarm_stop_event = threading.Event()
alarm_lock = threading.Lock()

ALARM_AUDIO = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "alarm.mp3"
)

# -------------------------------------------------
# NUMBER WORDS
# -------------------------------------------------

NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
}


# -------------------------------------------------
# CONVERT SPOKEN NUMBERS
# -------------------------------------------------

def convert_number_words(text):

    words = text.lower().split()

    converted = []

    for word in words:

        cleaned = re.sub(
            r"[^a-z]",
            "",
            word
        )

        if cleaned in NUMBER_WORDS:
            converted.append(
                str(NUMBER_WORDS[cleaned])
            )
        else:
            converted.append(word)

    return " ".join(converted)


# -------------------------------------------------
# NORMALIZE TIME TEXT
# -------------------------------------------------

def normalize_alarm_text(text):

    text = text.lower().strip()

    # Handle spoken punctuation
    replacements = {
        "a.m.": "am",
        "p.m.": "pm",
        "a.m": "am",
        "p.m": "pm",
        "a m": "am",
        "p m": "pm",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    text = text.replace(",", " ")
    text = text.replace(".", ":")
    text = text.replace("-", ":")
    text = text.replace("_", " ")

    text = convert_number_words(text)

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# -------------------------------------------------
# EXTRACT TIME
# -------------------------------------------------

def extract_alarm_time(command):

    text = command.lower().strip()

    # Normalize AM/PM
    text = re.sub(r"\ba\s*\.?\s*m\.?\b", "am", text)
    text = re.sub(r"\bp\s*\.?\s*m\.?\b", "pm", text)

    # Convert spoken number words
    text = convert_number_words(text)

    # Convert decimal-style time:
    # 6.19pm -> 6:19pm
    # 6.19 pm -> 6:19 pm
    text = re.sub(
        r"\b(\d{1,2})\.(\d{1,2})\s*(am|pm)?\b",
        r"\1:\2 \3",
        text
    )

    # Convert HHMM:
    # 617pm -> 6:17 pm
    # 1815 -> 18:15
    text = re.sub(
        r"\b(\d{3,4})\s*(am|pm)?\b",
        lambda m: (
            f"{int(m.group(1)[0])}:{m.group(1)[1:]} "
            f"{m.group(2) or ''}"
        )
        if len(m.group(1)) == 3
        else (
            f"{m.group(1)[:2]}:{m.group(1)[2:]} "
            f"{m.group(2) or ''}"
        ),
        text
    )

    # Find the actual time anywhere in the command
    match = re.search(
        r"\b(\d{1,2})\s*(?::|\s)\s*(\d{1,2})\s*(am|pm)?\b",
        text
    )

    if match:

        hour = int(match.group(1))
        minute = int(match.group(2))
        am_pm = match.group(3)

        return hour, minute, am_pm

    # Hour only, e.g. "at 6 pm"
    match = re.search(
        r"\b(\d{1,2})\s*(am|pm)\b",
        text
    )

    if match:

        return (
            int(match.group(1)),
            0,
            match.group(2)
        )

    return None

# -------------------------------------------------
# CALCULATE TARGET DATETIME
# -------------------------------------------------

def calculate_alarm_datetime(hour, minute, am_pm):

    now = datetime.now()

    if minute < 0 or minute > 59:
        return None

    # AM / PM
    if am_pm in ("am", "pm"):

        if hour < 1 or hour > 12:
            return None

        if am_pm == "am":

            if hour == 12:
                hour = 0

        else:

            if hour != 12:
                hour += 12

    # 24-hour time
    else:

        if hour < 0 or hour > 23:
            return None

    target = now.replace(
        hour=hour,
        minute=minute,
        second=0,
        microsecond=0
    )

    if target <= now:
        target += timedelta(days=1)

    return target


# =================================================
# ALARM AUDIO
# =================================================

alarm_process = None


def alarm_audio_loop():

    global alarm_ringing
    global alarm_process

    if not os.path.exists(ALARM_AUDIO):

        print(
            f"Alarm audio not found: {ALARM_AUDIO}"
        )

        alarm_ringing = False
        return

    while not alarm_stop_event.is_set():

        try:

            alarm_process = subprocess.Popen(
                [
                    "afplay",
                    ALARM_AUDIO
                ]
            )

            while alarm_process.poll() is None:

                if alarm_stop_event.wait(0.1):

                    try:
                        alarm_process.terminate()
                    except Exception:
                        pass

                    break

        except Exception as e:

            print(
                "Alarm audio error:",
                e
            )

            break

    alarm_process = None
    alarm_ringing = False


# =================================================
# START ALARM
# =================================================

def start_alarm():

    global alarm_ringing

    with alarm_lock:

        if alarm_ringing:
            return

        alarm_ringing = True

        alarm_stop_event.clear()

    print("\n🔔 ALARM RINGING!")

    gui_set_status(
        "ALARM RINGING",
        "#ff4d4d"
    )

    speak(
        "Alarm ringing."
    )

    gui_set_status(
        "ALARM RINGING",
        "#ff4d4d"
    )

    threading.Thread(
        target=alarm_audio_loop,
        daemon=True
    ).start()


# =================================================
# ALARM SCHEDULER
# =================================================

def alarm_scheduler(target_datetime):

    global alarm_time

    while not alarm_stop_event.is_set():

        remaining = (
            target_datetime -
            datetime.now()
        ).total_seconds()

        if remaining <= 0:
            break

        alarm_stop_event.wait(
            min(remaining, 1.0)
        )

    if alarm_stop_event.is_set():
        return

    # ---------------------------------------------
    # REMINDER HAS PRIORITY
    # ---------------------------------------------

    if (
        reminder_time is not None
        and abs(
            (
                reminder_time -
                target_datetime
            ).total_seconds()
        ) < 1
    ):

        # Wait until the reminder has completely
        # finished speaking.
        while not reminder_finished_event.wait(0.1):

            if alarm_stop_event.is_set():
                return

    if alarm_stop_event.is_set():
        return

    with alarm_lock:
        alarm_time = None

    start_alarm()


# =================================================
# SET ALARM
# =================================================

def set_alarm_local(command):

    global alarm_thread
    global alarm_time

    parsed = extract_alarm_time(command)

    if not parsed:

        return (
            False,
            "Sorry, I could not understand the alarm time."
        )

    hour, minute, am_pm = parsed

    target = calculate_alarm_datetime(
        hour,
        minute,
        am_pm
    )

    if target is None:

        return (
            False,
            "That is not a valid time."
        )

    # Cancel any existing scheduled alarm
    alarm_stop_event.set()

    time.sleep(0.05)

    alarm_stop_event.clear()

    alarm_time = target

    alarm_thread = threading.Thread(
        target=alarm_scheduler,
        args=(target,),
        daemon=True
    )

    alarm_thread.start()

    formatted = target.strftime(
        "%I:%M %p"
    )

    return (
        True,
        f"Alarm set for {formatted}."
    )


# =================================================
# STOP ALARM
# =================================================

def stop_alarm():

    global alarm_ringing
    global alarm_time
    global alarm_process

    with alarm_lock:

        was_ringing = alarm_ringing

        alarm_ringing = False
        alarm_time = None

        alarm_stop_event.set()

    if alarm_process is not None:

        try:
            alarm_process.terminate()
        except Exception:
            pass

        alarm_process = None

    if was_ringing:

        print("Alarm stopped.")

        return True

    return False


# =================================================
# REMINDER SYSTEM
# =================================================

def reminder_scheduler(target_datetime, message):

    global reminder_active
    global reminder_time
    global reminder_text

    # -------------------------------------------------
    # WAIT UNTIL REMINDER TIME
    # -------------------------------------------------

    while True:

        remaining = (
            target_datetime -
            datetime.now()
        ).total_seconds()

        if remaining <= 0:
            break

        time.sleep(
            min(remaining, 1.0)
        )

    # -------------------------------------------------
    # REMINDER IS DUE
    # -------------------------------------------------

    reminder_active = True

    reminder_finished_event.clear()

    gui_set_status(
        "REMINDER",
        "#ffb84d"
    )

    print(
        f"\n⏰ REMINDER: {message}"
    )

    # -------------------------------------------------
    # SPEAK REMINDER
    #
    # speak() blocks until macOS finishes speaking,
    # so the event is NOT set until the complete
    # reminder has been spoken.
    # -------------------------------------------------

    speak(
        f"Reminder: {message}"
    )

    gui_set_status(
        "READY",
        "#00ff88"
    )

    # -------------------------------------------------
    # REMINDER COMPLETELY FINISHED
    # -------------------------------------------------

    reminder_active = False

    reminder_time = None
    reminder_text = ""

    # Tell the alarm scheduler that it is now safe
    # to start the alarm.
    reminder_finished_event.set()

def set_reminder_local(command):

    global reminder_thread
    global reminder_time
    global reminder_text

    command = command.strip()

    # -------------------------------------------------
    # Find the time anywhere in the command
    # -------------------------------------------------

    parsed = extract_alarm_time(command)

    if not parsed:
        return (
            False,
            "Sorry, I could not understand the reminder time."
        )

    hour, minute, am_pm = parsed

    target = calculate_alarm_datetime(
        hour,
        minute,
        am_pm
    )

    if target is None:
        return (
            False,
            "That is not a valid time."
        )

    # -------------------------------------------------
    # Extract the reminder message
    # -------------------------------------------------

    text = command.strip()

    # Remove reminder command
    text = re.sub(
        r"^\s*remind\s+me\s+(?:to\s+)?",
        "",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(
        r"^\s*set\s+(?:a\s+)?reminder\s+(?:to\s+)?",
        "",
        text,
        flags=re.IGNORECASE
    )

    # Remove time from the end
    text = re.sub(
        r"\s+(?:at|for)\s+"
        r"\d{1,2}"
        r"(?:[:.]\d{1,2}|\s+\d{1,2})?"
        r"\s*(?:a\.?\s*m\.?|p\.?\s*m\.?)?"
        r"\s*$",
        "",
        text,
        flags=re.IGNORECASE
    )

    message = text.strip(" .,!?\"'")

    if not message:

        return (
            False,
            "What should I remind you about?"
        )

    # -------------------------------------------------
    # Remove time from the END
    # Examples:
    # "drink water at 4:30 pm"
    # "study at 6 pm"
    # "call mom for 7:15"
    # -------------------------------------------------

    message = re.sub(
        r"\s+(?:at|for)\s+"
        r"(?:"
            r"\d{1,2}(?:\s*[:.]\s*\d{1,2})?"
            r"|"
            r"\d{3,4}"
        r")"
        r"\s*(?:a\.?\s*m\.?|p\.?\s*m\.?)?"
        r"\s*$",
        "",
        message,
        flags=re.IGNORECASE
    )

    # -------------------------------------------------
    # Handle:
    # "remind me at 8 pm to do homework"
    # -------------------------------------------------

    if re.match(
        r"^\s*at\s+",
        message,
        flags=re.IGNORECASE
    ):

        message = re.sub(
            r"^\s*at\s+"
            r"\d{1,2}"
            r"(?:\s*[:.]\s*\d{1,2}|\s+\d{1,2})?"
            r"\s*(?:a\.?\s*m\.?|p\.?\s*m\.?)?"
            r"\s*(?:to\s+)?",
            "",
            message,
            flags=re.IGNORECASE
        )

    # -------------------------------------------------
    # Clean message
    # -------------------------------------------------

    message = message.strip(
        " .,!?\"'"
    )

    if not message:

        return (
            False,
            "What should I remind you about?"
        )

    # -------------------------------------------------
    # Save reminder
    # -------------------------------------------------

    reminder_time = target
    reminder_text = message

    reminder_thread = threading.Thread(
        target=reminder_scheduler,
        args=(target, message),
        daemon=True
    )

    reminder_thread.start()

    formatted = target.strftime(
        "%I:%M %p"
    )

    return (
        True,
        f"I'll remind you to {message} at {formatted}."
    )

def get_memory(key: str):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute(
        "SELECT value FROM memory WHERE key = ?",
        (key.lower(),)
    )

    row = cursor.fetchone()
    conn.close()

    return row[0] if row else None

def resolve_entity_name(text: str) -> str:
    """
    Lightweight local cleanup.
    AI is no longer used for every entity.
    """

    text = text.strip()

    corrections = {
        "guru gram": "Gurugram",
        "guru graham": "Gurugram",
        "gurgaon": "Gurugram",
        "new delhi": "New Delhi",
        "delhi": "Delhi",
    }

    key = normalize_text(text)

    return corrections.get(key, text)

def clean_ai_response(text: str) -> str:
    if not text:
        return ""

    # Remove <think>...</think>
    text = re.sub(
        r"<think>.*?</think>",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE
    )

    # Remove common reasoning sections
    text = re.sub(
        r"(?is)^\s*"
        r"(here(?:'s| is)?\s+a\s+thinking\s+process\s*:|"
        r"thinking\s+process\s*:|"
        r"reasoning\s*:|"
        r"analysis\s*:|"
        r"thought\s+process\s*:)"
        r".*?(?=\n\s*(?:final|answer)\s*:|\Z)",
        "",
        text,
    )

    # Remove markdown fences
    text = text.replace("```", "")

    return text.strip()

def ask_ai(
    system_prompt: str,
    user_prompt: str,
    max_chars: int = 300
) -> str:

    answer = None

    # ---------------- GEMINI ----------------

    try:

        response = gemini_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=(
                f"{system_prompt}\n\n"
                f"{user_prompt}\n\n"
                "IMPORTANT:\n"
                "Return only the final answer.\n"
                "Never output reasoning.\n"
                "Never output a thinking process.\n"
                "Never output <think> tags."
            )
        )

        answer = response.text

    except Exception:

        # ---------------- GROQ FALLBACK ----------------

        try:

            response = groq_client.chat.completions.create(
                model="qwen/qwen3.6-27b",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            system_prompt +
                            "\n\nReturn only the final answer. "
                            "Never expose reasoning."
                        )
                    },
                    {
                        "role": "user",
                        "content": user_prompt
                    }
                ],
                temperature=0.3,
            )

            answer = response.choices[0].message.content

        except Exception:

            return (
                "Sorry, I am unable to connect "
                "to the AI service right now."
            )

    answer = clean_ai_response(
        answer or ""
    ).strip()

    if not answer:
        return "Sorry, I could not generate a response."

    if len(answer) > max_chars:
        answer = (
            answer[:max_chars]
            .rsplit(" ", 1)[0]
            + "..."
        )

    return answer

def normalize_text(text: str) -> str:
    text = text.casefold().strip()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text

def normalize_company_name(name: str) -> str:
    name = name.strip()
    name = re.sub(r"\s+", " ", name)
    return name.title()

def normalize_city_name(city: str) -> str:
    city = city.strip()
    city = re.sub(r"\s+", " ", city)
    return city.title()

def normalize_memory_key(key: str) -> str:

    key = normalize_text(
        key
    )

    key = re.sub(
        r"^(?:my|the)\s+",
        "",
        key
    ).strip()

    key = re.sub(
        r"\s+",
        " ",
        key
    ).strip()

    return key

def get_recent_history(limit_lines: int = 12) -> str:
    """Return the last few conversation lines for context."""

    if not os.path.exists("conversation_history.txt"):
        return ""

    try:
        with open("conversation_history.txt", "r", encoding="utf-8") as f:
            lines = f.readlines()

        return "".join(lines[-limit_lines:]).strip()

    except Exception:
        return ""

def detect_memory_command(command: str):
    """
    Detect memory save / recall commands locally.

    Examples:

        My school name is Damoria School
        My school is Damoria School and my city is Gurugram
        Remember that my favourite singer is Arijit Singh

        What is my school and city name?
        Who is my favourite singer?
        Tell me my city
        What do you remember about me?
    """

    original = command.strip()

    if not original:
        return None

    text = normalize_text(original)

    # -------------------------------------------------
    # LIST ALL MEMORIES
    # -------------------------------------------------

    list_patterns = [
        r"^what do you remember about me$",
        r"^what did i tell you to remember$",
        r"^what did i told you to remember$",
        r"^list my memories$",
        r"^show my memories$",
        r"^tell me what you remember about me$",
    ]

    for pattern in list_patterns:
        if re.fullmatch(pattern, text):
            return {
                "type": "list_all"
            }

    # -------------------------------------------------
    # SAVE MEMORY
    # -------------------------------------------------

    is_explicit_memory = (
        text.startswith("remember ")
        or text.startswith("remember that ")
        or text.startswith("store ")
        or text.startswith("save ")
        or bool(
            re.search(
                r"\bmy\s+.+?\s+is\s+.+",
                original,
                flags=re.IGNORECASE
            )
        )
    )

    # -------------------------------------------------
    # IMPORTANT:
    # Check whether this is actually a QUESTION.
    # -------------------------------------------------

    question_words = (
        "what ",
        "who ",
        "where ",
        "when ",
        "which ",
        "do you know ",
        "tell me "
    )

    is_question = (
        text.startswith(question_words)
        or text.endswith("?")
    )

    # If it looks like a question, don't treat it
    # as a memory-save command.
    if is_question:

        # -------------------------------------------------
        # IMPORTANT:
        # Do NOT treat normal information questions
        # as memory questions.
        #
        # Examples:
        # "What is today's date and time?"
        # "What is the current time?"
        # "What is today's date?"
        # -------------------------------------------------

        non_memory_questions = [
            "date",
            "time",
            "today",
            "tomorrow",
            "yesterday",
            "current time",
            "current date",
            "weather",
            "temperature",
            "forecast",
            "news",
        ]

        if any(
            phrase in text
            for phrase in non_memory_questions
        ):
            return None

        recall_patterns = [
            r"^what is my (.+)$",
            r"^what are my (.+)$",
            r"^who is my (.+)$",
            r"^who are my (.+)$",
            r"^tell me my (.+)$",
            r"^tell me about my (.+)$",
            r"^do you know my (.+)$",
        ]

        for pattern in recall_patterns:

            match = re.fullmatch(
                pattern,
                original,
                flags=re.IGNORECASE
            )

            if match:

                key_text = match.group(1).strip()

                key_text = re.sub(
                    r"[?.!,]+$",
                    "",
                    key_text
                ).strip()

                if key_text:

                    return {
                        "type": "recall",
                        "key": key_text
                    }

        return None

    # -------------------------------------------------
    # NOT A MEMORY
    # -------------------------------------------------

    if not is_explicit_memory:
        return None

    # A memory save must contain an actual value.
    if not re.search(
        r"(?:^|\s)(?:my\s+)?[^,]+?\s+is\s+.+",
        original,
        flags=re.IGNORECASE
    ):
        return None

    # -------------------------------------------------
    # REMOVE MEMORY PREFIX
    # -------------------------------------------------

    save_text = original

    prefix_patterns = [
        r"^\s*remember\s+that\s+",
        r"^\s*remember\s+",
        r"^\s*store\s+",
        r"^\s*save\s+",
    ]

    for pattern in prefix_patterns:

        new_text = re.sub(
            pattern,
            "",
            save_text,
            count=1,
            flags=re.IGNORECASE
        )

        if new_text != save_text:
            save_text = new_text
            break

    # -------------------------------------------------
    # SPLIT MULTIPLE MEMORY FACTS
    #
    # Example:
    #
    # My school is Damoria School and my city is Gurugram
    #
    # becomes:
    #
    # My school is Damoria School
    # My city is Gurugram
    # -------------------------------------------------

    save_text = re.sub(
        r"\s+\band\b\s+(?=(?:my\s+)?[^,]+?\s+\bis\b\s+)",
        ", ",
        save_text,
        flags=re.IGNORECASE
    )

    parts = [
        part.strip()
        for part in save_text.split(",")
        if part.strip()
    ]

    items = []

    # -------------------------------------------------
    # EXTRACT "X IS Y"
    # -------------------------------------------------

    for part in parts:

        match = re.fullmatch(
            r"(?:my\s+)?(.+?)\s+is\s+(.+)",
            part,
            flags=re.IGNORECASE
        )

        if not match:
            continue

        key = match.group(1).strip()
        value = match.group(2).strip()

        if not key or not value:
            continue

        key = normalize_memory_key(key)

        # Remove punctuation from the end
        value = value.rstrip(" .,!?\"'")

        if not value:
            continue

        items.append({
            "key": key,
            "value": value
        })

    if items:

        return {
            "type": "save",
            "items": items
        }

    return None

def extract_local_entity(text: str, intent: str) -> str:
    """
    Extract the target of a command locally.

    This does not know specific apps, websites,
    songs, cities, companies, etc.

    It identifies the grammatical target instead.
    """

    text = text.strip()

    if not text:
        return ""

    # -------------------------------------------------
    # Remove wake word if it appears in the command.
    # -------------------------------------------------

    text = re.sub(
        r"\bjarvis\b",
        "",
        text,
        flags=re.IGNORECASE
    ).strip()

    # -------------------------------------------------
    # Generic command-to-target structures.
    #
    # These are linguistic patterns rather than
    # application-specific hardcoding.
    # -------------------------------------------------

    patterns = {
        "open_app": [
            r"^(?:please\s+)?open\s+(.+?)$",
            r"^(?:please\s+)?launch\s+(.+?)$",
            r"^(?:please\s+)?start\s+(.+?)$",
            r"^(?:please\s+)?go\s+to\s+(.+?)$",
        ],

        "play": [
            r"^(?:please\s+)?play\s+(.+?)$",
            r"^(?:please\s+)?listen\s+to\s+(.+?)$",
            r"^(?:please\s+)?watch\s+(.+?)$",
        ],

        "search": [
            r"^(?:please\s+)?search\s+(?:for\s+)?(.+?)$",
            r"^(?:please\s+)?google\s+(.+?)$",
            r"^(?:please\s+)?look\s+(?:for|up)\s+(.+?)$",
            r"^(?:please\s+)?find\s+information\s+(?:about|on)\s+(.+?)$",
        ],

        "weather": [
            r"weather\s+(?:in|for)\s+(.+?)$",
            r"temperature\s+(?:in|for)\s+(.+?)$",
            r"forecast\s+(?:in|for)\s+(.+?)$",
            r"rain\s+(?:in|for)\s+(.+?)$",
        ],

        "news": [
            r"news\s+(?:about|on)\s+(.+?)$",
            r"headlines\s+(?:about|on)\s+(.+?)$",
            r"latest\s+news\s+(?:about|on)\s+(.+?)$",
        ]
    }

    intent_patterns = patterns.get(intent, [])

    for pattern in intent_patterns:

        match = re.search(
            pattern,
            text,
            flags=re.IGNORECASE
        )

        if match:

            entity = match.group(1).strip()

            # Remove conversational endings.
            entity = re.sub(
                r"\s+(?:please|thanks|thank you)$",
                "",
                entity,
                flags=re.IGNORECASE
            )

            return entity.strip(
                " .,!?\"'"
            )

    return ""

def understand_command(text: str, history: str = "") -> dict:
    """
    Understand the user's request semantically.

    The AI decides:
        - intent
        - entity
        - action
        - whether external web information is required
        - the best search query when web information is required

    The browser is never opened by this function.
    """

    original = text.strip()

    if not original:

        return {
            "intent": "general",
            "entity": "",
            "action": "general",
            "confidence": 0.0,
            "requires_web": False,
            "search_query": ""
        }

    prompt = f"""
You are the semantic command-understanding engine for a voice assistant
named JARVIS.

Your job is to understand what the user wants and decide whether JARVIS
needs information from the web.

AVAILABLE INTENTS

open_app
The user wants to open an application or website.

play
The user wants to play music, a song, video, movie, or other media.

weather
The user wants weather, temperature, forecast, rainfall information,
or a weather-based recommendation.

datetime
The user wants the current date or time.

search
The user explicitly asks JARVIS to search the web, Google, or the internet.

news
The user wants current news or news about a topic.

alarm
The user wants to schedule an alarm or wake-up alert.

reminder
The user wants to schedule a reminder.

exit
The user wants JARVIS to stop or shut down.

general
Normal conversation, explanations, translations, definitions, historical
questions, scientific questions, opinions, and general knowledge.

WEB INFORMATION RULE

Set "requires_web" to true when the answer depends on information that
may be current, changing, obscure, or needs verification.

Examples:

"How many career goals has Cristiano Ronaldo scored?"
→ general
→ requires_web: true
→ search_query: "Cristiano Ronaldo career goals"

"Who is the current Prime Minister of India?"
→ general
→ requires_web: true

"What is the population of Tokyo?"
→ general
→ requires_web: true

"What is photosynthesis?"
→ general
→ requires_web: false

"Who was Albert Einstein?"
→ general
→ requires_web: false

"Explain Newton's first law."
→ general
→ requires_web: false

If the user explicitly says search, Google, internet, look up, browse,
or find online, set requires_web to true.

IMPORTANT

A person, company, place, or topic appearing in a question does NOT
automatically mean a web search is required.

Use your judgment.

For current sports statistics, latest information, recent events,
prices, rankings, schedules, and changing facts, prefer requires_web=true.

When web information is required, create a short, precise search query
containing the important subject and the fact being requested.

Do not invent facts.

Proper names must be preserved correctly.
Correct obvious speech-recognition errors using context.

Return JSON only.

Return exactly:

{{
    "intent": "open_app|play|weather|datetime|search|news|alarm|reminder|exit|general",
    "entity": "",
    "action": "open|play|get_weather|get_datetime|search|get_news|set_alarm|set_reminder|shutdown|general",
    "confidence": 0.0,
    "requires_web": false,
    "search_query": ""
}}

Conversation history:
{history}

User command:
{original}
"""

    # -------------------------------------------------
    # PRIMARY AI CLASSIFICATION
    # -------------------------------------------------

    try:

        response = groq_client.chat.completions.create(
            model="qwen/qwen3.6-27b",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a semantic intent classifier. "
                        "Return valid JSON only. "
                        "Do not explain."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0
        )

        raw = (
            response.choices[0]
            .message
            .content
            or ""
        )

        raw = clean_ai_response(
            raw
        ).strip()

        start = raw.find("{")
        end = raw.rfind("}")

        if start != -1 and end != -1:

            data = json.loads(
                raw[start:end + 1]
            )

            valid_intents = {
                "open_app",
                "play",
                "weather",
                "datetime",
                "search",
                "news",
                "alarm",
                "reminder",
                "exit",
                "general"
            }

            intent = str(
                data.get(
                    "intent",
                    "general"
                )
            ).strip().lower()

            if intent not in valid_intents:
                intent = "general"

            entity = str(
                data.get(
                    "entity",
                    ""
                )
            ).strip()

            action = str(
                data.get(
                    "action",
                    "general"
                )
            ).strip().lower()

            try:

                confidence = float(
                    data.get(
                        "confidence",
                        0.0
                    )
                )

            except (
                TypeError,
                ValueError
            ):

                confidence = 0.0

            confidence = max(
                0.0,
                min(
                    confidence,
                    1.0
                )
            )

            requires_web = bool(
                data.get(
                    "requires_web",
                    False
                )
            )

            search_query = str(
                data.get(
                    "search_query",
                    ""
                )
            ).strip()

            return {
                "intent": intent,
                "entity": entity,
                "action": action,
                "confidence": confidence,
                "requires_web": requires_web,
                "search_query": search_query
            }

    except Exception as e:

        print(
            "AI intent error:",
            e
        )

    # -------------------------------------------------
    # LOCAL ML FALLBACK
    # -------------------------------------------------

    try:

        X = vectorizer.transform(
            [original]
        )

        probabilities = (
            intent_model
            .predict_proba(X)[0]
        )

        classes = intent_model.classes_

        best_index = int(
            np.argmax(
                probabilities
            )
        )

        intent = str(
            classes[best_index]
        )

        confidence = float(
            probabilities[best_index]
        )

        entity = extract_local_entity(
            original,
            intent
        )

        action_map = {
            "open_app": "open",
            "play": "play",
            "weather": "get_weather",
            "search": "search",
            "news": "get_news",
            "exit": "shutdown",
            "general": "general"
        }

        return {
            "intent": intent,
            "entity": entity,
            "action": action_map.get(
                intent,
                "general"
            ),
            "confidence": confidence,
            "requires_web": (
                intent in {
                    "search",
                    "news"
                }
            ),
            "search_query": original
        }

    except Exception as e:

        print(
            "ML fallback error:",
            e
        )

    return {
        "intent": "general",
        "entity": "",
        "action": "general",
        "confidence": 0.0,
        "requires_web": False,
        "search_query": ""
    }

def extract_weather_city(text: str) -> str | None:
    text = text.strip()

    patterns = [
        r"weather in ([A-Za-z ]+)",
        r"temperature in ([A-Za-z ]+)",
        r"forecast in ([A-Za-z ]+)",
        r"forecast for ([A-Za-z ]+)",
        r"humidity in ([A-Za-z ]+)",
        r"rain in ([A-Za-z ]+)",
        r"umbrella in ([A-Za-z ]+)",
    ]

    lower = text.lower()

    for pattern in patterns:
        match = re.search(pattern, lower)
        if match:
            city = match.group(1).strip()
            city = re.sub(r"\b(today|now|right now|currently|please)\b", "", city)
            city = city.strip()

            if city:
                return city.title()

    return None

# =================================================
# JARVIS GUI
# =================================================

def gui_after(callback):

    if gui_root is None:
        return

    try:
        gui_root.after(0, callback)
    except tk.TclError:
        pass


def gui_set_status(status, color="#00ff88"):

    def update():

        if gui_status_label is None:
            return

        gui_status_label.config(
            text=f"●  {status}",
            fg=color
        )

    gui_after(update)


def gui_add_message(role, message):

    def update():

        if gui_conversation is None:
            return

        gui_conversation.config(
            state="normal"
        )

        if role == "YOU":

            gui_conversation.insert(
                "end",
                "YOU\n",
                "user_name"
            )

            gui_conversation.insert(
                "end",
                f"{message}\n\n",
                "user_message"
            )

        else:

            gui_conversation.insert(
                "end",
                "JARVIS\n",
                "jarvis_name"
            )

            gui_conversation.insert(
                "end",
                f"{message}\n\n",
                "jarvis_message"
            )

        gui_conversation.config(
            state="disabled"
        )

        gui_conversation.see("end")

    gui_after(update)


def update_gui_clock():

    if gui_clock_label is None:
        return

    current = datetime.now().strftime(
        "%I:%M:%S %p"
    )

    gui_clock_label.config(
        text=current
    )

    if gui_root is not None:

        try:
            gui_root.after(
                1000,
                update_gui_clock
            )
        except tk.TclError:
            pass


def execute_command(command):

    if not command:
        return

    with command_lock:

        try:

            processCommand(
                command,
                recognizer,
                whisper_model
            )

        except Exception as e:

            print(
                "Command execution error:",
                type(e).__name__,
                e
            )

            answer = (
                "Sorry, something went wrong "
                "while processing that command."
            )

            print(answer)
            speak(answer)

def on_gui_close():

    print(
        "\nJARVIS window closed."
    )

    voice_stop_event.set()

    stop_alarm()

    if gui_root is not None:

        try:
            gui_root.destroy()
        except tk.TclError:
            pass


def create_gui():

    global gui_root
    global gui_status_label
    global gui_conversation
    global gui_clock_label

    # -------------------------------------------------
    # WINDOW
    # -------------------------------------------------

    gui_root = tk.Tk()

    gui_root.title(
        "JARVIS — Personal AI Assistant"
    )

    gui_root.geometry(
        "900x680"
    )

    gui_root.minsize(
        760,
        600
    )

    gui_root.configure(
        bg="#080d12"
    )

    gui_root.protocol(
        "WM_DELETE_WINDOW",
        on_gui_close
    )

    # -------------------------------------------------
    # HEADER
    # -------------------------------------------------

    header = tk.Frame(
        gui_root,
        bg="#080d12"
    )

    header.pack(
        fill="x",
        padx=35,
        pady=(25, 10)
    )

    title = tk.Label(
        header,
        text="J A R V I S",
        font=("Arial", 30, "bold"),
        fg="#00d9ff",
        bg="#080d12"
    )

    title.pack(
        side="left"
    )

    gui_clock_label = tk.Label(
        header,
        text="--:--:--",
        font=("Arial", 14),
        fg="#7f8c8d",
        bg="#080d12"
    )

    gui_clock_label.pack(
        side="right",
        pady=10
    )

    subtitle = tk.Label(
        header,
        text="PERSONAL AI ASSISTANT",
        font=("Arial", 9),
        fg="#687783",
        bg="#080d12"
    )

    subtitle.pack(
        side="left",
        padx=(15, 0),
        pady=(11, 0)
    )

    # -------------------------------------------------
    # STATUS PANEL
    # -------------------------------------------------

    status_frame = tk.Frame(
        gui_root,
        bg="#101820",
        highlightthickness=1,
        highlightbackground="#1c303d"
    )

    status_frame.pack(
        fill="x",
        padx=35,
        pady=10
    )

    gui_status_label = tk.Label(
        status_frame,
        text="●  STARTING",
        font=("Arial", 13, "bold"),
        fg="#00ff88",
        bg="#101820"
    )

    gui_status_label.pack(
        anchor="w",
        padx=18,
        pady=14
    )

    # -------------------------------------------------
    # CONVERSATION PANEL
    # -------------------------------------------------

    conversation_frame = tk.Frame(
        gui_root,
        bg="#0f161d",
        highlightthickness=1,
        highlightbackground="#1c303d"
    )

    conversation_frame.pack(
        fill="both",
        expand=True,
        padx=35,
        pady=(5, 15)
    )

    gui_conversation = scrolledtext.ScrolledText(
        conversation_frame,
        bg="#0f161d",
        fg="#d9e2e8",
        insertbackground="white",
        selectbackground="#173242",
        font=("Arial", 12),
        wrap="word",
        bd=0,
        relief="flat",
        padx=20,
        pady=20
    )

    gui_conversation.pack(
        fill="both",
        expand=True
    )

    gui_conversation.tag_config(
        "user_name",
        foreground="#ffffff",
        font=("Arial", 11, "bold")
    )

    gui_conversation.tag_config(
        "user_message",
        foreground="#aebbc5",
        font=("Arial", 12)
    )

    gui_conversation.tag_config(
        "jarvis_name",
        foreground="#00d9ff",
        font=("Arial", 11, "bold")
    )

    gui_conversation.tag_config(
        "jarvis_message",
        foreground="#eafaff",
        font=("Arial", 12)
    )

    gui_conversation.config(
        state="disabled"
    )

    # -------------------------------------------------
    # VOICE INDICATOR
    # -------------------------------------------------

    voice_frame = tk.Frame(
        gui_root,
        bg="#080d12"
    )

    voice_frame.pack(
        fill="x",
        padx=35,
        pady=(5, 20)
    )

    voice_label = tk.Label(
        voice_frame,
        text="🎙  Say \"Jarvis\" to interact",
        font=("Arial", 12),
        fg="#687783",
        bg="#080d12"
    )

    voice_label.pack(
        pady=5
    )

    # -------------------------------------------------
    # FOOTER
    # -------------------------------------------------

    footer = tk.Label(
        gui_root,
        text="Wake word: Jarvis   •   Voice + AI + Memory + Automation",
        font=("Arial", 9),
        fg="#53616b",
        bg="#080d12"
    )

    footer.pack(
        pady=(0, 15)
    )

    update_gui_clock()

    gui_status_label.config(
        text="●  READY",
        fg="#00ff88"
    )

# SPEAK FUNCTION
def speak(text: str) -> None:

    text = str(text)

    gui_add_message(
        "JARVIS",
        text
    )

    gui_set_status(
        "SPEAKING",
        "#00d9ff"
    )

    safe_text = shlex.quote(
        text
    )

    os.system(
        f"say -v Daniel -r {VOICE_RATE} {safe_text}"
    )

    gui_set_status(
        "READY",
        "#00ff88"
    )

# LISTEN FUNCTION
def listen_command(recognizer, source, whisper_model):
    try:
        audio = recognizer.listen(
            source,
            timeout=COMMAND_TIMEOUT_SECONDS,
            phrase_time_limit=COMMAND_PHRASE_LIMIT_SECONDS
        )
    except sr.WaitTimeoutError:
        return None

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_audio:
            temp_audio.write(audio.get_wav_data())
            temp_path = temp_audio.name

        segments, _ = whisper_model.transcribe(
            temp_path,
            language="en",
            vad_filter=True
        )

        command = "".join(segment.text for segment in segments).strip()

        if command:
            return command

    except Exception as e:
        print("Whisper error:", e)

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

    # Fallback to Google only if Whisper failed
    try:
        return recognizer.recognize_google(audio).strip()
    except Exception:
        return None

# WEATHER FUNCTION USING OPEN-METEO

weather_codes = {
    0: "clear sky",

    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",

    45: "fog",
    48: "depositing rime fog",

    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",

    56: "light freezing drizzle",
    57: "dense freezing drizzle",

    61: "slight rain",
    63: "moderate rain",
    65: "heavy rain",

    66: "light freezing rain",
    67: "heavy freezing rain",

    71: "slight snow fall",
    73: "moderate snow fall",
    75: "heavy snow fall",

    77: "snow grains",

    80: "slight rain showers",
    81: "moderate rain showers",
    82: "violent rain showers",

    85: "slight snow showers",
    86: "heavy snow showers",

    95: "thunderstorm",
    96: "thunderstorm with slight hail",
    99: "thunderstorm with heavy hail"
}

def get_weather(city: str) -> str:
    try:
        normalized = normalize_city_name(city)

        if normalized:
            city = normalized.strip()

        continents = {
            "africa",
            "asia",
            "europe",
            "north america",
            "south america",
            "antarctica",
            "australia"
        }

        if normalize_text(city) in continents:
            return (
                f"{city.title()} is a continent, not a city. "
                "Please tell me a country or city name."
            )

        geo_url = (
            f"https://geocoding-api.open-meteo.com/v1/search?name={urllib.parse.quote(city)}&count=1"
        )

        geo_response = requests.get(geo_url, timeout=10).json()

        if "results" not in geo_response:
            return f"Sorry, I could not find the city {city}."

        place = geo_response["results"][0]

        lat = place["latitude"]
        lon = place["longitude"]
        city_name = place["name"]
        country = place.get("country", "")

        weather_url = (
            f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current=temperature_2m,weather_code"
        )

        weather_data = requests.get(weather_url, timeout=10).json()

        current = weather_data["current"]

        temp = current["temperature_2m"]
        code = current["weather_code"]

        condition = weather_codes.get(code, "unknown weather")

        return (
            f"Weather in {city_name}, {country}: {condition}. "
            f"Temperature is {temp} degree Celsius."
        )

    except Exception as e:
        print("Weather error:", e)
        return "Sorry, I could not get the weather right now."

def get_topic_news(topic: str) -> list[str]:

    try:
        topic = normalize_company_name(topic)

        query = urllib.parse.quote(topic)

        url = (
            f"https://gnews.io/api/v4/search?"
            f"q={query}&lang=en&country=in&max=5&apikey={gnewsapi}"
        )

        response = requests.get(url, timeout=10)

        if response.status_code != 200:
            return [
                f"I could not find recent news about {topic}."
            ]

        data = response.json()
        articles = data.get("articles", [])

        if not articles:
            return [
                f"I could not find recent news about {topic}."
            ]

        headlines = []

        for article in articles[:5]:
            title = article.get("title")

            if title:
                headlines.append(title)

        return headlines

    except Exception as e:
        print("Topic news error:", e)
        return [
            "Sorry, I could not fetch topic news right now."
        ]

# =================================================
# OPTIMIZE WEB SEARCH QUERY
# =================================================

def optimize_search_query(user_question: str, suggested_query: str = "") -> str:
    """
    Convert the user's spoken question into a clean,
    precise web-search query.

    This also corrects obvious speech-recognition
    mistakes using context instead of hardcoded names.
    """

    base_query = (
        suggested_query.strip()
        if suggested_query.strip()
        else user_question.strip()
    )

    if not base_query:
        return user_question.strip()

    prompt = f"""
Create the best possible web search query for this user's question.

Rules:

- Preserve the actual meaning of the question.
- Correct obvious speech-recognition mistakes using context.
- Preserve proper names correctly.
- Remove unnecessary conversational words.
- Keep the important subject and requested fact.
- Do not answer the question.
- Return ONLY the search query.
- Keep it concise.

User question:
{user_question}

Current suggested query:
{base_query}
"""

    try:

        response = groq_client.chat.completions.create(
            model="qwen/qwen3.6-27b",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You create concise and accurate "
                        "web search queries. "
                        "Return only the query."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0
        )

        query = (
            response.choices[0]
            .message
            .content
            or ""
        ).strip()

        query = query.strip(
            "\"'`"
        )

        if query:
            return query

    except Exception as e:

        print(
            "Search query optimization error:",
            e
        )

    return base_query

# =================================================
# BACKEND WEB SEARCH
# =================================================

def search_web_backend(query: str) -> str:
    """
    Search the web silently.

    Google is attempted first.
    Bing and DuckDuckGo are used as fallbacks if
    Google does not provide usable result text.

    No browser window is opened.
    """

    query = query.strip()

    if not query:
        return ""

    # =================================================
    # GOOGLE
    # =================================================

    try:

        google_url = (
            "https://www.google.com/search?q="
            + urllib.parse.quote(query)
        )

        response = requests.get(
            google_url,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 "
                    "(Macintosh; Intel Mac OS X 10_15_7) "
                    "AppleWebKit/537.36 "
                    "(KHTML, like Gecko) "
                    "Chrome/126 Safari/537.36"
                ),
                "Accept-Language": "en-US,en;q=0.9"
            },
            timeout=10
        )

        if response.status_code == 200:

            soup = BeautifulSoup(
                response.text,
                "html.parser"
            )

            results = []

            # -------------------------------------------------
            # FEATURED ANSWER / KNOWLEDGE PANEL
            # -------------------------------------------------

            featured_selectors = [
                '[data-attrid="wa"]',
                '[data-attrid="suggestion"]',
                '.kp-wholepage',
                '.g'
            ]

            for selector in featured_selectors:

                for block in soup.select(
                    selector
                ):

                    text = block.get_text(
                        " ",
                        strip=True
                    )

                    if not text:
                        continue

                    # Avoid enormous Google page dumps.
                    if 20 <= len(text) <= 1500:

                        results.append(
                            text
                        )

                        if len(results) >= 3:
                            break

                if len(results) >= 3:
                    break

            # -------------------------------------------------
            # NORMAL GOOGLE SEARCH RESULTS
            # -------------------------------------------------

            if len(results) < 3:

                headings = soup.find_all(
                    "h3"
                )

                for heading in headings:

                    title = heading.get_text(
                        " ",
                        strip=True
                    )

                    if not title:
                        continue

                    # Find a nearby result container.
                    container = heading.parent

                    for _ in range(4):

                        if container is None:
                            break

                        text = container.get_text(
                            " ",
                            strip=True
                        )

                        if (
                            text
                            and len(text) <= 1800
                        ):

                            if text not in results:

                                results.append(
                                    text
                                )

                            break

                        container = (
                            container.parent
                        )

                    if len(results) >= 5:
                        break

            # -------------------------------------------------
            # CLEAN RESULTS
            # -------------------------------------------------

            cleaned_results = []

            for item in results:

                item = re.sub(
                    r"\s+",
                    " ",
                    item
                ).strip()

                if not item:
                    continue

                if item not in cleaned_results:

                    cleaned_results.append(
                        item
                    )

            if cleaned_results:

                return "\n\n".join(
                    cleaned_results[:5]
                )

    except Exception as e:

        print(
            "Google backend search error:",
            e
        )

    # =================================================
    # BING FALLBACK
    # =================================================

    try:

        bing_url = (
            "https://www.bing.com/search?q="
            + urllib.parse.quote(query)
        )

        response = requests.get(
            bing_url,
            headers={
                "User-Agent": "Mozilla/5.0",
                "Accept-Language": "en-US,en;q=0.9"
            },
            timeout=10
        )

        if response.status_code == 200:

            soup = BeautifulSoup(
                response.text,
                "html.parser"
            )

            results = []

            for item in soup.select(
                "li.b_algo"
            ):

                title_element = item.select_one(
                    "h2"
                )

                snippet_element = item.select_one(
                    ".b_caption p"
                )

                if not title_element:
                    continue

                title = title_element.get_text(
                    " ",
                    strip=True
                )

                snippet = ""

                if snippet_element:

                    snippet = (
                        snippet_element
                        .get_text(
                            " ",
                            strip=True
                        )
                    )

                if title:

                    if snippet:

                        results.append(
                            f"{title}: {snippet}"
                        )

                    else:

                        results.append(
                            title
                        )

                if len(results) >= 5:
                    break

            if results:

                return "\n\n".join(
                    results
                )

    except Exception as e:

        print(
            "Bing backend search error:",
            e
        )

    # =================================================
    # DUCKDUCKGO FALLBACK
    # =================================================

    try:

        duck_url = (
            "https://html.duckduckgo.com/html/"
            "?q="
            + urllib.parse.quote(query)
        )

        response = requests.get(
            duck_url,
            headers={
                "User-Agent": "Mozilla/5.0",
                "Accept-Language": "en-US,en;q=0.9"
            },
            timeout=10
        )

        if response.status_code == 200:

            soup = BeautifulSoup(
                response.text,
                "html.parser"
            )

            results = []

            for item in soup.select(
                ".result"
            ):

                title_element = item.select_one(
                    ".result__a"
                )

                snippet_element = item.select_one(
                    ".result__snippet"
                )

                if not title_element:
                    continue

                title = title_element.get_text(
                    " ",
                    strip=True
                )

                snippet = ""

                if snippet_element:

                    snippet = (
                        snippet_element
                        .get_text(
                            " ",
                            strip=True
                        )
                    )

                if title:

                    if snippet:

                        results.append(
                            f"{title}: {snippet}"
                        )

                    else:

                        results.append(
                            title
                        )

                if len(results) >= 5:
                    break

            if results:

                return "\n\n".join(
                    results
                )

    except Exception as e:

        print(
            "DuckDuckGo backend search error:",
            e
        )

    return ""

# =================================================
# ANSWER FROM WEB RESULTS
# =================================================

def answer_from_web(
    user_question: str,
    search_query: str,
    search_results: str
) -> str:

    if not search_results:

        return (
            "I could not find reliable information "
            "about that right now."
        )

    answer = ask_ai(
        system_prompt=(
            "You are Jarvis, a voice assistant. "

            "Answer the user's question using the supplied "
            "web search results. "

            "Reason over the results carefully and combine "
            "relevant information when necessary. "

            "Do not simply repeat search-result titles. "

            "When the user asks for a number, statistic, date, "
            "ranking, score, measurement, or other factual value, "
            "extract the most relevant value available in the "
            "search results. "

            "If multiple results provide different values, "
            "prefer the most recent and credible result and "
            "explain briefly if the exact value varies. "

            "Do not invent information that is unsupported "
            "by the web results. "

            "Do not tell the user to open Google or another "
            "website. "

            "Answer directly. "

            "Keep the response concise but useful for both "
            "voice and the JARVIS GUI."
        ),
        user_prompt=(
            f"User question:\n"
            f"{user_question}\n\n"

            f"Search query:\n"
            f"{search_query}\n\n"

            f"Web search results:\n"
            f"{search_results}"
        ),
        max_chars=700
    )

    return answer

def chat_history(command, answer):
        with open("conversation_history.txt", "a") as f:
            f.write(f"User: {command}\n")
            f.write(f"Jarvis: {answer}\n\n")

# ---------------- SMART OPEN / PLAY ----------------

def looks_like_media_request(text: str) -> bool:
    if not text:
        return False

    text = normalize_text(text)

    media_keywords = [
        "song", "music", "video", "movie", "episode",
        "trailer", "album", "playlist", "listen", "watch"
    ]

    return any(keyword in text for keyword in media_keywords)

def open_first_youtube_result(query: str) -> bool:
    """
    Search YouTube and open the first video result.
    """

    try:
        search_query = urllib.parse.quote(query)

        url = (
            "https://www.youtube.com/results?search_query="
            f"{search_query}"
        )

        response = requests.get(
            url,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=10,
        )

        match = re.search(
            r'"videoId":"([a-zA-Z0-9_-]{11})"',
            response.text
        )

        if not match:
            return False

        video_id = match.group(1)

        video_url = (
            f"https://www.youtube.com/watch?v={video_id}"
        )

        webbrowser.open(video_url)

        return True

    except Exception as e:
        print("YouTube search error:", e)
        return False


def open_application(app_name: str) -> bool:
    """
    Ask macOS to open the application.
    """

    try:
        target = app_name.strip().rstrip(".,!?")

        if not target:
            return False

        result = os.system(
            f'open -a "{target}"'
        )

        if result == 0:
            print(f"Opening application: {target}")
            speak(f"Opening {target}")
            return True

        return False

    except Exception as e:
        print("Application error:", e)
        return False


def open_website(name: str) -> bool:
    """
    Find and open a website dynamically.
    No hardcoded website dictionary.
    """

    try:
        target = name.strip().rstrip(".,!?")

        if not target:
            return False

        if target.startswith(
            ("http://", "https://")
        ):
            webbrowser.open(target)
            return True

        query = urllib.parse.quote(target)

        search_url = (
            "https://html.duckduckgo.com/html/"
            f"?q={query}"
        )

        response = requests.get(
            search_url,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=10,
        )

        soup = BeautifulSoup(
            response.text,
            "html.parser"
        )

        first = soup.select_one("a.result__a")

        if not first:
            return False

        url = first.get("href")

        if not url:
            return False

        parsed = urllib.parse.urlparse(url)

        params = urllib.parse.parse_qs(
            parsed.query
        )

        if "uddg" in params:
            url = urllib.parse.unquote(
                params["uddg"][0]
            )

        print(f"Opening website: {url}")

        webbrowser.open(url)

        return True

    except Exception as e:
        print("Website error:", e)
        return False

def smart_open(target: str) -> bool:
    target = target.strip().rstrip(".,!?")

    if not target:
        return False

    resolved_target = resolve_entity_name(
        target
    )

    if looks_like_media_request(target):
        if open_first_youtube_result(resolved_target):
            speak(f"Opening {resolved_target}")
            return True

    if open_application(resolved_target):
        return True

    if open_website(resolved_target):
        speak(f"Opening {resolved_target}")
        return True

    return False

def get_all_memories():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute(
        "SELECT key, value FROM memory ORDER BY key"
    )

    rows = cursor.fetchall()

    conn.close()

    unique = {}
    
    for key, value in rows:
        normalized_key = normalize_memory_key(key)
        unique[normalized_key] = value

    return list(unique.items())

def expand_memory_keys(raw_key: str):
    """
    Convert a natural-language memory question into
    memory concepts that exist in the database.

    This is completely dynamic:
    no school/city/singer/footballer/cricketer
    names are hardcoded.
    """

    text = normalize_text(raw_key)

    if not text:
        return []

    memories = get_all_memories()

    if not memories:
        return []

    stored_keys = [
        normalize_memory_key(key)
        for key, _ in memories
    ]

    requested = []

    # -------------------------------------------------
    # Remove common question wording
    # -------------------------------------------------

    text = re.sub(
        r"^(?:what|who|where|when|which)\s+(?:is|are)\s+",
        "",
        text
    )

    text = re.sub(
        r"^(?:tell me|do you know)\s+",
        "",
        text
    )

    # -------------------------------------------------
    # Remove punctuation
    # -------------------------------------------------

    text = text.replace(",", " ")
    text = text.replace("?", " ")

    # -------------------------------------------------
    # Find stored memory keys directly inside
    # the user's request.
    #
    # Example:
    #
    # "my favourite singer my favourite footballer
    #  my favourite cricketer"
    #
    # Stored keys:
    #
    # favourite singer
    # favourite footballer
    # favourite cricketer
    #
    # All three are found.
    # -------------------------------------------------

    normalized_text = normalize_memory_key(text)

    # Check longer keys first so that a longer
    # memory concept gets priority.
    stored_keys_sorted = sorted(
        set(stored_keys),
        key=len,
        reverse=True
    )

    for stored_key in stored_keys_sorted:

        key_text = normalize_memory_key(
            stored_key
        )

        if not key_text:
            continue

        # Exact phrase occurrence
        pattern = (
            r"\b"
            + re.escape(key_text)
            + r"\b"
        )

        if re.search(
            pattern,
            normalized_text
        ):

            if key_text not in requested:
                requested.append(key_text)

    # -------------------------------------------------
    # If direct matching found nothing, fall back
    # to the original requested text.
    # -------------------------------------------------

    if not requested:

        parts = re.split(
            r",|\band\b",
            text
        )

        for part in parts:

            part = part.strip()

            if not part:
                continue

            part = normalize_memory_key(part)

            if part and part not in requested:
                requested.append(part)

    return requested

def find_best_memory_matches(requested_keys, memories):
    """
    Match requested concepts against stored memories
    using local token similarity.

    No AI.
    No hardcoded memory names.

    Example:

        Requested:
            school name
            city name

        Stored:
            school name -> Dharmara School
            city -> Gurugram

    The function compares the words and finds the
    closest stored memories.
    """

    if not requested_keys or not memories:
        return [], requested_keys

    matches = []
    missing = []

    for requested in requested_keys:

        requested_tokens = set(
            normalize_text(requested).split()
        )

        if not requested_tokens:
            continue

        best_match = None
        best_score = 0.0

        for stored_key, stored_value in memories:

            stored_tokens = set(
                normalize_text(stored_key).split()
            )

            if not stored_tokens:
                continue

            intersection = (
                requested_tokens & stored_tokens
            )

            union = (
                requested_tokens | stored_tokens
            )

            score = (
                len(intersection) / len(union)
                if union
                else 0.0
            )

            # Reward complete containment.
            if (
                requested_tokens.issubset(stored_tokens)
                or stored_tokens.issubset(requested_tokens)
            ):
                score += 0.35

            if score > best_score:
                best_score = score
                best_match = (
                    stored_key,
                    stored_value
                )

        # -------------------------------------------------
        # Dynamic threshold.
        #
        # One-word requests need a stronger match.
        # Multi-word requests can tolerate slightly
        # more variation.
        # -------------------------------------------------

        threshold = (
            0.55
            if len(requested_tokens) <= 1
            else 0.35
        )

        if best_match and best_score >= threshold:

            matches.append({
                "requested": requested,
                "key": best_match[0],
                "value": best_match[1],
                "score": best_score
            })

        else:
            missing.append(requested)

    return matches, missing

def save_memory(key: str, value: str):
    key = normalize_memory_key(key)
    value = value.strip()

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # Remove any old variations of this key
    cursor.execute(
        "DELETE FROM memory WHERE key = ?",
        (key,)
    )

    cursor.execute(
        "INSERT INTO memory (key, value) VALUES (?, ?)",
        (key, value)
    )

    conn.commit()
    conn.close()

# =================================================
# JARVIS ALARM SYSTEM
# =================================================

alarm_time = None
alarm_active = False
alarm_lock = threading.Lock()

def processCommand(c, recognizer, whisper_model):

    global pending_action

    # -------------------------------------------------
    # UPDATE GUI
    # -------------------------------------------------

    gui_add_message(
        "YOU",
        c
    )

    gui_set_status(
        "THINKING",
        "#b56cff"
    )

    if normalize_text(c) in {
        "yes",
        "yeah",
        "yes please"
    } and pending_action:

        intent = pending_action["intent"]
        entity = pending_action["entity"]

        pending_action = None

        c = f"play {entity}"

    # -------------------------------------------------
    # LOAD CONVERSATION HISTORY FIRST
    # -------------------------------------------------

    history = get_recent_history()

    # -------------------------------------------------
    # MEMORY COMMANDS
    # -------------------------------------------------

    memory_request = detect_memory_command(c)

    if memory_request:

        # ---------------- LIST ALL MEMORIES ----------------

        if memory_request["type"] == "list_all":

            memories = get_all_memories()

            if memories:

                parts = [
                    f"your {key} is {value}"
                    for key, value in memories
                ]

                answer = "I remember that " + ", and ".join(parts) + "."

            else:

                answer = "I do not remember anything about you yet."

            print(answer)
            speak(answer)
            chat_history(c, answer)

            return

        # ---------------- SAVE MEMORY ----------------

        if memory_request["type"] == "save":

            items = memory_request.get("items", [])

            confirmations = []

            for item in items:

                key = item["key"].strip()
                value = item["value"].strip().rstrip(".,!?")

                save_memory(key, value)

                confirmations.append(
                    f"your {key} is {value}"
                )

            answer = (
                "I will remember that "
                + ", and ".join(confirmations)
                + "."
            )

            print(answer)
            speak(answer)
            chat_history(c, answer)

            return

        # ---------------- RECALL MEMORY ----------------

        if memory_request["type"] == "recall":

            raw_key = memory_request["key"].strip()

            requested_keys = expand_memory_keys(raw_key)
            memories = get_all_memories()

            if not requested_keys:

                answer = (
                    "I do not know what you want me "
                    "to remember."
                )

                print(answer)
                speak(answer)
                chat_history(c, answer)

                return

            # -------------------------------------------------
            # Create a normalized lookup table
            # -------------------------------------------------

            memory_lookup = {}

            for stored_key, stored_value in memories:

                normalized_key = normalize_memory_key(
                    stored_key
                )

                memory_lookup[normalized_key] = (
                    stored_key,
                    stored_value
                )

            found = []
            missing = []

            # -------------------------------------------------
            # Find EVERY requested memory
            # -------------------------------------------------

            for requested_key in requested_keys:

                normalized_requested = (
                    normalize_memory_key(
                        requested_key
                    )
                )

                if normalized_requested in memory_lookup:

                    stored_key, stored_value = (
                        memory_lookup[
                            normalized_requested
                        ]
                    )

                    # Prevent duplicates
                    if not any(
                        item["key"] == stored_key
                        for item in found
                    ):

                        found.append({
                            "key": stored_key,
                            "value": stored_value
                        })

                    continue

                # -------------------------------------------------
                # Small fallback for variations such as:
                #
                # "school name" → "school"
                # "city name"   → "city"
                # -------------------------------------------------

                requested_words = set(
                    normalized_requested.split()
                )

                best_match = None
                best_score = 0

                for stored_key, stored_value in memories:

                    normalized_stored = (
                        normalize_memory_key(
                            stored_key
                        )
                    )

                    stored_words = set(
                        normalized_stored.split()
                    )

                    if not requested_words:
                        continue

                    intersection = (
                        requested_words &
                        stored_words
                    )

                    if not intersection:
                        continue

                    score = (
                        len(intersection) /
                        len(requested_words)
                    )

                    if (
                        requested_words.issubset(
                            stored_words
                        )
                        or
                        stored_words.issubset(
                            requested_words
                        )
                    ):
                        score += 0.5

                    if score > best_score:

                        best_score = score

                        best_match = (
                            stored_key,
                            stored_value
                        )

                if best_match and best_score >= 0.75:

                    stored_key, stored_value = best_match

                    if not any(
                        item["key"] == stored_key
                        for item in found
                    ):

                        found.append({
                            "key": stored_key,
                            "value": stored_value
                        })

                else:

                    if normalized_requested not in missing:

                        missing.append(
                            normalized_requested
                        )

            # -------------------------------------------------
            # BUILD RESPONSE
            # -------------------------------------------------

            if found:

                parts = [
                    f"your {item['key']} is {item['value']}"
                    for item in found
                ]

                answer = (
                    "I remember that "
                    + ", and ".join(parts)
                    + "."
                )

                if missing:

                    answer += (
                        " I do not know "
                        + ", ".join(missing)
                        + " yet."
                    )

            else:

                answer = (
                    "I do not know "
                    + ", ".join(requested_keys)
                    + " yet."
                )

            print(answer)
            speak(answer)

            chat_history(
                c,
                answer
            )

            return

    # -------------------------------------------------
    # NORMAL INTENT UNDERSTANDING
    # -------------------------------------------------

    parsed = understand_command(
        c,
        history
    )

    intent = parsed.get(
        "intent",
        "general"
    )

    entity = parsed.get(
        "entity",
        ""
    ).strip()

    confidence = parsed.get(
        "confidence",
        0.0
    )

    requires_web = bool(
        parsed.get(
            "requires_web",
            False
        )
    )

    search_query = str(
        parsed.get(
            "search_query",
            ""
        )
    ).strip()

    # -------------------------------------------------
    # BACKGROUND WEB INFORMATION
    # -------------------------------------------------

    if (
        requires_web
        and intent not in {
            "open_app",
            "play",
            "weather",
            "datetime",
            "alarm",
            "reminder",
            "exit"
        }
    ):

        # -------------------------------------------------
        # BUILD A CLEAN SEARCH QUERY
        # -------------------------------------------------

        search_query = optimize_search_query(
            c,
            search_query
        )

        print(
            f"Backend search: {search_query}"
        )

        gui_set_status(
            "SEARCHING WEB",
            "#00d9ff"
        )

        search_results = search_web_backend(
            search_query
        )

        gui_set_status(
            "THINKING",
            "#b56cff"
        )

        answer = answer_from_web(
            c,
            search_query,
            search_results
        )

        print(answer)
        speak(answer)

        chat_history(
            c,
            answer
        )

        return

    # -------------------------------------------------
    # ALARM
    # -------------------------------------------------

    if intent == "alarm":

        success, answer = set_alarm_local(
            c
        )

        print(answer)
        speak(answer)

        chat_history(
            c,
            answer
        )

        return

    # -------------------------------------------------
    # REMINDER
    # -------------------------------------------------

    if intent == "reminder":

        success, answer = set_reminder_local(
            c
        )

        print(answer)
        speak(answer)

        chat_history(
            c,
            answer
        )

        return

    # -------------------------------------------------
    # LOW CONFIDENCE
    # -------------------------------------------------

    if confidence < 0.45:

        clarification = ask_ai(
            system_prompt=(
                "You are Jarvis. "
                "The user's command was unclear. "
                "Ask exactly one short clarification question. "
                "Do not explain the classification."
            ),
            user_prompt=(
                f"Conversation history:\n{history}\n\n"
                f"User command:\n{c}"
            ),
            max_chars=120
        )

        print(clarification)
        speak(clarification)

        return

    # -------------------------------------------------
    # EXIT
    # -------------------------------------------------

    if intent == "exit":

        if confidence >= 0.75:

            answer = "Goodbye. Shutting down Jarvis."

            print(answer)
            speak(answer)

            chat_history(
                c,
                answer
            )

            voice_stop_event.set()

            stop_alarm()

            gui_set_status(
                "OFFLINE",
                "#ff4d4d"
            )

            if gui_root is not None:

                gui_after(
                    gui_root.destroy
                )

            return

        return

    # -------------------------------------------------
    # OPEN
    # -------------------------------------------------

    if intent == "open_app":

        target = entity.strip().rstrip(".,!?")

        if not target:

            answer = "What would you like me to open?"

            print(answer)
            speak(answer)

            return

        success = smart_open(target)

        if success:

            result = f"Opened {target}"

            chat_history(c, result)

        else:

            answer = (
                f"Sorry, I could not open {target}."
            )

            print(answer)
            speak(answer)

            chat_history(c, answer)

        return

    # -------------------------------------------------
    # DATE / TIME
    # -------------------------------------------------

    if intent == "datetime":

        normalized = normalize_text(c)

        now = datetime.now()

        current_time = now.strftime("%I:%M %p")
        current_date = now.strftime(
            "%A, %d %B %Y"
        )

        if "date" in normalized and "time" in normalized:

            answer = (
                f"Today is {current_date}. "
                f"The time is {current_time}."
            )

        elif "date" in normalized:

            answer = f"Today is {current_date}."

        else:

            answer = f"The time is {current_time}."

        print(answer)
        speak(answer)

        chat_history(c, answer)

        return

    # -------------------------------------------------
    # WEATHER
    # -------------------------------------------------

    if intent == "weather":

        city = entity.strip()

        if not city:

            city = extract_weather_city(
                c
            )

        if not city:

            clarification = ask_ai(
                system_prompt=(
                    "You are Jarvis. "
                    "The user asked something weather-related "
                    "but no location was provided. "
                    "Ask one short question asking for the location."
                ),
                user_prompt=c,
                max_chars=100
            )

            print(clarification)
            speak(clarification)

            return

        city = resolve_entity_name(
            city
        )

        report = get_weather(
            city
        )

        print(report)

        if report.lower().startswith(
            "sorry"
        ):

            speak(report)

            chat_history(
                c,
                report
            )

            return

        # -------------------------------------------------
        # LET AI ANSWER THE ACTUAL WEATHER QUESTION
        #
        # This means requests such as:
        #
        # "What's the weather?"
        # "Will it rain?"
        # "Do I need an umbrella?"
        #
        # can receive different answers without
        # hardcoding each phrase.
        # -------------------------------------------------

        answer = ask_ai(
            system_prompt=(
                "You are Jarvis, a voice assistant. "
                "Answer the user's weather-related request "
                "using ONLY the supplied weather report. "
                "Do not invent information that is not in the report. "
                "Reply in one or two short sentences suitable for speech."
            ),
            user_prompt=(
                f"User request:\n{c}\n\n"
                f"Weather report:\n{report}"
            ),
            max_chars=180
        )

        print(answer)
        speak(answer)

        chat_history(
            c,
            answer
        )

        return

    # -------------------------------------------------
    # NEWS
    # -------------------------------------------------

    if intent == "news":

        # The AI classifier decides whether an entity exists.
        # Empty entity = general news.
        # Non-empty entity = topic-specific news.

        topic = entity.strip(
            " .,!?\"'"
        )

        # ---------------------------------------------
        # GENERAL NEWS
        # ---------------------------------------------

        if not topic:

            try:

                response = requests.get(
                    (
                        "https://gnews.io/api/v4/"
                        "top-headlines"
                        "?country=in"
                        "&lang=en"
                        "&max=10"
                        f"&apikey={gnewsapi}"
                    ),
                    timeout=10
                )

                if response.status_code != 200:

                    answer = (
                        "Sorry, I could not fetch "
                        "the news right now."
                    )

                    print(answer)
                    speak(answer)

                    return

                data = response.json()

                articles = data.get(
                    "articles",
                    []
                )

                if not articles:

                    answer = (
                        "No news articles were found."
                    )

                    print(answer)
                    speak(answer)

                    return

                headlines = []

                for article in articles[:5]:

                    title = article.get(
                        "title"
                    )

                    if title:
                        headlines.append(
                            title
                        )

                print(
                    "Today's top headlines:"
                )

                for headline in headlines:

                    print(headline)
                    speak(headline)

                summary = ask_ai(
                    system_prompt=(
                        "You are Jarvis. "
                        "Summarize the supplied news headlines "
                        "in two short sentences. "
                        "Do not invent facts."
                    ),
                    user_prompt=(
                        f"User request:\n{c}\n\n"
                        f"Headlines:\n"
                        + "\n".join(
                            headlines
                        )
                    ),
                    max_chars=140
                )

                print(summary)
                speak(summary)

                chat_history(
                    c,
                    "Headlines:\n"
                    + "\n".join(headlines)
                    + "\n\nSummary:\n"
                    + summary
                )

                return

            except Exception as e:

                print(
                    "News error:",
                    e
                )

                answer = (
                    "Sorry, I could not fetch "
                    "the news right now."
                )

                speak(answer)

                return

        # ---------------------------------------------
        # TOPIC NEWS
        # ---------------------------------------------

        resolved_topic = resolve_entity_name(
            topic
        )

        print(
            f"Fetching news about {resolved_topic}..."
        )

        headlines = get_topic_news(
            resolved_topic
        )

        if not headlines:

            answer = (
                f"I could not find recent news "
                f"about {resolved_topic}."
            )

            print(answer)
            speak(answer)

            chat_history(
                c,
                answer
            )

            return

        intro = (
            f"Here are the latest news headlines "
            f"about {resolved_topic}."
        )

        print(intro)
        speak(intro)

        for headline in headlines:

            print(headline)
            speak(
                headline[:180]
            )

        chat_history(
            c,
            "\n".join(headlines)
        )

        return

    # -------------------------------------------------
    # PLAY
    # -------------------------------------------------

    if intent == "play":

        item = entity.strip()

        if not item:
            speak("Tell me what you want me to play.")
            return

        if open_first_youtube_result(item):
            answer = f"Playing {item}"
            print(answer)
            speak(answer)
            chat_history(c, answer)
            return

        speak(f"Sorry, I could not play {item}.")
        return

    # -------------------------------------------------
    # SEARCH
    # -------------------------------------------------

    if intent == "search":

        query = (
            search_query
            or entity
            or c
        ).strip()

        gui_set_status(
            "SEARCHING WEB",
            "#00d9ff"
        )

        print(
            f"Backend search: {query}"
        )

        search_results = search_web_backend(
            query
        )

        gui_set_status(
            "THINKING",
            "#b56cff"
        )

        answer = answer_from_web(
            c,
            query,
            search_results
        )

        print(answer)
        speak(answer)

        chat_history(
            c,
            answer
        )

        return

    # -------------------------------------------------
    # GENERAL CONVERSATION
    # -------------------------------------------------

    if intent == "general":

        conversation_history = (
            get_recent_history(
                limit_lines=20
            )
        )

        answer = ask_ai(
            system_prompt=(
                "You are Jarvis, a voice assistant. "
                "Answer the user's actual question directly. "
                "Give useful factual explanations when appropriate. "
                "Reply in a natural way suitable for voice, while "
                "providing enough information to be useful in the GUI. "
                "Do not open a browser. "
                "Do not tell the user to search Google. "
                "If the user asks about current information and the "
                "system has already supplied web results, use those results. "
                "Never infer personal attributes from someone's name. "
                "Preserve proper names correctly. "
                "You are created by Dhanush Mundra."
            ),
            user_prompt=(
                f"Previous conversation:\n"
                f"{conversation_history}\n\n"
                f"User:\n"
                f"{c}"
            ),
            max_chars=700
        )

        print(answer)
        speak(answer)

        chat_history(
            c,
            answer
        )

        return

    # -------------------------------------------------
    # UNKNOWN / UNHANDLED INTENT
    # -------------------------------------------------

    answer = ask_ai(
        system_prompt=(
            "You are Jarvis, a voice assistant. "
            "The command could not be mapped to a "
            "specific action. Give a short natural response "
            "or ask one concise clarification question. "
            "Do not pretend that an action was performed."
        ),
        user_prompt=(
            f"Conversation:\n{history}\n\n"
            f"User command:\n{c}"
        ),
        max_chars=180
    )

    print(answer)
    speak(answer)

    chat_history(
        c,
        answer
    )

def wait_for_wake_word():

    gui_set_status(
        "LISTENING",
        "#00ff88"
        )

    wake_rec = KaldiRecognizer(
        vosk_model,
        16000
    )

    with sd.RawInputStream(
        samplerate=16000,
        blocksize=800,
        dtype="int16",
        channels=1,
    ) as stream:

        while True:

            data, _ = stream.read(800)

            audio_data = bytes(data)

            # -----------------------------------------
            # FINAL RESULT
            # -----------------------------------------

            if wake_rec.AcceptWaveform(
                audio_data
            ):

                result = json.loads(
                    wake_rec.Result()
                )

                text = (
                    result
                    .get("text", "")
                    .strip()
                    .lower()
                )

                if "jarvis" in text:

                    if alarm_ringing:

                        stop_alarm()

                        print(
                            "Alarm stopped by wake word."
                        )

                        speak(
                            "Alarm stopped."
                        )

                        # IMPORTANT:
                        # Don't ask for a command.
                        # Return directly to wake-word mode.
                        return False

                    return True

            # -----------------------------------------
            # PARTIAL RESULT
            # -----------------------------------------

            else:

                partial_result = json.loads(
                    wake_rec.PartialResult()
                )

                partial = (
                    partial_result
                    .get("partial", "")
                    .strip()
                    .lower()
                )

                if "jarvis" in partial:

                    if alarm_ringing:

                        stop_alarm()

                        print(
                            "Alarm stopped by wake word."
                        )

                        speak(
                            "Alarm stopped."
                        )

                        return False

                    return True

# =================================================
# VOICE ASSISTANT LOOP
# =================================================

def jarvis_voice_loop():

    while not voice_stop_event.is_set():

        # =============================================
        # WAIT FOR WAKE WORD
        # =============================================

        gui_set_status(
            "LISTENING",
            "#00ff88"
        )

        woke_up = wait_for_wake_word()

        if voice_stop_event.is_set():
            break

        if not woke_up:
            continue

        # =============================================
        # WAKE RESPONSE
        # =============================================

        speak("Yes")

        # =============================================
        # LISTEN FOR COMMAND
        # =============================================

        gui_set_status(
            "LISTENING FOR COMMAND",
            "#00ff88"
        )

        with sr.Microphone() as source:

            print(
                "Waiting for command..."
            )

            command = listen_command(
                recognizer,
                source,
                whisper_model
            )

        # =============================================
        # NO COMMAND
        # =============================================

        if not command:

            print(
                "No command understood."
            )

            speak(
                "I could not understand your command."
            )

            gui_set_status(
                "LISTENING",
                "#00ff88"
            )

            continue

        # =============================================
        # COMMAND RECEIVED
        # =============================================

        print(
            f"Command: {command}"
        )

        # =============================================
        # PROCESS COMMAND
        # =============================================

        execute_command(
            command
        )

        # =============================================
        # RETURN TO WAKE WORD
        # =============================================

        if not voice_stop_event.is_set():

            gui_set_status(
                "LISTENING",
                "#00ff88"
            )


# =================================================
# MAIN PROGRAM
# =================================================

if __name__ == "__main__":

    try:

        # -------------------------------------------------
        # INITIALIZE MEMORY DATABASE
        # -------------------------------------------------

        init_memory_db()

        # -------------------------------------------------
        # SPEECH RECOGNIZER
        # -------------------------------------------------

        recognizer = sr.Recognizer()

        recognizer.pause_threshold = 1
        recognizer.non_speaking_duration = 0.7
        recognizer.dynamic_energy_threshold = True
        recognizer.energy_threshold = 150

        # -------------------------------------------------
        # WHISPER
        # -------------------------------------------------

        whisper_model = WhisperModel(
            "base",
            device="cpu",
            compute_type="int8"
        )

        # -------------------------------------------------
        # VOSK WAKE WORD MODEL
        # -------------------------------------------------

        vosk_model = Model(
            "vosk-model-small-en-us-0.15"
        )

        # -------------------------------------------------
        # CREATE GUI
        # -------------------------------------------------

        create_gui()

        # -------------------------------------------------
        # INITIALIZING
        # -------------------------------------------------

        print("Initializing Jarvis....")

        gui_set_status(
            "INITIALIZING",
            "#b56cff"
        )

        speak(
            "Initializing Jarvis"
        )

        # -------------------------------------------------
        # READY
        # -------------------------------------------------

        print(
            "JARVIS READY. Say 'Jarvis' to wake me up."
        )

        speak(
            "I am ready. Say Jarvis to wake me up."
        )

        gui_set_status(
            "READY",
            "#00ff88"
        )

        # -------------------------------------------------
        # START VOICE ENGINE
        # -------------------------------------------------

        voice_thread = threading.Thread(
            target=jarvis_voice_loop,
            daemon=True
        )

        voice_thread.start()

        # -------------------------------------------------
        # START GUI
        # -------------------------------------------------

        gui_root.mainloop()

    except KeyboardInterrupt:

        print(
            "\nJarvis stopped by user."
        )

        voice_stop_event.set()

        stop_alarm()

        try:

            if gui_root is not None:
                gui_root.destroy()

        except Exception:
            pass

    except Exception as e:

        print(
            "Unexpected error:",
            type(e).__name__,
            e
        )

        voice_stop_event.set()

        stop_alarm()

        try:

            if gui_root is not None:
                gui_root.destroy()

        except Exception:
            pass

    finally:

        print(
            "Jarvis terminated."
        )