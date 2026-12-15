"""Phonon French TTS: one page, cookie name, shared history. Local use only."""
import json
import re
import threading
import uuid
from datetime import datetime
from pathlib import Path

from flask import Flask, jsonify, make_response, request, send_from_directory

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
AUDIO = DATA / "audio"
HISTORY = DATA / "history.json"

MODEL = "hf://gradium/phonon-40m-fr"
VOICE = "Augustin"  # default
VOICES = sorted([  # French voices from the ptts catalog
    "Augustin", "Arnaud", "Baptiste", "Coralie", "Hélène", "Jules", "Lilou", "Lucien",
    "Maëlys", "Marius", "Ninon", "Noémie", "Orianne", "Solène", "Tiphaine",
])
NAME_RE = re.compile(r"^[\w .-]{1,32}$")  # \w keeps accented letters

AUDIO.mkdir(parents=True, exist_ok=True)
app = Flask(__name__, static_folder=None)
_tts = None
_tts_lock = threading.Lock()   # one model load, one synthesis at a time
_hist_lock = threading.Lock()  # history.json read-modify-write


def get_tts():
    global _tts
    if _tts is None:
        import ptts
        _tts = ptts.TTS(MODEL, quant="q8", lang="fr")
    return _tts


def clean_name(value):
    value = (value or "").strip()
    return value if NAME_RE.match(value) else None


def load_history():
    if not HISTORY.exists():
        return []
    return json.loads(HISTORY.read_text(encoding="utf-8"))


def save_history(items):
    HISTORY.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")


@app.get("/")
def index():
    return send_from_directory(BASE, "index.html")


@app.get("/api/me")
def me():
    return jsonify(username=clean_name(request.cookies.get("username")))


@app.post("/api/login")
def login():
    name = clean_name((request.get_json(silent=True) or {}).get("username"))
    if not name:
        return jsonify(error="1-32 letters, digits, space, _ . or -"), 400
    resp = make_response(jsonify(username=name))
    resp.set_cookie("username", name, max_age=60 * 60 * 24 * 365, samesite="Lax")
    return resp


@app.post("/api/logout")
def logout():
    resp = make_response(jsonify(ok=True))
    resp.delete_cookie("username")
    return resp


@app.post("/api/tts")
def tts_create():
    user = clean_name(request.cookies.get("username"))
    if not user:
        return jsonify(error="Enter a name first"), 401
    body = request.get_json(silent=True) or {}
    text = (body.get("text") or "").strip()
    if not text:
        return jsonify(error="Empty text"), 400
    voice = body.get("voice") or VOICE
    if voice not in VOICES:
        return jsonify(error="Unknown voice"), 400

    entry_id = uuid.uuid4().hex[:12]
    with _tts_lock:
        seconds = get_tts().save(str(AUDIO / f"{entry_id}.wav"), text, voice=voice)

    entry = {
        "id": entry_id,
        "user": user,
        "text": text,
        "voice": voice,
        "seconds": round(seconds, 2),
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    with _hist_lock:
        items = load_history()
        items.insert(0, entry)
        save_history(items)
    return jsonify(entry)


@app.get("/api/voices")
def voices():
    return jsonify(voices=VOICES, default=VOICE)


@app.get("/api/history")
def history():
    # Everyone who has a name can read everyone's history.
    return jsonify(load_history())


@app.delete("/api/history/<entry_id>")
def history_delete(entry_id):
    user = clean_name(request.cookies.get("username"))
    if not user:
        return jsonify(error="Enter a name first"), 401
    if not re.fullmatch(r"[a-f0-9]{12}", entry_id or ""):
        return jsonify(error="Invalid id"), 400
    with _hist_lock:
        items = load_history()
        new_items = [it for it in items if it.get("id") != entry_id]
        if len(new_items) == len(items):
            return jsonify(error="Not found"), 404
        save_history(new_items)
    audio_path = AUDIO / f"{entry_id}.wav"
    if audio_path.exists():
        audio_path.unlink()
    return jsonify(ok=True)


@app.get("/audio/<entry_id>.wav")
def audio(entry_id):
    return send_from_directory(AUDIO, f"{entry_id}.wav", mimetype="audio/wav")


if __name__ == "__main__":
    print("Loading Phonon FR model (first run downloads it)...", flush=True)
    get_tts()
    print("Ready: http://127.0.0.1:5005", flush=True)
    app.run(host="127.0.0.1", port=5005, threaded=True)
