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


def _wav_header(sample_rate, channels=1, bits=16):
    # Use a large unknown size so browsers can play while streaming.
    data_size = 0x7FFFFFF0
    byte_rate = sample_rate * channels * bits // 8
    block_align = channels * bits // 8
    import struct
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + data_size, b"WAVE",
        b"fmt ", 16, 1, channels, sample_rate, byte_rate, block_align, bits,
        b"data", data_size,
    )


_pending = {}
_pending_lock = threading.Lock()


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
    with _pending_lock:
        _pending[entry_id] = {
            "id": entry_id,
            "user": user,
            "text": text,
            "voice": voice,
            "created": datetime.now().isoformat(timespec="seconds"),
        }
    return jsonify({"id": entry_id})


@app.get("/api/tts/<entry_id>/stream")
def tts_stream(entry_id):
    with _pending_lock:
        job = _pending.get(entry_id)
    if not job:
        # Allow replaying an already-saved entry as a normal file.
        audio_path = AUDIO / f"{entry_id}.wav"
        if audio_path.exists():
            return send_from_directory(AUDIO, f"{entry_id}.wav", mimetype="audio/wav")
        return jsonify(error="Unknown id"), 404

    audio_path = AUDIO / f"{entry_id}.wav"

    def response_stream():
        import numpy as np
        import struct
        total_samples = 0
        with _tts_lock:
            tts = get_tts()
            sample_rate = tts.sample_rate
            yield _wav_header(sample_rate)
            with open(audio_path, "wb") as f:
                f.write(_wav_header(sample_rate))
                try:
                    for chunk in tts.stream(job["text"], voice=job["voice"]):
                        pcm = (np.clip(chunk, -1.0, 1.0) * 32767).astype("<i2").tobytes()
                        total_samples += len(pcm) // 2
                        f.write(pcm)
                        f.flush()
                        yield pcm
                finally:
                    data_bytes = total_samples * 2
                    f.seek(0)
                    byte_rate = sample_rate * 2
                    f.write(struct.pack(
                        "<4sI4sI4sIHHIIHH4sI",
                        b"RIFF", 36 + data_bytes, b"WAVE",
                        b"fmt ", 16, 1, 1, sample_rate, byte_rate, 2, 16,
                        b"data", data_bytes,
                    ))

        seconds = total_samples / sample_rate if sample_rate else 0
        entry = {
            "id": job["id"],
            "user": job["user"],
            "text": job["text"],
            "voice": job["voice"],
            "seconds": round(seconds, 2),
            "created": job["created"],
        }
        with _hist_lock:
            items = load_history()
            # Avoid duplicate if stream was retried.
            if not any(it.get("id") == entry["id"] for it in items):
                items.insert(0, entry)
                save_history(items)
        with _pending_lock:
            _pending.pop(entry_id, None)

    return app.response_class(response_stream(), headers={
        "Content-Type": "audio/wav",
        "Cache-Control": "no-store",
        "X-Accel-Buffering": "no",
    })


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
