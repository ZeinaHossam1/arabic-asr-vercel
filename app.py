"""Two endpoints: /api/whisper and /api/artst. Models run here, never in the browser."""
import gc
import io
import math
import threading

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

app = FastAPI()
lock = threading.Lock()
loaded = {"name": None, "model": None}


def get_model(name):
    """Keep only one model in memory (the free plan has 2 GB)."""
    if loaded["name"] != name:
        loaded.update(name=None, model=None)
        gc.collect()
        if name == "whisper":
            from faster_whisper import WhisperModel

            model = WhisperModel("models/whisper", device="cpu", compute_type="int8")
        else:
            from transcribe import ASR

            model = ASR("models/artst")
        loaded.update(name=name, model=model)
    return loaded["model"]


def read_audio(upload):
    from faster_whisper.audio import decode_audio

    data = upload.file.read()
    if len(data) > 4_000_000:
        raise HTTPException(413, "File is larger than 4 MB.")
    try:
        wave = decode_audio(io.BytesIO(data), sampling_rate=16000)
    except Exception:
        raise HTTPException(400, "Could not read this audio file.")
    if len(wave) < 4000:
        raise HTTPException(400, "The audio is too short.")
    wave = wave[: 30 * 16000]
    wave = wave - wave.mean()
    return wave * min(0.9 / max(abs(wave).max(), 1e-6), 20.0)  # first 30 seconds


@app.get("/")
def home():
    return FileResponse("index.html")


@app.post("/api/whisper")
def whisper(audio: UploadFile = File(...)):
    wave = read_audio(audio)
    with lock:
        segments, _ = get_model("whisper").transcribe(
            wave, language="ar", task="transcribe", beam_size=5,
            without_timestamps=True, condition_on_previous_text=False,
            no_repeat_ngram_size=3,
        )
        segments = list(segments)
    text = " ".join(s.text.strip() for s in segments)
    conf = math.exp(sum(s.avg_logprob for s in segments) / len(segments)) if segments else 0
    return {"text": text, "confidence": conf, "alternatives": []}


@app.post("/api/artst")
def artst(audio: UploadFile = File(...)):
    wave = read_audio(audio)
    with lock:
        model = get_model("artst")
        chunks = [wave[i : i + 15 * 16000] for i in range(0, len(wave), 15 * 16000)]
        chunks = [c for c in chunks if len(c) >= 4000]
        hyps = model(chunks, beams=3, n_best=3)
    text = " ".join(h[0][0] for h in hyps)
    conf = sum(h[0][1] for h in hyps) / len(hyps)
    others = [h[0] for h in hyps[0][1:]] if len(hyps) == 1 else []
    return {"text": text, "confidence": conf, "alternatives": others}
