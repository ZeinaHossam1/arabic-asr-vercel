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
    return wave 

@app.get("/")
def home():
    return FileResponse("index.html")


@app.post("/api/whisper")
def whisper(audio: UploadFile = File(...)):
    from faster_whisper.audio import pad_or_trim
    from faster_whisper.tokenizer import Tokenizer

    wave = read_audio(audio)
    with lock:
        model = get_model("whisper")
        tok = Tokenizer(model.hf_tokenizer, True, task="transcribe", language="ar")
        features = pad_or_trim(model.feature_extractor(wave))
        prompt = model.get_prompt(tok, [], without_timestamps=True)
        result = model.model.generate(
            model.encode(features), [prompt], beam_size=5, num_hypotheses=5,
            return_scores=True, max_length=224,
        )[0]
    texts = [tok.decode([t for t in ids if t < tok.eot]).strip() for ids in result.sequences_ids]
    return {"text": texts[0], "confidence": math.exp(result.scores[0]), "alternatives": texts[1:]}
    
@app.post("/api/artst")
def artst(audio: UploadFile = File(...)):
    wave = read_audio(audio)
    with lock:
        model = get_model("artst")
        chunks = [wave[i : i + 15 * 16000] for i in range(0, len(wave), 15 * 16000)]
        chunks = [c for c in chunks if len(c) >= 4000]
        hyps = model(chunks, beams=5, n_best=5)
    text = " ".join(h[0][0] for h in hyps)
    conf = sum(h[0][1] for h in hyps) / len(hyps)
    others = [h[0] for h in hyps[0][1:]] if len(hyps) == 1 else []
    return {"text": text, "confidence": conf, "alternatives": others}
