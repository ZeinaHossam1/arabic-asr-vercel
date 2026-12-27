"""Runs during the Vercel build: copy both models into the deployment."""
import shutil

from huggingface_hub import snapshot_download

for repo, folder in [
    ("ZeinaHossam27/arabic-asr-whisper-int8", "models/whisper"),
    ("ZeinaHossam27/arabic-asr-artst-pooled", "models/artst"),
]:
    snapshot_download(repo, local_dir=folder)
    shutil.rmtree(f"{folder}/.cache", ignore_errors=True)
    print("downloaded", repo)
