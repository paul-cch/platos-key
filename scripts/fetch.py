"""Download the exact public checkpoints and the ROME dataset."""
import argparse
import json
import subprocess
from pathlib import Path

SOURCES = {
    "qwen15": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
    "granite2": ("ibm-granite/granite-3.1-2b-base", "bcf4e33e7debde263041db41869f9cdbeaae3f01"),
    "sentiment": ("distilbert/distilbert-base-uncased-finetuned-sst-2-english", "714eb0fa89d2f80546fda750413ed43d93601a13"),
}


def download(url, path):
    if path.exists():
        return
    part = path.with_suffix(path.suffix + ".part")
    subprocess.run(["curl", "-fLsS", "--retry", "3", "-C", "-", url, "-o", str(part)], check=True)
    part.rename(path)


def fetch(short):
    path = Path("models", short)
    path.mkdir(parents=True, exist_ok=True)
    repo, revision = SOURCES[short]
    api = f"https://huggingface.co/api/models/{repo}/revision/{revision}"
    info = json.loads(subprocess.check_output(["curl", "-fLsS", api]))
    for item in info["siblings"]:
        file = item["rfilename"]
        if "/" in file or not file.endswith((".json", ".txt", ".safetensors")):
            continue
        print(short, file, flush=True)
        download(f"https://huggingface.co/{repo}/resolve/{revision}/{file}", path / file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=SOURCES)
    for name in parser.parse_args().models:
        fetch(name)
