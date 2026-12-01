"""Download pinned WikiText-2 raw test and Yelp Polarity test slices via HF datasets-server."""
import hashlib
import json
import time
import urllib.request
from pathlib import Path

BASE = "https://datasets-server.huggingface.co/rows"


def fetch_split(dataset, config, split, total_rows, page_size=100):
    rows = []
    for offset in range(0, total_rows, page_size):
        length = min(page_size, total_rows - offset)
        url = (
            f"{BASE}?dataset={dataset}&config={config}&split={split}"
            f"&offset={offset}&length={length}"
        )
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "platos-key/1.0"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                rows.extend(item["row"] for item in payload["rows"])
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(1.5 * (attempt + 1))
    return rows


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f"wrote {path} ({len(data)} rows, sha256={digest[:16]})", flush=True)
    return digest


def main():
    wt_path = Path("data/wikitext2-raw-test.json")
    if not wt_path.exists():
        wt_rows = fetch_split("Salesforce/wikitext", "wikitext-2-raw-v1", "test", 4358)
        save_json(wt_path, wt_rows)
    else:
        print(f"cached {wt_path}", flush=True)

    yelp_path = Path("data/yelp-polarity-test-3000.json")
    if not yelp_path.exists():
        yelp_rows = fetch_split("fancyzhx/yelp_polarity", "plain_text", "test", 3000)
        save_json(yelp_path, yelp_rows)
    else:
        print(f"cached {yelp_path}", flush=True)


if __name__ == "__main__":
    main()
