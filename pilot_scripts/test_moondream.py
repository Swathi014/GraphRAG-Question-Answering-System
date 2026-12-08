r"""Check whether Moondream really receives and describes an image, outside and inside PrivGraphAI.

Run from C:\pilot with the PrivGraphAI venv active:

  python test_moondream.py "D:\Mtech2025\S3 MAIN PROJECT\Main Project\GraphRAG-Question-Answering-System\_extracted_images\figure-0.png"

Part 1 sends the image to Ollama's HTTP API directly (the command-line `ollama run` can fail to
attach images given as relative Windows paths, which looks like a vision failure but is not).
Part 2 calls PrivGraphAI's own client, exactly as the ingestion pipeline does, and prints any error.
Nothing in the project is modified.
"""
import argparse
import base64
import json
import os
import sys
import traceback
import urllib.request

PRIVGRAPH_DIR = r"D:\Mtech2025\S3 MAIN PROJECT\Main Project\GraphRAG-Question-Answering-System"
PROMPT = "Describe this figure factually in 1-3 sentences, focusing on what it shows and any labeled values."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", default="moondream")
    ap.add_argument("--project-dir", default=PRIVGRAPH_DIR)
    args = ap.parse_args()
    image = os.path.abspath(args.image)
    print("Image:", image, "| exists:", os.path.exists(image), "| bytes:", os.path.getsize(image) if os.path.exists(image) else "-")

    print("\n--- Part 1: direct call to the Ollama API (image sent as base64) ---")
    try:
        b64 = base64.b64encode(open(image, "rb").read()).decode()
        body = json.dumps({"model": args.model, "prompt": PROMPT, "images": [b64], "stream": False}).encode()
        req = urllib.request.Request("http://localhost:11434/api/generate", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as resp:
            print(json.loads(resp.read())["response"].strip() or "(empty response)")
    except Exception:
        traceback.print_exc()

    print("\n--- Part 2: PrivGraphAI's own client (what the pipeline does) ---")
    os.chdir(args.project_dir)
    sys.path.insert(0, args.project_dir)
    try:
        from privgraphai.config import DEFAULT_CONFIG
        from privgraphai.ollama_client import OllamaClient
        client = OllamaClient(DEFAULT_CONFIG.ollama_host, DEFAULT_CONFIG.request_timeout_s)
        print("vision model in config:", DEFAULT_CONFIG.vision_model)
        out = client.describe_image(image, PROMPT, DEFAULT_CONFIG.vision_model)
        print(repr(out) if not out or not out.strip() else out.strip())
    except Exception:
        traceback.print_exc()


if __name__ == "__main__":
    main()
