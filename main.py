import argparse
import json
import sys
import time
import numpy as np
import torch
import librosa
import opencc
from pathlib import Path
from qwen_asr import Qwen3ASRModel

SAMPLE_RATE = 16000
CHUNK_SEC = 30


def parse_args():
    parser = argparse.ArgumentParser(description="Speech-to-text using Qwen3-ASR")
    parser.add_argument("audio", help="音訊檔路徑（支援 m4a、mp3、wav 等格式）")
    parser.add_argument("--language", "-l", default=None, help="指定語言（如 zh、en），預設自動偵測")
    parser.add_argument("--output", "-o", default=None, help="輸出 JSON 路徑，預設與音訊檔同名")
    parser.add_argument("--chunk", "-c", type=int, default=CHUNK_SEC, help=f"每段長度（秒），預設 {CHUNK_SEC}")
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()

    audio_path = Path(args.audio)
    if not audio_path.exists():
        print(f"Error: 找不到檔案 {audio_path}")
        sys.exit(1)

    out_path = Path(args.output) if args.output else audio_path.with_suffix(".json")

    model = Qwen3ASRModel.LLM(
        model="Qwen/Qwen3-ASR-0.6B",
        gpu_memory_utilization=0.7,
        max_model_len=2048,
        max_inference_batch_size=1,
        max_new_tokens=1024,
    )

    t_start = time.perf_counter()

    print(f"Loading {audio_path} ...")
    audio, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
    peak = float(np.max(np.abs(audio)))
    if peak > 0:
        audio = np.clip(audio / peak, -1.0, 1.0).astype(np.float32)

    chunk_samples = args.chunk * SAMPLE_RATE
    chunks = [audio[i : i + chunk_samples] for i in range(0, len(audio), chunk_samples)]
    total_sec = len(audio) / SAMPLE_RATE
    print(f"Audio: {total_sec:.1f}s → {len(chunks)} chunk(s) of {args.chunk}s")

    full_text = []
    detected_lang = ""

    for i, chunk in enumerate(chunks):
        t_chunk = time.perf_counter()
        print(f"Transcribing chunk {i + 1}/{len(chunks)} ...")
        results = model.transcribe(audio=(chunk, SAMPLE_RATE), language=args.language)
        print(f"  chunk {i + 1} done in {time.perf_counter() - t_chunk:.1f}s")
        r = results[0]
        if r.language and not detected_lang:
            detected_lang = r.language
        if r.text:
            full_text.append(r.text)

    elapsed = time.perf_counter() - t_start
    transcript = "".join(full_text)

    converter = opencc.OpenCC("s2twp")
    transcript_tw = converter.convert(transcript)

    print(f"\n[Language] {detected_lang or 'unknown'}")
    print(f"[Time] {elapsed:.1f}s total ({total_sec / elapsed:.2f}x realtime)")

    payload = {
        "audio_file": str(audio_path),
        "language": detected_lang or "unknown",
        "duration_sec": round(total_sec, 2),
        "elapsed_sec": round(elapsed, 2),
        "transcript": transcript_tw,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved to {out_path}")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    sys.exit(0)
