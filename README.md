# speech2text

語音轉文字工具，使用 [Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) 模型進行自動語音辨識，並將輸出轉換為繁體中文（台灣標準）。

## 功能

- 自動偵測語言
- 長音訊自動切段（每段 30 秒），避免 OOM
- 使用 OpenCC 將簡體中文轉為繁體中文（台灣用語）
- 輸出 JSON 檔案，包含逐字稿與元資料

## 環境需求

- Python 3.10+
- CUDA GPU（建議 VRAM ≥ 8 GB）
- 以下套件：

```
torch
librosa
numpy
opencc-python-reimplemented
qwen_asr
```

## 安裝

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> **注意：** `torch` 需與本機 CUDA 版本對應，建議先至 [pytorch.org](https://pytorch.org/get-started/locally/) 選擇正確版本安裝，再執行 `pip install -r requirements.txt`。

## 使用方式

1. 將音訊檔放在專案根目錄，並修改 `main.py` 中的 `AUDIO_FILE`：

```python
AUDIO_FILE = "your_audio.m4a"
```

2. 執行：

```bash
python main.py
```

3. 結果會儲存為同名的 `.json` 檔，例如 `your_audio.json`：

```json
{
  "audio_file": "your_audio.m4a",
  "language": "zh",
  "duration_sec": 120.5,
  "elapsed_sec": 30.2,
  "transcript": "逐字稿內容..."
}
```

## 參數調整

| 參數 | 預設值 | 說明 |
|------|--------|------|
| `SAMPLE_RATE` | `16000` | 音訊取樣率（Hz） |
| `CHUNK_SEC` | `30` | 每段長度（秒） |
| `gpu_memory_utilization` | `0.7` | GPU 記憶體使用比例 |
| `max_model_len` | `2048` | 模型最大 token 長度 |
| `max_new_tokens` | `1024` | 每段最大輸出 token 數 |
