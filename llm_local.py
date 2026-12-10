"""Local answering model: Qwen2.5-3B-Instruct (GGUF, 4-bit), run on the CPU with llama.cpp.

No GPU, no cost, data stays on this computer. Downloaded automatically on first use (about 2 GB) into the
models folder. For the 7B model (more accurate, 2-3x slower) put LOCAL_MODEL=7b in .env.
"""
import os
import threading
from pathlib import Path

MODELS = {
    "3b": ("Qwen/Qwen2.5-3B-Instruct-GGUF", "qwen2.5-3b-instruct-q4_k_m.gguf"),
    "7b": ("Qwen/Qwen2.5-7B-Instruct-GGUF", "qwen2.5-7b-instruct-q4_k_m.gguf"),
}
N_CTX = 6144  # enough for the retrieved passages + the answer; larger needs more memory
_llm = None
_load_lock = threading.Lock()
_run_lock = threading.Lock()  # the CPU runs one question at a time
status = {"text": ""}


def _choice():
    return os.environ.get("LOCAL_MODEL", "3b").lower()


def model_path() -> Path:
    repo, filename = MODELS[_choice()]
    return Path("models") / f"qwen2.5-{_choice()}" / filename


def model_id() -> str:
    """The exact local model, for provenance: "local/" + the GGUF file (e.g. local/qwen2.5-3b-instruct-q4_k_m.gguf)."""
    return "local/" + model_path().name


def available() -> bool:
    return model_path().exists()


def load():
    global _llm
    with _load_lock:
        if _llm is None:
            from llama_cpp import Llama
            path = model_path()
            if not path.exists():
                from huggingface_hub import hf_hub_download
                repo, filename = MODELS[_choice()]
                status["text"] = "First use: downloading the local model (about 2 GB, only once)..."
                hf_hub_download(repo, filename, local_dir=str(path.parent))
            status["text"] = "Loading the local model..."
            cores = max(1, (os.cpu_count() or 4) // 2)  # physical cores are usually half the logical ones; fastest
            _llm = Llama(model_path=str(path), n_ctx=N_CTX, n_threads=cores, verbose=False)
            status["text"] = ""
    return _llm


def chat(messages: list, max_tokens=700, temperature=0.2, on_token=None) -> str:
    """Generate an answer. on_token(text) is called for every piece of generated text (live display)."""
    llm = load()
    with _run_lock:
        out = []
        for part in llm.create_chat_completion(messages=messages, max_tokens=max_tokens,
                                               temperature=temperature, stream=True):
            piece = part["choices"][0]["delta"].get("content") or ""
            if piece:
                out.append(piece)
                if on_token:
                    on_token(piece)
    return "".join(out)
