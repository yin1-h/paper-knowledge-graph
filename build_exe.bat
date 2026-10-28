@echo off
REM Builds PaperKG.exe in this folder. Run this again after changing the code.
REM Builds in a separate virtual environment so unrelated large libraries (torch, pandas, ...) are not packed in.
REM The models folder (about 2.2 GB) is not packed into the exe; it stays next to the exe and is downloaded on first use.
cd /d "%~dp0"
if not exist build\venv python -m venv build\venv
REM Install / check the dependencies every time (already installed ones are skipped);
REM llama-cpp-python comes as a prebuilt CPU wheel, no compiler needed
build\venv\Scripts\python -m pip install -q -r requirements.txt pyinstaller --prefer-binary --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
build\venv\Scripts\python -m PyInstaller --noconfirm --onefile --name PaperKG ^
  --add-data "%~dp0static;static" ^
  --collect-submodules uvicorn ^
  --collect-all llama_cpp --collect-all fastembed --collect-binaries onnxruntime ^
  --collect-all litellm --collect-all paperqa --collect-all lmi --collect-all aviary --collect-all tiktoken --collect-submodules tiktoken_ext ^
  --distpath "%~dp0." --workpath "%~dp0build\work" --specpath "%~dp0build" ^
  app.py
pause
