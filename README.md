# DrishtiVani
**AI-Assisted Multimodal Accessibility Platform for Prerecorded Educational Videos**

## Project Structure
- `backend/`: FastAPI + FFmpeg + OpenAI Whisper ASR service + automatic benchmark logging (`benchmark_logs.csv`) + WER evaluation script (`evaluate_wer.py`).
- `frontend/`: React 19 + Vite accessible video player with high-contrast live captions, font scaling, keyboard shortcuts, Web Speech TTS narration, and searchable interactive transcript.
- `dataset/`: Store your test videos (`VID001.mp4` - `VID010.mp4`) and human-verified ground-truth transcripts in `dataset/reference_transcripts/`.

## Quick Start (VS Code on Windows)
1. **Install FFmpeg** (one-time setup in PowerShell):
   ```powershell
   winget install Gyan.FFmpeg
   ```
   Restart VS Code after installing FFmpeg so the terminal picks up the updated PATH.

2. **Start Backend (Terminal 1)**:
   ```powershell
   cd backend
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   uvicorn main:app --reload --port 8000
   ```

3. **Start Frontend (Terminal 2)**:
   ```powershell
   cd frontend
   npm install
   npm run dev
   ```
