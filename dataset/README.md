# Evaluation Dataset Register

Place your 10 test educational videos here (`VID001.mp4` through `VID010.mp4`) and their corresponding human-verified ground-truth transcripts in `reference_transcripts/VID001.txt`, etc.

### Directory Structure
```
dataset/
├── VID001.mp4 ... VID010.mp4
└── reference_transcripts/
    └── VID001.txt ... VID010.txt
```

### Running WER Evaluation
From the `backend/` directory:
```powershell
python evaluate_wer.py --ref ../dataset/reference_transcripts/VID001.txt --hyp outputs/DV_<JOBID>_drishtivani_en.txt
```