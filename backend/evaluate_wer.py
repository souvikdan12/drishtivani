"""
DrishtiVani Word Error Rate (WER) Evaluation Script
Computes normalized WER = (S + D + I) / N * 100% between human-verified reference
transcripts and DrishtiVani generated transcripts for Section 8.4 of the research paper.

Usage:
    python evaluate_wer.py --ref ../dataset/reference_transcripts/VID001.txt --hyp outputs/DV_XXXX_drishtivani.txt
"""
import argparse
import re
from pathlib import Path
from jiwer import process_words


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main():
    parser = argparse.ArgumentParser(description="Compute WER for DrishtiVani transcripts")
    parser.add_argument("--ref", required=True, help="Path to ground-truth reference .txt")
    parser.add_argument("--hyp", required=True, help="Path to generated DrishtiVani .txt")
    args = parser.parse_args()

    ref_path = Path(args.ref)
    hyp_path = Path(args.hyp)

    if not ref_path.exists():
        print(f"Error: Reference transcript file not found at: {ref_path}")
        return

    if not hyp_path.exists():
        print(f"Error: Generated transcript file not found at: {hyp_path}")
        return

    ref_raw = ref_path.read_text(encoding="utf-8")
    hyp_raw = hyp_path.read_text(encoding="utf-8")

    ref_norm = normalize_text(ref_raw)
    hyp_norm = normalize_text(hyp_raw)

    out = process_words(ref_norm, hyp_norm)
    wer_percent = round(out.wer * 100, 2)
    total_ref_words = out.hits + out.substitutions + out.deletions

    print("=== DrishtiVani Transcription Accuracy Report ===")
    print(f"Reference Words (N) : {total_ref_words}")
    print(f"Substitutions (S)   : {out.substitutions}")
    print(f"Deletions (D)       : {out.deletions}")
    print(f"Insertions (I)      : {out.insertions}")
    print(f"Word Error Rate     : {wer_percent}%")


if __name__ == "__main__":
    main()
