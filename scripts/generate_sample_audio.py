"""Generate realistic multilingual sample caller audio clips at zero cost.

Uses `gTTS` (already installed in Python 3.10) to synthesize natural spoken
MP3 clips and `ffmpeg` (if available on PATH) to convert them to 16 kHz mono
WAV files ready for VoxDesk audio-upload testing and Rooman submission.

Run with Python 3.10 (where gTTS is installed):
    python scripts/generate_sample_audio.py
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIO_DIR = ROOT / "data" / "sample_audio"
TRANSCRIPT_DIR = ROOT / "data" / "sample_transcripts"

SCENARIOS = [
    {
        "id": "call_01_booking_en",
        "lang": "en",
        "intent_expected": "appointment_booking",
        "text": (
            "Hello, my name is Rahul Sharma. I would like to book a teeth cleaning "
            "appointment for tomorrow at 10:30 AM. My callback number is 9845012345. Thank you."
        ),
    },
    {
        "id": "call_02_cancellation_en",
        "lang": "en",
        "intent_expected": "appointment_cancellation",
        "text": (
            "Hi, this is Priya Nair. I need to cancel my dental appointment "
            "APT-685915 scheduled for Wednesday. You can reach me on 9900112233."
        ),
    },
    {
        "id": "call_03_rescheduling_en",
        "lang": "en",
        "intent_expected": "appointment_rescheduling",
        "text": (
            "Hello, this is Arjun Mehta. I want to reschedule my appointment "
            "APT-442108 to Friday at 4 PM. Please let me know if that slot is open."
        ),
    },
    {
        "id": "call_04_pricing_en",
        "lang": "en",
        "intent_expected": "pricing_enquiry",
        "text": (
            "Hi, could you please tell me how much a routine dental checkup and "
            "root canal consultation cost? Also do you accept dental insurance?"
        ),
    },
    {
        "id": "call_05_emergency_en",
        "lang": "en",
        "intent_expected": "emergency",
        "text": (
            "Help! My name is Karthik. I had an accident and my tooth got knocked out "
            "with severe bleeding. Please help immediately. My number is 9741234567."
        ),
    },
    {
        "id": "call_06_callback_hi",
        "lang": "hi",
        "intent_expected": "callback_request",
        "text": (
            "नमस्ते, मेरा नाम अमित है। कृपया मुझे आज शाम को वापस कॉल करें। "
            "मेरा नंबर 9, 8, 1, 1, 2, 2, 3, 3, 4, 4 है।"
        ),
    },
    {
        "id": "call_07_booking_kn",
        "lang": "kn",
        "intent_expected": "appointment_booking",
        "text": (
            "ನಮಸ್ಕಾರ, ನನ್ನ ಹೆಸರು ಅನಿತಾ. ನನಗೆ ನಾಳೆ ಬೆಳಗ್ಗೆ 11 ಗಂಟೆಗೆ ದಂತ ತಪಾಸಣೆ "
            "ಅಪಾಯಿಂಟ್‌ಮೆಂಟ್ ಬೇಕು. ನನ್ನ ನಂಬರ್ 9, 9, 8, 8, 7, 7, 6, 6, 5, 5."
        ),
    },
]


def main() -> int:
    try:
        from gtts import gTTS  # type: ignore
    except ImportError:
        print("Error: gTTS is not installed in this Python interpreter.", file=sys.stderr)
        print("Install with `pip install gTTS` or run with the Python environment that has gTTS.", file=sys.stderr)
        return 1

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")

    manifest = []
    for sc in SCENARIOS:
        mp3_path = AUDIO_DIR / f"{sc['id']}.mp3"
        wav_path = AUDIO_DIR / f"{sc['id']}.wav"

        print(f"Generating TTS audio for {sc['id']} ({sc['lang']})...")
        tts = gTTS(text=sc["text"], lang=sc["lang"], slow=False)
        tts.save(str(mp3_path))

        out_path = mp3_path
        if ffmpeg:
            proc = subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-i", str(mp3_path),
                    "-ac", "1",
                    "-ar", "16000",
                    "-sample_fmt", "s16",
                    str(wav_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and wav_path.exists():
                mp3_path.unlink(missing_ok=True)
                out_path = wav_path
            else:
                print(f"Warning: ffmpeg conversion failed for {sc['id']}; keeping MP3.")

        manifest.append(
            {
                "id": sc["id"],
                "language": sc["lang"],
                "expected_intent": sc["intent_expected"],
                "audio_file": out_path.name,
                "reference_transcript": sc["text"],
                "generator": "gTTS" + (" + ffmpeg 16kHz mono PCM" if out_path.suffix == ".wav" else ""),
            }
        )
        print(f"  -> saved {out_path} ({out_path.stat().st_size} bytes)")

    manifest_path = TRANSCRIPT_DIR / "sample_scenarios.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved scenario manifest to {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
