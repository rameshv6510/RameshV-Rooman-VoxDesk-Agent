# VoxDesk — Intelligent Multilingual AI Receptionist & Call Management Agent

[![Tests](https://github.com/rameshv6510/RameshV-Rooman-VoxDesk-Agent/actions/workflows/tests.yml/badge.svg)](https://github.com/rameshv6510/RameshV-Rooman-VoxDesk-Agent/actions/workflows/tests.yml)

**Rooman AI Challenge · Reception (Voice) Agent (Intermediate)**

VoxDesk accepts recorded caller audio (WAV, MP3, M4A, OGG, FLAC, WebM), transcribes speech in **English, Hindi, and Kannada**, detects caller intent, extracts structured details with strict anti-hallucination guardrails, flags emergencies for human handoff, generates factual summaries and honest receptionist responses, and stores every call in **SQLite** with search, filtering, analytics, and JSON/CSV exports.

---

## 1. Problem Statement & Objectives

Small clinics lose bookings and miss urgent patient messages when phone lines are busy or unstaffed. **VoxDesk** solves this in one sentence:

> *My agent takes a caller's recorded voice message and produces a transcribed, structured, safety-checked call record persisted in SQLite with search, analytics, and exportable reports.*

**Core objectives:**
- Accept and rigorously validate caller audio files (format, size, container header, empty/corrupt checks, guaranteed temp-file cleanup).
- Transcribe speech accurately using a zero-cost stack without fabricating text on failure.
- Classify caller intent across 8 defined categories (returning `unknown` when unclear).
- Extract caller name, normalized callback phone number (including spoken digits in English, Hindi, and Kannada), date, time, service, and language without guessing missing or incomplete fields.
- Flag medical emergencies and prescription/diagnosis requests for human handoff.
- Persist structured records in SQLite (`call_records`) with parameterized queries, FastAPI REST endpoints, CLI commands, and JSON/CSV exports.

### Challenge Deliverables Checklist

| Rooman Requirement | Delivered Artifact |
|---|---|
| Audio input (file or microphone) & STT | `POST /calls/process`, `cli.py process-audio`, live mic UI at `/ui` |
| Extract intent, caller name & callback phone | `core/intent_detector.py`, `core/entity_extractor.py` |
| Structured SQLite database | `data/voxdesk.db` (`call_records`, 11 records: 8 real audio + 3 demo) |
| Retrieve, search & list stored calls | `GET /calls`, `/calls/{call_id}`, `/calls/search`, `/calls/intent/{intent}`, `/calls/handoff` |
| Sample audio clips | `data/sample_audio/` (7 WAV clips in EN/HI/KN + 1 MP3 sample) |
| Query demonstrating stored records | `scripts/show_db_records.py` (actual output in Section 9) |
| Exports & analytics | `outputs/call_records.json`, `outputs/call_records.csv`, `GET /calls/analytics` |
| Setup, tradeoffs & limitations | This `README.md` (Sections 4, 6, 11) + pinned `requirements.txt` |
| Automated tests | `tests/` — `43 passed` (CI workflow in `.github/workflows/tests.yml`) |
| Evaluation benchmark | `scripts/run_eval.py` → `outputs/eval_report.json` (`18/18` offline cases) |

---

## 2. Features

- **Audio Validation (`core/audio_processor.py`)**: Supports `.wav`, `.mp3`, `.m4a`, `.ogg`, `.flac`, `.webm` up to 25 MB; checks RIFF/WAVE headers, MP3/OGG/FLAC/M4A/WebM signatures, empty files, and always deletes temp files.
- **Zero-Cost Multilingual STT (`core/transcription.py`)**: Reuses Deepgram `nova-3` (`language=multi`) via lightweight REST API (`httpx`), plus optional offline fallback to local cached `faster-whisper-base` if `faster-whisper` is installed.
- **Safety & Emergency Guardrails (`core/safety_handler.py`)**: Detects emergencies in English, Hindi (Devanagari/Hinglish), and Kannada (script/Kanglish); refuses medical diagnoses/prescriptions; flags `human_handoff=True` without falsely claiming a staff member has been contacted.
- **Structured Intent & Entity Extraction (`core/intent_detector.py`, `core/entity_extractor.py`)**: Uses Groq free-tier LLM (`qwen/qwen3.8-27b`) in JSON mode with automatic rule-based fallback on HTTP 429/network errors. Normalizes formatted (`(984) 501-2345`, `+91 98765-43210`) and spoken digits across **English, Hindi, and Kannada**. Rejects incomplete numbers (<10 digits → `null`) and ignores clinic phone numbers unless caller ownership is explicit.
- **Honest Summaries & Responses (`core/conversation_manager.py`)**: Produces concise factual summaries and multilingual responses; never claims an appointment was booked, cancelled, or rescheduled, and filters placeholder text such as `[Insert Address]`.
- **SQLite Persistence & Analytics (`services/database.py`, `services/report_generator.py`)**: WAL-mode SQLite `call_records` table, parameterized queries, duplicate ID protection, search by name/phone/ID/summary, filter by intent or handoff status, aggregate analytics, and JSON/CSV exports.
- **FastAPI REST API & CLI (`app.py`, `api/routes.py`, `cli.py`)**: Documented OpenAPI endpoints (`/docs`) plus a PowerShell-friendly CLI.

---

## 3. Architecture Diagram

```mermaid
flowchart TD
    A["Caller Audio File (WAV/MP3/M4A/OGG/FLAC/WebM)"] --> B["Audio Validator (core/audio_processor.py)"]
    B --> C["STT Engine (Deepgram nova-3 REST / optional faster-whisper)"]
    C --> D{"Transcription OK?"}
    D -- No --> E["Honest Failure Record (status=transcription_failed, transcript='')"]
    D -- Yes --> F["Multilingual Safety Guardrails (core/safety_handler.py)"]
    F --> G["Groq LLM JSON Extraction (qwen/qwen3.8-27b) + Rule Fallback"]
    G --> H["Intent Detector & Entity Verifier (phone normalization, clinic-number guard)"]
    H --> I["Summary & Honest Multilingual Response Generator"]
    I --> J["SQLite Database (data/voxdesk.db -> call_records)"]
    E --> J
    J --> K["FastAPI REST API & CLI (list, search, filter, handoff, analytics)"]
    J --> L["Exports (outputs/call_records.json & call_records.csv)"]
```

---

## 4. Technology Stack & Component Classification

| Layer | Technology | Cost / Tier | Origin |
|---|---|---|---|
| **Language** | Python 3.10 / 3.11 | Free / Open-source | Existing env |
| **API Framework** | FastAPI + Uvicorn | Free / Open-source | Adapted from VoiceDesk |
| **STT** | Deepgram `nova-3` REST API (`language=multi`) | \$200 free signup credit | Reused config from VoiceDesk, REST adapter newly implemented |
| **Optional Offline STT** | `faster-whisper` (`base` model cached locally) | Free / Local CPU | Newly implemented hook |
| **LLM** | Groq `qwen/qwen3.8-27b` (OpenAI-compatible REST) | Free tier | Reused config from VoiceDesk, lightweight JSON client newly implemented |
| **Fallback NLP** | Deterministic multilingual rules (`en`/`hi`/`kn`) | Free / Zero latency | Newly implemented |
| **Database** | SQLite (WAL mode, parameterized SQL) | Free / Built-in | WAL pattern reused from VoiceDesk; `call_records` schema newly built |
| **Safety Guardrails** | Multilingual keyword + refusal handler | Free / Deterministic | Expanded from VoiceDesk `evals/safety_eval.py` |
| **Domain Config** | `config/clinic.yaml` (SmileCare Dental Clinic) | Static YAML | Reused directly from VoiceDesk |
| **Demo Audio** | `gTTS` + `ffmpeg` (16 kHz mono PCM WAV) | Free / Local tool | Newly generated |
| **Testing** | `pytest` + FastAPI `TestClient` + GitHub Actions CI | Free / Open-source | Newly written (43 tests) |

### Why this stack? (Zero-Cost & 8 GB RAM Reasoning)
- **Hardware constraint**: This machine has **~5.9 GB usable RAM (8 GB installed)**. Running local 7B LLMs or full PyTorch + Pipecat + WebRTC + ChromaDB would add heavy memory and setup overhead.
- **Zero-cost cloud + lightweight local glue**: Using Deepgram REST (`httpx`) + Groq free-tier JSON API keeps VoxDesk's dependency footprint tiny (`fastapi`, `uvicorn`, `pydantic-settings`, `httpx`, `pyyaml`, `python-multipart`, `python-dotenv`).
- **Offline resilience**: When Groq hits rate limits (HTTP 429) or no API keys are configured, VoxDesk transparently falls back to deterministic multilingual rule-based extraction instead of crashing or fabricating data.
- **Original VoiceDesk preserved**: The original `VoiceDesk` project remains untouched; VoxDesk lives in its own isolated, GitHub-ready folder.

---

## 5. Project Structure

```text
Rooman-VoxDesk/
├── app.py                        # FastAPI entrypoint & lifespan
├── cli.py                        # Windows PowerShell CLI helper
├── config.py                     # Typed settings & clinic.yaml loader
├── requirements.txt              # Minimal zero-bloat dependencies
├── pytest.ini                    # Pytest configuration
├── .env.example                  # Environment variable template (no secrets)
├── .gitignore                    # Ignores .env, caches, temp files, weights
├── config/
│   └── clinic.yaml               # Clinic metadata, hours, services, keywords (from VoiceDesk)
├── core/
│   ├── schemas.py                # Pydantic schemas & CallIntent enum
│   ├── audio_processor.py        # Format, size, header validation & temp cleanup
│   ├── transcription.py          # Deepgram nova-3 REST + optional faster-whisper
│   ├── safety_handler.py         # EN/HI/KN emergency & medical-refusal guardrails
│   ├── llm_client.py             # Shared Groq/OpenAI JSON HTTP client
│   ├── intent_detector.py        # LLM + rule-based 8-intent classification
│   ├── entity_extractor.py       # Name, date, time, EN/HI/KN spoken-digit phone normalization
│   └── conversation_manager.py   # Factual summaries & honest multilingual responses
├── services/
│   ├── database.py               # SQLite call_records CRUD, search, filters
│   ├── call_manager.py           # End-to-end processing orchestrator
│   └── report_generator.py       # Analytics + JSON/CSV export generators
├── .github/
│   └── workflows/tests.yml       # GitHub Actions CI (offline pytest + eval benchmark)
├── api/
│   └── routes.py                 # FastAPI REST endpoints + /ui route
├── static/
│   └── index.html                # Live mic, file upload, KPI analytics, search & filters UI
├── scripts/
│   ├── generate_sample_audio.py  # Generates 7 EN/HI/KN WAV clips via gTTS + ffmpeg
│   ├── seed_demo_data.py         # Runs sample audio + clearly labeled demo edge cases
│   ├── show_db_records.py        # Prints SQL demonstration query results
│   └── run_eval.py               # Reproducible 18-case multilingual offline benchmark
├── data/
│   ├── sample_audio/             # 7 generated WAV clips + 1 VoiceDesk MP3 sample
│   ├── sample_transcripts/       # Reference scenarios & demo edge-case JSON
│   └── voxdesk.db                # Populated SQLite database (11 records)
├── outputs/
│   ├── call_records.json         # Exported JSON records
│   ├── call_records.csv          # Exported CSV records
│   └── eval_report.json          # Offline NLP & safety benchmark report
└── tests/
    ├── test_audio.py             # Audio validation & cleanup tests
    ├── test_intent.py            # Intent & multilingual safety tests
    ├── test_extraction.py        # Name/phone/spoken-digit/guardrail tests
    ├── test_database.py          # Persistence, duplicates, search, export tests
    └── test_call_workflow.py     # API & live audio integration tests
```

---

## 6. Installation & Setup (Windows PowerShell)

```powershell
# 1. Clone and enter the repository
git clone https://github.com/rameshv6510/RameshV-Rooman-VoxDesk-Agent.git
cd RameshV-Rooman-VoxDesk-Agent

# 2. Create and activate a clean virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install pinned dependencies
pip install -r requirements.txt

# 4. Copy environment template and add your free-tier API keys
Copy-Item .env.example .env
# Edit .env and set GROQ_API_KEY and DEEPGRAM_API_KEY (never commit .env!)
```

### Environment Variables (`.env`)

| Variable | Default | Description |
|---|---|---|
| `HOST` | `127.0.0.1` | Server bind host |
| `PORT` | `8000` | Server port |
| `ENVIRONMENT` | `development` | `development` or `production` |
| `LOG_LEVEL` | `INFO` | Python logging level |
| `STT_PROVIDER` | `auto` | `auto`, `deepgram`, `faster_whisper`, or `none` |
| `LLM_PROVIDER` | `auto` | `auto`, `groq`, `openai`, or `rule_based` |
| `DEEPGRAM_API_KEY` | *(required for cloud STT)* | Free signup credits at console.deepgram.com |
| `DEEPGRAM_STT_MODEL` | `nova-3` | Multilingual STT model |
| `DEEPGRAM_STT_LANGUAGE` | `multi` | Auto-detects English, Hindi, Kannada, etc. |
| `GROQ_API_KEY` | *(required for Groq LLM)* | Free tier at console.groq.com/keys |
| `GROQ_MODEL` | `qwen/qwen3.8-27b` | OpenAI-compatible Groq model |
| `OPENAI_API_KEY` | *(optional)* | Leave blank to stay zero-cost |
| `OPENAI_MODEL` | `gpt-4o-mini` | Optional OpenAI fallback model |
| `WHISPER_MODEL_SIZE` | `base` | Local `faster-whisper` model size (optional) |
| `WHISPER_DEVICE` | `cpu` | Local `faster-whisper` device |
| `WHISPER_COMPUTE_TYPE` | `int8` | Low-RAM quantization for `faster-whisper` |
| `MAX_AUDIO_SIZE_MB` | `25` | Max accepted upload size |
| `DATABASE_PATH` | `data/voxdesk.db` | SQLite database file path |
| `CLINIC_CONFIG_PATH` | `config/clinic.yaml` | Clinic config YAML path |
| `OUTPUT_DIR` | `outputs` | Directory for JSON/CSV exports |

---

## 7. How to Run

### Start the FastAPI Server

```powershell
uvicorn app:app --reload --port 8000
```

- **Live Voice UI (microphone + file upload):** `http://127.0.0.1:8000/ui`
- **Interactive Swagger docs:** `http://127.0.0.1:8000/docs`

> The `/ui` console uses the browser's built-in microphone API (zero extra Python packages), encodes speech directly to 16 kHz mono PCM WAV, posts it to `POST /calls/process`, shows live KPI analytics cards (`/calls/analytics`), supports search (`/calls/search`), intent filtering (`/calls/intent/{intent}`), a **Handoff Only** toggle (`/calls/handoff`), and click-any-row detail inspection.

### Use the CLI

```powershell
python cli.py process-audio data\sample_audio\call_01_booking_en.wav
python cli.py process-text "Hi, I'm Rahul. Book a checkup tomorrow at 10 AM. My number is 9845012345."
python cli.py list
python cli.py search Rahul
python cli.py analytics
python cli.py export
```

### Reproduce Sample Database & SQL Dump

```powershell
# Optional: regenerate sample WAV clips (requires gTTS + ffmpeg)
python scripts\generate_sample_audio.py

# Process all sample audio clips + seed 3 demo edge cases + export JSON/CSV
python scripts\seed_demo_data.py

# Run demonstration SQL query
python scripts\show_db_records.py
```

---

## 8. API Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Health check, active providers, project info (no secrets) |
| `GET` | `/ui` | Live microphone recording & audio-upload web UI |
| `POST` | `/calls/process` | Upload audio (`multipart/form-data`), transcribe, extract, save (`201`) |
| `POST` | `/calls/process-transcript` | Process raw transcript JSON directly (`201`) |
| `GET` | `/calls` | List stored call records (`?limit=100&offset=0&include_demo=true`) |
| `GET` | `/calls/search?q=...` | Search by caller name, phone, call ID, or summary |
| `GET` | `/calls/intent/{intent}` | Filter by primary intent (`400` on invalid intent) |
| `GET` | `/calls/handoff` | List calls flagged for human handoff / emergency |
| `GET` | `/calls/analytics` | Aggregate stats (counts by intent, language, status, missing phone) |
| `GET` | `/calls/export/json` | Download all records as JSON |
| `GET` | `/calls/export/csv` | Download all records as UTF-8 CSV |
| `GET` | `/calls/{call_id}` | Retrieve a single call record (`404` if missing) |

### Example Request (`POST /calls/process`)

```powershell
curl.exe -X POST "http://127.0.0.1:8000/calls/process" -F "file=@data/sample_audio/call_01_booking_en.wav"
```

### Example Output (Actual Record `CALL-AUD-001`)

```json
{
  "call_id": "CALL-AUD-001",
  "caller_name": "Rahul Sharma",
  "phone_number": "9845012345",
  "intent": "appointment_booking",
  "language": "en",
  "transcript": "Hello. My name is Rahul Sharma. I would like to book a teeth cleaning appointment for tomorrow at 10:30AM. My callback number is (984) 501-2345. Thank you.",
  "summary": "Rahul Sharma wants to book an appointment (teeth cleaning) for tomorrow at 10:30AM. Callback number: 9845012345.",
  "requested_date": "tomorrow",
  "requested_time": "10:30AM",
  "status": "recorded",
  "human_handoff": false,
  "is_emergency": false,
  "confidence": 0.98,
  "response_text": "Thank you, Rahul Sharma. I have recorded your appointment request for tomorrow at 10:30AM with callback number 9845012345. This slot is not yet confirmed in the calendar; our reception team will follow up to confirm availability.",
  "audio_filename": "call_01_booking_en.wav",
  "source_type": "audio_upload",
  "is_demo": false,
  "stt_provider": "deepgram",
  "llm_provider": "groq:qwen/qwen3.8-27b"
}
```

---

## 9. SQLite Schema & SQL Demonstration

```sql
CREATE TABLE IF NOT EXISTS call_records (
    call_id         TEXT PRIMARY KEY,
    caller_name     TEXT,
    phone_number    TEXT,
    intent          TEXT NOT NULL DEFAULT 'unknown',
    language        TEXT,
    transcript      TEXT NOT NULL DEFAULT '',
    summary         TEXT NOT NULL DEFAULT '',
    requested_date  TEXT,
    requested_time  TEXT,
    status          TEXT NOT NULL DEFAULT 'recorded',
    human_handoff   INTEGER NOT NULL DEFAULT 0,
    is_emergency    INTEGER NOT NULL DEFAULT 0,
    confidence      REAL,
    response_text   TEXT NOT NULL DEFAULT '',
    audio_filename  TEXT,
    source_type     TEXT NOT NULL DEFAULT 'audio_upload',
    is_demo         INTEGER NOT NULL DEFAULT 0,
    stt_provider    TEXT,
    llm_provider    TEXT,
    notes           TEXT,
    created_at      TEXT NOT NULL
);
```

### Actual Query Output (`python scripts/show_db_records.py`)

```text
SQL> SELECT call_id, caller_name, phone_number, intent, language, status, human_handoff, is_demo, created_at FROM call_records ORDER BY call_id;

call_id        | caller_name    | phone_number   | intent                   | lang           | status                   | handoff        | demo
-------------------------------------------------------------------------------------------------------------------------------------------------
CALL-AUD-001   | Rahul Sharma   | 9845012345     | appointment_booking      | en             | recorded                 | 0              | 0
CALL-AUD-002   | Priyanaya      | 9900112233     | appointment_cancellation | en             | recorded                 | 0              | 0
CALL-AUD-003   | Arjun Mehta    | NULL           | appointment_rescheduling | en             | recorded                 | 0              | 0
CALL-AUD-004   | NULL           | NULL           | pricing_enquiry          | en             | recorded                 | 0              | 0
CALL-AUD-005   | Kartik         | 9741234567     | emergency                | en             | escalated_human_handoff  | 1              | 0
CALL-AUD-006   | अमित           | 9811223344     | callback_request         | hi             | callback_pending         | 0              | 0
CALL-AUD-007   | ಅನಿತಾ          | 9988776655     | appointment_booking      | kn             | recorded                 | 0              | 0
CALL-AUD-008   | NULL           | NULL           | unknown                  | en             | needs_clarification      | 0              | 0
DEMO-001       | NULL           | NULL           | appointment_booking      | en             | recorded                 | 0              | 1
DEMO-002       | NULL           | NULL           | general_enquiry          | en             | handoff_required         | 1              | 1
DEMO-003       | NULL           | NULL           | general_enquiry          | en             | recorded                 | 0              | 1

Total rows returned: 11
```

*Real audio calls (`is_demo = 0`, 8 rows) are clearly distinguished from seeded transcript edge cases (`is_demo = 1`, 3 rows).*

---

## 10. Testing & Verification Results

```powershell
pytest -v tests/
```

Actual verified result (Python 3.11.6, live Deepgram + Groq integration test enabled):

```text
43 passed in 15.40s
```

*Without API keys configured, `test_real_sample_audio_transcription` cleanly skips and the remaining 42 unit/API/DB tests run offline.*

Covered scenarios:
- Audio validation (valid WAV, empty 0-byte file, unsupported extension, corrupt WAV/MP3 headers, oversized upload, missing disk file, temp-file cleanup on success & exception)
- Intent detection (booking, cancellation, rescheduling, general enquiry, pricing enquiry, callback request, emergency in EN/HI/KN, unclear audio → `unknown`)
- Medical diagnosis/prescription refusal guardrail
- Entity extraction (name + phone present, name missing, phone missing, incomplete phone → `null`, spoken digits incl. `"double"`, Hindi Devanagari & Kannada script spoken digits, parenthesized `(984) 501-2345` format, clinic phone guard with explicit caller-ownership override, LLM placeholder rejection)
- SQLite persistence across re-init, duplicate `call_id` protection, search + parameterized SQL safety, intent/handoff filtering, analytics, JSON & CSV exports
- FastAPI end-to-end workflow (`GET /`, `400` on invalid/empty audio, `201` on audio upload, `404` on unknown ID, emergency handoff endpoint, honest STT failure handling, live audio test)

---

### Offline Evaluation Benchmark (`python scripts/run_eval.py`)

Evaluates the deterministic multilingual pipeline across **18 labeled cases** (English, Hindi Devanagari, Kannada script, spoken digits, incomplete/clinic-owned phone guards, emergencies, medical refusals, and unclear audio) with zero API calls:

| Metric | Score |
|---|---|
| All-checks passed | **18 / 18** |
| Intent accuracy | **100.0%** *(improved from 88.9% after benchmark caught a booking vs. `callback` priority tie-break bug)* |
| Language detection accuracy | **100.0%** |
| Phone extraction accuracy (incl. negative guards) | **100.0%** |
| Emergency recall (`FP = 0`) | **100.0%** |
| Medical refusal recall (`FP = 0`) | **100.0%** |

Full machine-readable report: `outputs/eval_report.json` (also runs automatically in GitHub Actions CI).

*Note: This benchmark measures the deterministic offline layer — real-world STT accuracy on noisy or short multilingual audio is still subject to the limitations documented in Section 11.*

## 11. Design Decisions, Tradeoffs & Honest Limitations

1. **Pre-recorded audio REST pipeline vs. live WebRTC**: The Rooman Reception Agent challenge explicitly evaluates audio-file ingestion, structured extraction, SQLite storage, and retrieval. Replacing Pipecat's live WebRTC stack with Deepgram REST (`httpx`) keeps the submission lightweight, deterministic, and easy for reviewers to run.
2. **Deepgram `nova-3` + Groq `qwen/qwen3.8-27b` vs. local-only models**: On 5.9 GB usable RAM, Deepgram + Groq gives fast multilingual accuracy at zero budget (free signup credits / free tier). Local `faster-whisper-base` weights are already cached on disk and supported as an optional backend when `faster-whisper` is installed.
3. **Observed real-world limitations (tested honestly)**:
   - **Short Kannada MP3 (`CALL-AUD-008`, `voice_desk_kn_sample.mp3`)**: With `language=multi` auto-detection, Deepgram misheard a 5.5s Kannada clip as garbled English. VoxDesk honestly classified it as `unknown` / `needs_clarification` instead of fabricating details.
   - **Synthetic TTS pronunciation**: `gTTS` pronounced `"Priya Nair"` slightly merged (`"Priyanaya"` in `CALL-AUD-002`).
   - **Groq free-tier rate limits**: Under rapid batch processing, Groq occasionally returns HTTP 429 (observed during `DEMO-003` seeding). VoxDesk catches this cleanly and falls back to deterministic rules while still returning accurate clinic details and enforcing safety guardrails.
   - **No live booking mutation or real SMS/phone dispatch**: By design, VoxDesk logs requests and emergency flags without falsely claiming a slot was booked or a human was contacted.
   - **Relative dates**: Phrases like `"tomorrow"` or `"Friday"` are preserved verbatim rather than guessed into absolute calendar dates without a caller timezone confirmation.

---

## 12. Future Improvements

- Add optional absolute date resolution using call timestamp + clinic timezone (`Asia/Kolkata`).
- Connect VoxDesk to VoiceDesk's existing `app/tools/appointment_tools.py` + `app/rag/vector_store.py` behind explicit confirmation steps.
- Add retry-with-backoff for Groq HTTP 429 bursts.
- Expand push-to-talk live capture (`/ui`) to full-duplex two-way streaming with TTS playback and optional email/webhook escalation alerts for `human_handoff=1` calls.
- Install/bundle optional offline `faster-whisper` mode for air-gapped environments.

---

## 13. Security & Privacy Notes

- No API keys are hardcoded or committed; `.env` is excluded via `.gitignore`.
- All SQL queries use parameterized placeholders (`?`) to prevent SQL injection.
- Uploaded filenames are sanitized (`Path(filename).name`) and stored in isolated temp files that are always deleted in `finally` blocks.
- Logs avoid printing API keys or unnecessary sensitive caller content.
