# Egypt WhatsApp AI Agent

Multi-tenant WhatsApp receptionist and booking agent powered by FastAPI, Gemini (`google-genai`), ChromaDB RAG, Google Calendar, and Google Sheets.

## 1. Local Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Fill in `.env` with your `GEMINI_API_KEY`, Meta credentials (`META_ACCESS_TOKEN`, `META_VERIFY_TOKEN`, `META_APP_SECRET`), and `GOOGLE_SERVICE_ACCOUNT_FILE` (for example `./secrets/service-account.json`).

Ingest the demo client's knowledge base into ChromaDB:

```powershell
python scripts/ingest_client.py --client demo_clinic
```

Start the server (single worker process so in-memory per-customer and per-calendar locks remain effective):

```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## 2. Meta Webhook Configuration

1. Expose your local server (e.g. via `ngrok http 8000` or your production HTTPS domain).
2. In **Meta App Dashboard → WhatsApp → Configuration**:
   - **Callback URL**: `https://<your-domain>/webhook`
   - **Verify Token**: must match `META_VERIFY_TOKEN` in `.env`
3. Subscribe to the `messages` webhook field.
4. Set `META_APP_SECRET` in `.env` (required; `POST /webhook` fails closed without a valid `X-Hub-Signature-256`).

## 3. New-Client Onboarding Checklist

1. Create `clients/<slug>/config.json` with:
   - `phone_number_id` and `access_token_env` (name of the env var holding that client's Meta token)
   - `branches` (each with `calendar_id` and `working_hours`) and `services` (each with `duration_minutes`)
   - `sheet_id`, `sheet_tab`, `staff_whatsapp`, `business_phone`, `timezone`
   - `escalation_template_name` and `escalation_template_lang` (approved in Meta Business Manager)
   - `unsupported_audio_reply`
2. Share the client's Google Calendar(s) (**Make changes to events**) and Google Sheet (**Editor**) with the service account `client_email`.
3. Add `clients/<slug>/prompt.md` and `clients/<slug>/knowledge/*.md`.
4. Run `python scripts/ingest_client.py --client <slug>`.

## 4. Deployment

- Run a **single** Uvicorn worker (`uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1`) behind a reverse proxy (Nginx / Caddy / Cloud Load Balancer) with HTTPS.
- Persist `./data/` (`state.db` and `chroma/`) on durable storage.
