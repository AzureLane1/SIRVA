# SIRVA Cloud Backend for Vercel (Edge Runtime v2.0)

Drop-in, zero-cold-start Vercel Edge backend for **SIRVA Windows (`SIRVA.exe`)** and **SIRVA Android (`SIRVA-Android.apk`)** — created by **Vivencio Michael Araneta**.

## What's Included
- **`api/proxy.ts`** — Gemini 4 AI proxy (`gemini-4-hydrogen` → `gemini-3.8-flash` → `gemini-3.5-flash-lite`) with:
  - Automatic edge failover on `404 / 429 / 500 / 502 / 503 / 504` + 60s model cooldown
  - Zero-buffering SSE streaming (`X-Accel-Buffering: no`, `no-transform`)
  - 8 MB payload limit (WAV voice audio + HD screenshots) & 60 req/min per-IP rate limiting
  - Fast `GET /health` & `HEAD /health` warmup endpoint
- **`api/sync.ts`** *(optional)* — Cloud memory & saved conversation sync backed by Vercel KV / Upstash Redis REST (zero extra npm packages).

## Deploy to Vercel in 60 Seconds
1. Go to [vercel.com/new](https://vercel.com/new) and import **`AzureLane1/SIRVA`**.
2. Set **Root Directory** to `backend/vercel` (Framework Preset: **Other**).
3. Add Environment Variables:
   - **`GEMINI_API_KEY`** *(required)* — your Google AI Studio Gemini API key
   - **`SIRVA_CLIENT_KEY`** *(optional)* — set to `tuffy-cloud-client` (or your own key) if you want to restrict access
   - **`KV_REST_API_URL`**, **`KV_REST_API_TOKEN`**, **`SIRVA_SYNC_SECRET`** *(optional)* — only if you want `/api/sync` cloud memory storage
4. Click **Deploy**!
5. Copy your live URL (e.g. `https://sirva-backend.vercel.app`) and paste it into SIRVA **⚙ Settings → Cloud Backend URL** (or set `DEFAULT_BACKEND_URL` in `sirva/config.py`).
