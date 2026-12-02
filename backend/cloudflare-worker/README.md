# Tuffy Cloud Backend (Free Cloudflare Worker)

Want **everyone** who downloads `Tuffy.exe` to get full Gemini 4 AI + Screen Vision out-of-the-box — **without entering an API key** (just like Bixby & Siri) and **without leaking your private key**?

Deploy this tiny Cloudflare Worker in 2 minutes (free Cloudflare plan gives **100,000 requests/day**):

### 1. Deploy the Worker
```powershell
cd backend/cloudflare-worker
npx wrangler login
npx wrangler deploy
```
Copy the Worker URL printed at the end, e.g.:
`https://tuffy-cloud-backend.<your-subdomain>.workers.dev`

### 2. Store Your Gemini API Key Securely on Cloudflare
```powershell
npx wrangler secret put GEMINI_API_KEY
```
Paste your `AQ.` / `AIza` Gemini API key when prompted — Cloudflare encrypts it on the server so it is **never** inside `Tuffy.exe`.

### 3. Connect `Tuffy.exe` to Your Worker
- **For yourself / testing**: Paste your Worker URL into Tuffy **⚙ Settings → Tuffy Cloud Backend URL** and leave API Key blank!
- **For EVERY user who downloads `Tuffy.exe`**: Set `DEFAULT_BACKEND_URL = "https://tuffy-cloud-backend.<your-subdomain>.workers.dev"` in `tuffy/config.py`, push to GitHub, and GitHub Actions will automatically build a zero-setup `Tuffy.exe` where every user gets full Gemini AI out-of-the-box!
