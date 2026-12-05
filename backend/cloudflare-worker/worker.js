/**
 * Sirva Cloud Backend Proxy (Cloudflare Worker)
 * Created by Vivencio Michael Araneta
 *
 * Keeps your GEMINI_API_KEY safely encrypted on Cloudflare's servers (never inside Sirva.exe!)
 * while letting anyone who downloads Sirva.exe enjoy full Gemini AI + Screen Vision out-of-the-box,
 * protected by per-IP rate limiting, model allowlist, and payload caps.
 */

const ALLOWED_MODELS = new Set([
  "gemini-4-hydrogen",
  "gemini-3.5-flash-lite",
  "gemini-3.8-flash",
]);

const MAX_BODY_BYTES = 8 * 1024 * 1024; // 8 MB (plenty for JPEG screenshots)
const RATE_LIMIT_WINDOW_MS = 60_000;    // 1 minute
const MAX_REQUESTS_PER_MINUTE = 25;     // per IP

// Lightweight in-isolate rate limiter (upgradeable to Cloudflare KV / Durable Objects)
const ipBuckets = new Map();

function checkRateLimit(ip) {
  const now = Date.now();
  const entry = ipBuckets.get(ip) || { count: 0, resetAt: now + RATE_LIMIT_WINDOW_MS };
  if (now > entry.resetAt) {
    entry.count = 0;
    entry.resetAt = now + RATE_LIMIT_WINDOW_MS;
  }
  entry.count += 1;
  ipBuckets.set(ip, entry);
  return entry.count <= MAX_REQUESTS_PER_MINUTE;
}

export default {
  async fetch(request, env) {
    // Health check endpoint
    const url = new URL(request.url);
    if (request.method === "GET" && (url.pathname === "/" || url.pathname === "/health")) {
      return Response.json({
        ok: true,
        service: "Sirva Cloud Backend",
        creator: "Vivencio Michael Araneta",
        allowed_models: [...ALLOWED_MODELS],
      });
    }

    if (request.method !== "POST") {
      return Response.json({ error: "Only POST requests are supported." }, { status: 405 });
    }

    if (!env.GEMINI_API_KEY) {
      return Response.json(
        { error: "Server GEMINI_API_KEY secret is not configured yet." },
        { status: 500 }
      );
    }

    // Per-IP rate limit
    const clientIp = request.headers.get("CF-Connecting-IP") || "unknown";
    if (!checkRateLimit(clientIp)) {
      return Response.json(
        { error: "Rate limit exceeded. Please wait a moment and try again." },
        { status: 429 }
      );
    }

    // Validate Gemini model path: /v1/models/<model>:generateContent or /v1beta/models/<model>:generateContent
    const match = url.pathname.match(/^\/v1(?:beta)?\/models\/([a-zA-Z0-9._-]+):(generateContent|streamGenerateContent)$/);
    if (!match) {
      return Response.json({ error: "Unsupported endpoint path." }, { status: 403 });
    }

    const modelName = match[1];
    if (!ALLOWED_MODELS.has(modelName)) {
      return Response.json(
        { error: `Model '${modelName}' is not enabled on this Sirva Cloud server.` },
        { status: 403 }
      );
    }

    const contentLength = Number(request.headers.get("content-length") || "0");
    if (contentLength > MAX_BODY_BYTES) {
      return Response.json({ error: "Request payload too large." }, { status: 413 });
    }

    const bodyBytes = await request.arrayBuffer();
    if (bodyBytes.byteLength > MAX_BODY_BYTES) {
      return Response.json({ error: "Request payload too large." }, { status: 413 });
    }

    // Forward cleanly to Google Gemini Developer API with the encrypted server-side key
    const upstreamUrl = `https://generativelanguage.googleapis.com${url.pathname}${url.search}`;
    const upstreamResp = await fetch(upstreamUrl, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "x-goog-api-key": env.GEMINI_API_KEY,
      },
      body: bodyBytes,
    });

    const respHeaders = new Headers(upstreamResp.headers);
    respHeaders.set("x-sirva-backend", "cloudflare-worker");
    return new Response(upstreamResp.body, {
      status: upstreamResp.status,
      headers: respHeaders,
    });
  },
};
