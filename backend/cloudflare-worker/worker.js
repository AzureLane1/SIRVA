/**
 * Sirva Cloud Backend Proxy v2.0 (Cloudflare Worker — Siri-Speed Edge Optimized)
 * Created by Vivencio Michael Araneta
 *
 * Production optimizations for scaling SIRVA across Windows & Android:
 * - Zero-buffering SSE streaming passthrough (`X-Accel-Buffering: no`, `no-transform`)
 * - Edge-level automatic 503/504/429 model failover (`gemini-4-hydrogen` -> `gemini-3.8-flash` -> `gemini-3.5-flash-lite`)
 *   with isolate-level 60s model cooldown so retries happen inside Cloudflare's backbone (<25ms)
 *   instead of paying a cross-ocean round-trip from the user's PC!
 * - Explicit AbortController upstream timeouts (12s standard / 28s streaming)
 * - Memory-safe per-IP rate limiting (60 req/min + periodic bucket pruning)
 * - Fast `GET/HEAD /health` warmup endpoint & CORS preflight support
 */

const ALLOWED_MODELS = new Set([
  "gemini-4-hydrogen",
  "gemini-3.8-flash",
  "gemini-3.5-flash-lite",
]);

const MODEL_FAILOVER_CHAIN = [
  "gemini-4-hydrogen",
  "gemini-3.8-flash",
  "gemini-3.5-flash-lite",
];

const MAX_BODY_BYTES = 8 * 1024 * 1024; // 8 MB (supports audio WAV + HD screenshots)
const RATE_LIMIT_WINDOW_MS = 60_000;    // 1 minute
const MAX_REQUESTS_PER_MINUTE = 60;     // supports rapid multi-turn voice + STT + tools
const MAX_TRACKED_IPS = 10_000;
const MODEL_COOLDOWN_MS = 60_000;
const UPSTREAM_TIMEOUT_MS = 12_000;
const UPSTREAM_STREAM_TIMEOUT_MS = 28_000;

const ipBuckets = new Map();
const modelCooldownUntil = new Map();
let lastBucketPrune = 0;

function corsHeaders() {
  return {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, HEAD, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, x-goog-api-key",
  };
}

function checkRateLimit(ip) {
  const now = Date.now();
  if (ipBuckets.size > MAX_TRACKED_IPS || now - lastBucketPrune > RATE_LIMIT_WINDOW_MS) {
    lastBucketPrune = now;
    for (const [k, v] of ipBuckets.entries()) {
      if (now > v.resetAt) ipBuckets.delete(k);
    }
  }
  const entry = ipBuckets.get(ip) || { count: 0, resetAt: now + RATE_LIMIT_WINDOW_MS };
  if (now > entry.resetAt) {
    entry.count = 0;
    entry.resetAt = now + RATE_LIMIT_WINDOW_MS;
  }
  entry.count += 1;
  ipBuckets.set(ip, entry);
  return {
    allowed: entry.count <= MAX_REQUESTS_PER_MINUTE,
    remaining: Math.max(0, MAX_REQUESTS_PER_MINUTE - entry.count),
  };
}

function buildModelCandidates(requestedModel) {
  const now = Date.now();
  const ordered = [requestedModel, ...MODEL_FAILOVER_CHAIN.filter((m) => m !== requestedModel)];
  const healthy = ordered.filter((m) => now >= (modelCooldownUntil.get(m) || 0));
  const cooled = ordered.filter((m) => !healthy.includes(m));
  return [...healthy, ...cooled];
}

function isTransientStatus(status) {
  return status === 404 || status === 429 || status === 500 || status === 502 || status === 503 || status === 504;
}

async function fetchGeminiWithTimeout(upstreamUrl, apiKey, bodyBytes, timeoutMs) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort("upstream_timeout"), timeoutMs);
  try {
    return await fetch(upstreamUrl, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "x-goog-api-key": apiKey,
      },
      body: bodyBytes,
      signal: controller.signal,
    });
  } finally {
    clearTimeout(timer);
  }
}

export default {
  async fetch(request, env) {
    const startedAt = Date.now();
    const url = new URL(request.url);

    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: corsHeaders() });
    }

    // Fast warmup & health check endpoint (keeps TLS/HTTP2 & Worker isolate warm!)
    if ((request.method === "GET" || request.method === "HEAD") && (url.pathname === "/" || url.pathname === "/health")) {
      const now = Date.now();
      const healthyModels = MODEL_FAILOVER_CHAIN.filter((m) => now >= (modelCooldownUntil.get(m) || 0));
      const headers = {
        ...corsHeaders(),
        "Cache-Control": "no-store",
        "x-sirva-backend": "cloudflare-worker-v2",
      };
      if (request.method === "HEAD") {
        return new Response(null, { status: 200, headers });
      }
      return Response.json(
        {
          ok: true,
          version: "2.0",
          service: "Sirva Cloud Backend",
          creator: "Vivencio Michael Araneta",
          allowed_models: [...ALLOWED_MODELS],
          healthy_models: healthyModels,
        },
        { headers }
      );
    }

    if (request.method !== "POST") {
      return Response.json({ error: "Only POST requests are supported." }, { status: 405, headers: corsHeaders() });
    }

    if (!env.GEMINI_API_KEY) {
      return Response.json(
        { error: "Server GEMINI_API_KEY secret is not configured yet." },
        { status: 500, headers: corsHeaders() }
      );
    }

    const clientIp = request.headers.get("CF-Connecting-IP") || "unknown";
    const rl = checkRateLimit(clientIp);
    if (!rl.allowed) {
      return Response.json(
        { error: "Rate limit exceeded. Please wait a moment and try again." },
        { status: 429, headers: { ...corsHeaders(), "Retry-After": "15" } }
      );
    }

    // Validate Gemini model path: /v1/models/<model>:generateContent or /v1beta/models/<model>:streamGenerateContent
    const match = url.pathname.match(/^(\/v1(?:beta)?\/models\/)([a-zA-Z0-9._-]+):(generateContent|streamGenerateContent)$/);
    if (!match) {
      return Response.json({ error: "Unsupported endpoint path." }, { status: 403, headers: corsHeaders() });
    }

    const apiPrefix = match[1];
    const requestedModel = match[2];
    const action = match[3];
    const isStream = action === "streamGenerateContent";

    if (!ALLOWED_MODELS.has(requestedModel)) {
      return Response.json(
        { error: `Model '${requestedModel}' is not enabled on this Sirva Cloud server.` },
        { status: 403, headers: corsHeaders() }
      );
    }

    const contentLength = Number(request.headers.get("content-length") || "0");
    if (contentLength > MAX_BODY_BYTES) {
      return Response.json({ error: "Request payload too large." }, { status: 413, headers: corsHeaders() });
    }

    const bodyBytes = await request.arrayBuffer();
    if (bodyBytes.byteLength > MAX_BODY_BYTES) {
      return Response.json({ error: "Request payload too large." }, { status: 413, headers: corsHeaders() });
    }

    // Edge-level automatic failover across healthy models inside Cloudflare's backbone
    const candidates = buildModelCandidates(requestedModel);
    const timeoutMs = isStream ? UPSTREAM_STREAM_TIMEOUT_MS : UPSTREAM_TIMEOUT_MS;
    let lastResp = null;

    for (let i = 0; i < candidates.length; i++) {
      const modelId = candidates[i];
      const upstreamUrl = `https://generativelanguage.googleapis.com${apiPrefix}${modelId}:${action}${url.search}`;
      try {
        const upstreamResp = await fetchGeminiWithTimeout(upstreamUrl, env.GEMINI_API_KEY, bodyBytes, timeoutMs);
        if (upstreamResp.ok) {
          const respHeaders = new Headers(upstreamResp.headers);
          respHeaders.set("x-sirva-backend", "cloudflare-worker-v2");
          respHeaders.set("x-sirva-model-used", modelId);
          respHeaders.set("x-sirva-edge-ms", String(Date.now() - startedAt));
          respHeaders.set("x-ratelimit-remaining", String(rl.remaining));
          for (const [k, v] of Object.entries(corsHeaders())) respHeaders.set(k, v);
          if (isStream) {
            // Guarantee zero edge buffering so every streamed token reaches SIRVA.exe instantly!
            respHeaders.set("Cache-Control", "no-cache, no-transform");
            respHeaders.set("X-Accel-Buffering", "no");
          }
          return new Response(upstreamResp.body, {
            status: upstreamResp.status,
            headers: respHeaders,
          });
        }

        lastResp = upstreamResp;
        if (isTransientStatus(upstreamResp.status) && i + 1 < candidates.length) {
          modelCooldownUntil.set(modelId, Date.now() + MODEL_COOLDOWN_MS);
          // Drain error body cleanly before failing over
          try { await upstreamResp.arrayBuffer(); } catch (_) {}
          continue;
        }
        break;
      } catch (_err) {
        modelCooldownUntil.set(modelId, Date.now() + MODEL_COOLDOWN_MS);
        if (i + 1 < candidates.length) continue;
      }
    }

    if (lastResp) {
      const respHeaders = new Headers(lastResp.headers);
      respHeaders.set("x-sirva-backend", "cloudflare-worker-v2");
      for (const [k, v] of Object.entries(corsHeaders())) respHeaders.set(k, v);
      return new Response(lastResp.body, {
        status: lastResp.status,
        headers: respHeaders,
      });
    }

    return Response.json(
      { error: "All upstream Gemini models temporarily unavailable. Please retry in a moment." },
      { status: 503, headers: corsHeaders() }
    );
  },
};
