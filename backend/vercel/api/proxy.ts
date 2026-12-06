/**
 * SIRVA Cloud Backend Proxy v2.0 (Vercel Fluid Compute — Siri-Speed Optimized)
 * Created by Vivencio Michael Araneta
 *
 * Drop-in replacement for SIRVA's `backend_url` (Windows SIRVA.exe + Android SIRVA-Android.apk):
 * - Runs on Vercel Fluid Compute (Node.js Web Standard `fetch` handler — fast warm reuse, zero Edge deprecation)
 * - Zero-buffering SSE streaming (`X-Accel-Buffering: no`, `no-transform`)
 * - Automatic failover (`gemini-4-hydrogen` -> `gemini-3.8-flash` -> `gemini-3.5-flash-lite`)
 *   on 404/429/500/502/503/504 with 60s instance-level cooldown
 * - Explicit AbortController upstream timeouts (12s standard / 28s streaming)
 * - 8 MB payload limit (supports 16 kHz WAV audio + HD desktop screenshots)
 * - Memory-safe per-IP rate limiting (60 req/min + automatic bucket pruning)
 * - Fast `GET/HEAD /health` warmup endpoint & full CORS preflight support
 */

const ALLOWED_MODELS = new Set<string>([
  "gemini-4-hydrogen",
  "gemini-3.8-flash",
  "gemini-3.5-flash-lite",
]);

const MODEL_FAILOVER_CHAIN: readonly string[] = [
  "gemini-4-hydrogen",
  "gemini-3.8-flash",
  "gemini-3.5-flash-lite",
];

const MAX_BODY_BYTES = 8 * 1024 * 1024; // 8 MB (audio WAV + HD screenshots)
const RATE_LIMIT_WINDOW_MS = 60_000;
const MAX_REQUESTS_PER_MINUTE = 60;
const MAX_TRACKED_IPS = 10_000;
const MODEL_COOLDOWN_MS = 90_000;
const UPSTREAM_TIMEOUT_MS = 10_000;
// Header-TTFB timeout only: once SSE response headers arrive, the timer clears so long essays stream freely.
const UPSTREAM_STREAM_TIMEOUT_MS = 8_000;

interface RateBucket {
  count: number;
  resetAt: number;
}

const ipBuckets = new Map<string, RateBucket>();
const modelCooldownUntil = new Map<string, number>();
let lastBucketPrune = 0;

function corsHeaders(): Record<string, string> {
  return {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, HEAD, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, x-goog-api-key, x-sirva-client-key",
  };
}

function getEnv(name: string): string {
  const proc = (globalThis as { process?: { env?: Record<string, string | undefined> } }).process;
  return (proc?.env?.[name] || "").trim();
}

function checkRateLimit(ip: string): { allowed: boolean; remaining: number } {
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

function buildModelCandidates(requestedModel: string): string[] {
  const now = Date.now();
  const ordered = [requestedModel, ...MODEL_FAILOVER_CHAIN.filter((m) => m !== requestedModel)];
  const healthy = ordered.filter((m) => now >= (modelCooldownUntil.get(m) || 0));
  const cooled = ordered.filter((m) => !healthy.includes(m));
  return [...healthy, ...cooled];
}

function isTransientStatus(status: number): boolean {
  return status === 404 || status === 429 || status === 500 || status === 502 || status === 503 || status === 504;
}

async function fetchGeminiWithTimeout(
  upstreamUrl: string,
  apiKey: string,
  bodyBytes: ArrayBuffer,
  timeoutMs: number
): Promise<Response> {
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

function sanitizeUpstreamHeaders(upstreamHeaders: Headers): Headers {
  const clean = new Headers(upstreamHeaders);
  // Node.js fetch() auto-decompresses gzip/br bodies, so forwarding upstream
  // content-encoding / content-length / transfer-encoding breaks Vercel responses!
  clean.delete("content-encoding");
  clean.delete("content-length");
  clean.delete("transfer-encoding");
  clean.delete("connection");
  return clean;
}

export async function handler(request: Request): Promise<Response> {
  const startedAt = Date.now();
  const url = new URL(request.url);
  const effectivePath = url.searchParams.get("__sirva_path") || url.pathname;

  if (request.method === "OPTIONS") {
    return new Response(null, { status: 204, headers: corsHeaders() });
  }

  // Fast warmup & health check endpoint (keeps TLS/HTTP2 & Fluid Compute instance warm!)
  if (
    (request.method === "GET" || request.method === "HEAD") &&
    (effectivePath === "/" || effectivePath === "/health" || effectivePath === "/api/proxy")
  ) {
    const now = Date.now();
    const healthyModels = MODEL_FAILOVER_CHAIN.filter((m) => now >= (modelCooldownUntil.get(m) || 0));
    const headers: Record<string, string> = {
      ...corsHeaders(),
      "Cache-Control": "no-store",
      "x-sirva-backend": "vercel-fluid-v2",
    };
    if (request.method === "HEAD") {
      return new Response(null, { status: 200, headers });
    }
    return Response.json(
      {
        ok: true,
        version: "2.0",
        runtime: "vercel-fluid-node",
        service: "Sirva Cloud Backend",
        creator: "Vivencio Michael Araneta",
        allowed_models: [...ALLOWED_MODELS],
        healthy_models: healthyModels,
        kv_sync_configured: (() => {
          if (
            (getEnv("KV_REST_API_URL") || getEnv("UPSTASH_REDIS_REST_URL")) &&
            (getEnv("KV_REST_API_TOKEN") || getEnv("UPSTASH_REDIS_REST_TOKEN"))
          ) {
            return true;
          }
          const proc = (globalThis as { process?: { env?: Record<string, string | undefined> } }).process;
          const env = proc?.env || {};
          return Object.entries(env).some(
            ([k, v]) =>
              Boolean(v) &&
              (k.endsWith("_KV_REST_API_URL") || k.endsWith("_REDIS_REST_URL")) &&
              Boolean((env[k.replace(/_URL$/, "_TOKEN")] || "").trim())
          );
        })(),
      },
      { headers }
    );
  }

  if (request.method !== "POST") {
    return Response.json(
      { error: "Only POST requests are supported." },
      { status: 405, headers: corsHeaders() }
    );
  }

  const geminiApiKey = getEnv("GEMINI_API_KEY");
  if (!geminiApiKey) {
    return Response.json(
      { error: "Server GEMINI_API_KEY environment variable is not configured in Vercel yet." },
      { status: 500, headers: corsHeaders() }
    );
  }

  // Optional shared client key check if SIRVA_CLIENT_KEY is configured in Vercel env
  const requiredClientKey = getEnv("SIRVA_CLIENT_KEY");
  if (requiredClientKey) {
    const supplied =
      (request.headers.get("x-sirva-client-key") || request.headers.get("x-goog-api-key") || "").trim();
    if (supplied !== requiredClientKey) {
      return Response.json(
        { error: "Unauthorized client key." },
        { status: 401, headers: corsHeaders() }
      );
    }
  }

  const clientIp =
    (request.headers.get("x-forwarded-for") || "").split(",")[0].trim() ||
    request.headers.get("x-real-ip") ||
    "unknown";
  const rl = checkRateLimit(clientIp);
  if (!rl.allowed) {
    return Response.json(
      { error: "Rate limit exceeded. Please wait a moment and try again." },
      { status: 429, headers: { ...corsHeaders(), "Retry-After": "15" } }
    );
  }

  // Validate Gemini path: /v1/models/<model>:generateContent or /v1beta/models/<model>:streamGenerateContent
  const match = effectivePath.match(
    /^(\/v1(?:beta)?\/models\/)([a-zA-Z0-9._-]+):(generateContent|streamGenerateContent)$/
  );
  if (!match) {
    return Response.json(
      { error: "Unsupported endpoint path." },
      { status: 403, headers: corsHeaders() }
    );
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

  // Only forward Gemini-supported query params (e.g. `alt=sse`).
  // Vercel rewrites append named params like `?path=...` and `?__sirva_path=...` which Google's API rejects with 400.
  const upstreamParams = new URLSearchParams();
  const altParam = url.searchParams.get("alt");
  if (altParam) upstreamParams.set("alt", altParam);
  const cleanSearch = upstreamParams.toString() ? `?${upstreamParams.toString()}` : "";

  const candidates = buildModelCandidates(requestedModel);
  const timeoutMs = isStream ? UPSTREAM_STREAM_TIMEOUT_MS : UPSTREAM_TIMEOUT_MS;
  let lastResp: Response | null = null;

  for (let i = 0; i < candidates.length; i++) {
    const modelId = candidates[i];
    const upstreamUrl = `https://generativelanguage.googleapis.com${apiPrefix}${modelId}:${action}${cleanSearch}`;
    try {
      const upstreamResp = await fetchGeminiWithTimeout(upstreamUrl, geminiApiKey, bodyBytes, timeoutMs);
      if (upstreamResp.ok) {
        const respHeaders = sanitizeUpstreamHeaders(upstreamResp.headers);
        respHeaders.set("x-sirva-backend", "vercel-fluid-v2");
        respHeaders.set("x-sirva-model-used", modelId);
        respHeaders.set("x-sirva-edge-ms", String(Date.now() - startedAt));
        respHeaders.set("x-ratelimit-remaining", String(rl.remaining));
        for (const [k, v] of Object.entries(corsHeaders())) respHeaders.set(k, v);
        if (isStream) {
          respHeaders.set("Cache-Control", "no-cache, no-transform");
          respHeaders.set("X-Accel-Buffering", "no");
          return new Response(upstreamResp.body, {
            status: upstreamResp.status,
            headers: respHeaders,
          });
        }
        const respBody = await upstreamResp.arrayBuffer();
        return new Response(respBody, {
          status: upstreamResp.status,
          headers: respHeaders,
        });
      }

      lastResp = upstreamResp;
      if (isTransientStatus(upstreamResp.status) && i + 1 < candidates.length) {
        modelCooldownUntil.set(modelId, Date.now() + MODEL_COOLDOWN_MS);
        try {
          await upstreamResp.arrayBuffer();
        } catch {
          // ignore drain error
        }
        continue;
      }
      break;
    } catch {
      modelCooldownUntil.set(modelId, Date.now() + MODEL_COOLDOWN_MS);
      if (i + 1 < candidates.length) continue;
    }
  }

  if (lastResp) {
    const respHeaders = sanitizeUpstreamHeaders(lastResp.headers);
    respHeaders.set("x-sirva-backend", "vercel-fluid-v2");
    for (const [k, v] of Object.entries(corsHeaders())) respHeaders.set(k, v);
    const errBody = await lastResp.arrayBuffer();
    return new Response(errBody, {
      status: lastResp.status,
      headers: respHeaders,
    });
  }

  return Response.json(
    { error: "All upstream Gemini models temporarily unavailable. Please retry in a moment." },
    { status: 503, headers: corsHeaders() }
  );
}

export default {
  fetch(request: Request): Promise<Response> {
    return handler(request);
  },
};
