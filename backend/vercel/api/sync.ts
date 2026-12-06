/**
 * SIRVA Optional Cloud Memory & Conversation Sync API (Vercel Fluid Compute + Upstash/Vercel KV REST)
 *
 * Works with ZERO extra dependencies once KV_REST_API_URL + KV_REST_API_TOKEN are linked in Vercel:
 * - GET  /api/sync?user=<id>  -> Fetch saved SIRVA memory & archived conversations snapshot
 * - POST /api/sync            -> Save/merge SIRVA memory & archived conversations snapshot (<= 2 MB)
 */

const MAX_SYNC_BYTES = 2 * 1024 * 1024; // 2 MB

function corsHeaders(): Record<string, string> {
  return {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, Authorization, x-sirva-sync-key, x-sirva-client-key",
  };
}

function getEnv(name: string): string {
  const proc = (globalThis as { process?: { env?: Record<string, string | undefined> } }).process;
  return (proc?.env?.[name] || "").trim();
}

function sanitizeUserId(raw: string): string {
  return raw.replace(/[^a-zA-Z0-9._-]/g, "").slice(0, 64) || "default";
}

function resolveKvConfig(): { url: string; token: string } {
  const directUrl = getEnv("KV_REST_API_URL") || getEnv("UPSTASH_REDIS_REST_URL");
  const directToken = getEnv("KV_REST_API_TOKEN") || getEnv("UPSTASH_REDIS_REST_TOKEN");
  if (directUrl && directToken) {
    return { url: directUrl.replace(/\/+$/, ""), token: directToken };
  }
  const proc = (globalThis as { process?: { env?: Record<string, string | undefined> } }).process;
  const env = proc?.env || {};
  for (const [key, val] of Object.entries(env)) {
    if (!val) continue;
    if (key.endsWith("_KV_REST_API_URL") || key.endsWith("_REDIS_REST_URL")) {
      const tokenKey = key.replace(/_URL$/, "_TOKEN");
      const tok = (env[tokenKey] || "").trim();
      if (tok) {
        return { url: val.trim().replace(/\/+$/, ""), token: tok };
      }
    }
  }
  return { url: "", token: "" };
}

export async function handler(request: Request): Promise<Response> {
  if (request.method === "OPTIONS") {
    return new Response(null, { status: 204, headers: corsHeaders() });
  }

  const { url: kvUrl, token: kvToken } = resolveKvConfig();
  if (!kvUrl || !kvToken) {
    return Response.json(
      {
        ok: false,
        configured: false,
        error: "Cloud KV sync is optional and not configured yet. Connect Upstash Redis in your Vercel project (Storage -> Create Database -> Upstash Redis) to enable /api/sync.",
      },
      { status: 501, headers: corsHeaders() }
    );
  }

  const syncSecret = getEnv("SIRVA_SYNC_SECRET") || getEnv("SIRVA_CLIENT_KEY");
  if (syncSecret) {
    const authHeader = (request.headers.get("authorization") || "").replace(/^Bearer\s+/i, "").trim();
    const keyHeader = (request.headers.get("x-sirva-sync-key") || request.headers.get("x-sirva-client-key") || "").trim();
    if (authHeader !== syncSecret && keyHeader !== syncSecret) {
      return Response.json({ ok: false, error: "Unauthorized sync request." }, { status: 401, headers: corsHeaders() });
    }
  }

  const url = new URL(request.url);
  const userId = sanitizeUserId(url.searchParams.get("user") || "default");
  const kvKey = `sirva:memory:${userId}`;

  if (request.method === "GET") {
    const resp = await fetch(`${kvUrl}/get/${encodeURIComponent(kvKey)}`, {
      headers: { Authorization: `Bearer ${kvToken}` },
    });
    if (!resp.ok) {
      return Response.json({ ok: false, error: `KV read failed (${resp.status}).` }, { status: 502, headers: corsHeaders() });
    }
    const data = (await resp.json()) as { result?: string | null };
    if (!data.result) {
      return Response.json({ ok: true, user: userId, snapshot: null }, { headers: corsHeaders() });
    }
    try {
      return Response.json(
        { ok: true, user: userId, snapshot: JSON.parse(data.result) },
        { headers: corsHeaders() }
      );
    } catch {
      return Response.json({ ok: true, user: userId, snapshot: data.result }, { headers: corsHeaders() });
    }
  }

  if (request.method === "POST") {
    const rawText = await request.text();
    if (rawText.length > MAX_SYNC_BYTES) {
      return Response.json({ ok: false, error: "Sync payload exceeds 2 MB limit." }, { status: 413, headers: corsHeaders() });
    }
    let parsed: Record<string, unknown>;
    try {
      parsed = JSON.parse(rawText) as Record<string, unknown>;
    } catch {
      return Response.json({ ok: false, error: "Request body must be valid JSON." }, { status: 400, headers: corsHeaders() });
    }
    const payload = JSON.stringify({
      ...parsed,
      user: userId,
      synced_at: new Date().toISOString(),
    });
    const resp = await fetch(`${kvUrl}/set/${encodeURIComponent(kvKey)}`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${kvToken}`,
        "Content-Type": "text/plain; charset=utf-8",
      },
      body: payload,
    });
    if (!resp.ok) {
      return Response.json({ ok: false, error: `KV write failed (${resp.status}).` }, { status: 502, headers: corsHeaders() });
    }
    return Response.json(
      { ok: true, user: userId, bytes: payload.length, synced_at: new Date().toISOString() },
      { headers: corsHeaders() }
    );
  }

  return Response.json({ ok: false, error: "Method not allowed." }, { status: 405, headers: corsHeaders() });
}

export default {
  fetch(request: Request): Promise<Response> {
    return handler(request);
  },
};
