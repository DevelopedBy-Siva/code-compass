const DEFAULT_TIMEOUT_MS = 115_000;

function getPathSegments(req) {
  const queryPath = req?.query?.path;
  const parts = Array.isArray(queryPath) ? queryPath : [queryPath];

  return parts
    .flatMap((part) => String(part || "").split("/"))
    .filter(Boolean);
}

function getBackendBaseUrl() {
  const rawUrl = (process.env.BACKEND_API_URL || "").trim();
  if (!rawUrl) {
    throw new Error("BACKEND_API_URL is required");
  }
  const url = new URL(rawUrl);
  const allowInsecure = process.env.ALLOW_INSECURE_BACKEND_URL === "1";
  if (url.protocol !== "https:" && !(allowInsecure && url.protocol === "http:")) {
    throw new Error("BACKEND_API_URL must use HTTPS");
  }
  return url.toString().replace(/\/+$/, "");
}

function getSharedSecret() {
  const secret = (process.env.PROXY_SHARED_SECRET || "").trim();
  if (!secret) {
    throw new Error("PROXY_SHARED_SECRET is required");
  }
  return secret;
}

export function buildUpstreamRequest(req) {
  const path = getPathSegments(req);
  const joined = path.join("/");
  const method = String(req?.method || "GET").toUpperCase();

  if (method === "GET" && joined === "health") {
    return { method: "GET", path: "/api/health", requiresSession: false };
  }

  const rawSession = req?.headers?.["x-session-id"] ?? req?.query?.session_id;
  const sessionId = typeof rawSession === "string" ? rawSession.trim() : "";
  if (!sessionId) {
    return { error: [400, "Missing session id"] };
  }
  if (sessionId.length > 256) {
    return { error: [400, "Session id is too long"] };
  }

  if (method === "GET" && joined === "repos") {
    return { method: "GET", path: "/api/repos", sessionId, requiresSession: true };
  }
  if (
    method === "GET" &&
    path.length === 2 &&
    path[0] === "repos" &&
    /^[1-9]\d*$/.test(path[1])
  ) {
    return {
      method: "GET",
      path: `/api/repos/${path[1]}`,
      sessionId,
      requiresSession: true,
    };
  }
  if (method === "POST" && joined === "repos/index") {
    return {
      method: "POST",
      path: "/api/repos/index",
      sessionId,
      body: req.body ?? {},
      requiresSession: true,
    };
  }
  if (
    method === "GET" &&
    path.length === 2 &&
    path[0] === "jobs" &&
    /^[A-Za-z0-9_-]{1,128}$/.test(path[1])
  ) {
    return {
      method: "GET",
      path: `/api/jobs/${path[1]}`,
      sessionId,
      requiresSession: true,
    };
  }
  if (method === "POST" && joined === "query") {
    return {
      method: "POST",
      path: "/api/query",
      sessionId,
      body: req.body ?? {},
      requiresSession: true,
    };
  }
  if (method === "POST" && joined === "session/end") {
    return {
      method: "POST",
      path: `/api/session/end?session_id=${encodeURIComponent(sessionId)}`,
      sessionId,
      requiresSession: true,
    };
  }

  return { error: [404, "Route not found"] };
}

export function buildUpstreamHeaders({ method, sessionId, sharedSecret }) {
  // Always construct a clean allowlisted header set so user-supplied headers
  // (including X-Proxy-Secret or Authorization) cannot override proxy auth.
  const headers = {
    accept: "application/json",
    "x-proxy-secret": sharedSecret,
  };
  if (sessionId) {
    headers["x-session-id"] = sessionId;
  }
  if (method === "POST") {
    headers["content-type"] = "application/json";
  }
  return headers;
}

export default async function handler(req, res) {
  if (req.method === "OPTIONS") {
    return res.status(204).end();
  }

  const upstream = buildUpstreamRequest(req);
  if (upstream.error) {
    return res.status(upstream.error[0]).json({ detail: upstream.error[1] });
  }

  let baseUrl;
  let sharedSecret;
  try {
    baseUrl = getBackendBaseUrl();
    sharedSecret = getSharedSecret();
  } catch (configError) {
    console.error("Proxy configuration error:", configError.message);
    return res.status(500).json({ detail: "Proxy configuration error" });
  }

  const timeoutMs = Math.max(
    1000,
    Number(process.env.PROXY_TIMEOUT_MS || DEFAULT_TIMEOUT_MS),
  );
  const headers = buildUpstreamHeaders({
    method: upstream.method,
    sessionId: upstream.sessionId,
    sharedSecret,
  });

  const fetchOptions = {
    method: upstream.method,
    headers,
    signal: AbortSignal.timeout(timeoutMs),
  };
  if (upstream.method === "POST" && upstream.body !== undefined) {
    fetchOptions.body =
      typeof upstream.body === "string"
        ? upstream.body
        : JSON.stringify(upstream.body);
  }

  try {
    const response = await fetch(`${baseUrl}${upstream.path}`, fetchOptions);
    const responseText = await response.text();
    let responseBody = {};
    if (responseText) {
      try {
        responseBody = JSON.parse(responseText);
      } catch {
        return res.status(502).json({ detail: "Backend returned invalid JSON" });
      }
    }
    return res.status(response.status).json(responseBody);
  } catch (error) {
    const isTimeout =
      error?.name === "TimeoutError" || error?.name === "AbortError";
    console.error("Backend proxy request failed", {
      name: error?.name || "Error",
      path: upstream.path,
    });
    return res
      .status(isTimeout ? 504 : 502)
      .json({ detail: isTimeout ? "Backend request timed out" : "Backend invocation failed" });
  }
}
