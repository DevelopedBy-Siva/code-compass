import assert from "node:assert/strict";
import test from "node:test";
import handler, { buildUpstreamHeaders, buildUpstreamRequest } from "./proxy.js";

function createMockRes() {
  const res = {
    statusCode: 200,
    headers: {},
    body: undefined,
    ended: false,
    status(code) {
      this.statusCode = code;
      return this;
    },
    json(payload) {
      this.body = payload;
      this.ended = true;
      return this;
    },
    end() {
      this.ended = true;
      return this;
    },
  };
  return res;
}

test("buildUpstreamRequest maps supported routes and blocks restricted routes", () => {
  assert.deepEqual(
    buildUpstreamRequest({ method: "GET", query: { path: ["health"] }, headers: {} }),
    { method: "GET", path: "/api/health", requiresSession: false },
  );

  assert.deepEqual(
    buildUpstreamRequest({
      method: "GET",
      query: { path: ["repos"] },
      headers: { "x-session-id": "session-12345678" },
    }),
    {
      method: "GET",
      path: "/api/repos",
      sessionId: "session-12345678",
      requiresSession: true,
    },
  );

  assert.deepEqual(
    buildUpstreamRequest({
      method: "POST",
      query: { path: ["repos", "index"] },
      headers: { "x-session-id": "session-12345678" },
      body: { github_url: "https://github.com/fastapi/fastapi", reindex: false },
    }),
    {
      method: "POST",
      path: "/api/repos/index",
      sessionId: "session-12345678",
      body: { github_url: "https://github.com/fastapi/fastapi", reindex: false },
      requiresSession: true,
    },
  );

  assert.deepEqual(
    buildUpstreamRequest({
      method: "POST",
      query: { path: ["session", "end"], session_id: "session-12345678" },
      headers: {},
    }),
    {
      method: "POST",
      path: "/api/session/end?session_id=session-12345678",
      sessionId: "session-12345678",
      requiresSession: true,
    },
  );

  for (const blocked of [
    ["metrics", "cache"],
    ["invocations"],
    ["auth"],
    ["repos", "..", "admin"],
    ["jobs", "../secret"],
  ]) {
    const result = buildUpstreamRequest({
      method: "GET",
      query: { path: blocked },
      headers: { "x-session-id": "session-12345678" },
    });
    assert.equal(result.error?.[0], 404);
  }
});

test("buildUpstreamHeaders prevents client header override of proxy secret", () => {
  const headers = buildUpstreamHeaders({
    method: "POST",
    sessionId: "session-12345678",
    sharedSecret: "real-server-secret",
  });
  assert.equal(headers["x-proxy-secret"], "real-server-secret");
  assert.equal(headers["x-session-id"], "session-12345678");
  assert.equal(headers["content-type"], "application/json");
});

test("handler injects proxy secret, ignores spoofed headers, allows /api/health, and enforces HTTPS", async () => {
  const prevUrl = process.env.BACKEND_API_URL;
  const prevSecret = process.env.PROXY_SHARED_SECRET;
  const prevFetch = globalThis.fetch;

  try {
    process.env.BACKEND_API_URL = "http://insecure.example.com";
    process.env.PROXY_SHARED_SECRET = "super-secret-value";
    const insecureRes = createMockRes();
    await handler(
      { method: "GET", query: { path: ["repos"] }, headers: { "x-session-id": "session-12345678" } },
      insecureRes,
    );
    assert.equal(insecureRes.statusCode, 500);
    assert.equal(insecureRes.body.detail, "Proxy configuration error");

    process.env.BACKEND_API_URL = "https://api.example.com/";
    const capturedCalls = [];
    globalThis.fetch = async (url, options) => {
      capturedCalls.push({ url, options });
      return new Response(JSON.stringify([{ id: 1, name: "repo" }]), {
        status: 200,
        headers: { "content-type": "application/json" },
      });
    };

    const healthRes = createMockRes();
    await handler({ method: "GET", query: { path: ["health"] }, headers: {} }, healthRes);
    assert.equal(healthRes.statusCode, 200);

    const res = createMockRes();
    await handler(
      {
        method: "GET",
        query: { path: ["repos"] },
        headers: {
          "x-session-id": "session-12345678",
          "x-proxy-secret": "attacker-spoofed-secret",
          authorization: "Bearer attacker",
          "x-metrics-token": "attacker-metrics",
        },
      },
      res,
    );

    assert.equal(res.statusCode, 200);
    assert.equal(capturedCalls[1].url, "https://api.example.com/api/repos");
    assert.equal(capturedCalls[1].options.headers["x-proxy-secret"], "super-secret-value");
    assert.equal(capturedCalls[1].options.headers.authorization, undefined);
    assert.equal(capturedCalls[1].options.headers["x-metrics-token"], undefined);
  } finally {
    globalThis.fetch = prevFetch;
    if (prevUrl === undefined) delete process.env.BACKEND_API_URL;
    else process.env.BACKEND_API_URL = prevUrl;
    if (prevSecret === undefined) delete process.env.PROXY_SHARED_SECRET;
    else process.env.PROXY_SHARED_SECRET = prevSecret;
  }
});
