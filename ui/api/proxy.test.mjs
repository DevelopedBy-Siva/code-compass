import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import test from "node:test";
import handler, { buildUpstreamHeaders, buildUpstreamRequest } from "./proxy.js";
import { consumeSseResponse } from "../src/streaming.js";

function createMockRes() {
  const emitter = new EventEmitter();
  const chunks = [];
  const res = {
    statusCode: 200,
    headers: {},
    body: undefined,
    chunks,
    writableEnded: false,
    writableFinished: false,
    headersSent: false,
    ended: false,
    on: emitter.on.bind(emitter),
    once: emitter.once.bind(emitter),
    off: emitter.off.bind(emitter),
    emit: emitter.emit.bind(emitter),
    setHeader(key, value) {
      this.headers[key.toLowerCase()] = value;
    },
    flushHeaders() {
      this.headersSent = true;
    },
    write(chunk) {
      this.headersSent = true;
      chunks.push(Buffer.from(chunk));
      return true;
    },
    status(code) {
      this.statusCode = code;
      return this;
    },
    json(payload) {
      this.body = payload;
      this.ended = true;
      this.writableEnded = true;
      this.writableFinished = true;
      return this;
    },
    end() {
      this.ended = true;
      this.writableEnded = true;
      this.writableFinished = true;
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
      query: { path: ["query", "stream"] },
      headers: { "x-session-id": "session-12345678" },
      body: { repo_id: 1, question: "how does it stream?" },
    }),
    {
      method: "POST",
      path: "/api/query/stream",
      sessionId: "session-12345678",
      body: { repo_id: 1, question: "how does it stream?" },
      requiresSession: true,
      streaming: true,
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
      query: { path: ["query", "stream"] },
      headers: { "x-session-id": "session-12345678" },
      body: { repo_id: 1, question: "how does it stream?" },
    }),
    {
      method: "POST",
      path: "/api/query/stream",
      sessionId: "session-12345678",
      body: { repo_id: 1, question: "how does it stream?" },
      requiresSession: true,
      streaming: true,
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

  assert.deepEqual(
    buildUpstreamRequest({
      method: "POST",
      query: { path: ["session", "reset"], repo_id: "3" },
      headers: { "x-session-id": "session-12345678" },
    }),
    {
      method: "POST",
      path: "/api/session/reset?repo_id=3",
      sessionId: "session-12345678",
      requiresSession: true,
    },
  );

  assert.deepEqual(
    buildUpstreamRequest({
      method: "GET",
      query: { path: ["session", "history"], repo_id: "3" },
      headers: { "x-session-id": "session-12345678" },
    }),
    {
      method: "GET",
      path: "/api/session/history?repo_id=3",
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

test("handler pipes SSE stream incrementally without buffering and aborts upstream on close", async () => {
  const prevUrl = process.env.BACKEND_API_URL;
  const prevSecret = process.env.PROXY_SHARED_SECRET;
  const prevFetch = globalThis.fetch;

  try {
    process.env.BACKEND_API_URL = "https://api.example.com";
    process.env.PROXY_SHARED_SECRET = "super-secret-value";

    const encoder = new TextEncoder();
    let seenSignal;
    let seenHeaders;
    globalThis.fetch = async (url, options) => {
      seenSignal = options.signal;
      seenHeaders = options.headers;
      const stream = new ReadableStream({
        start(controller) {
          controller.enqueue(encoder.encode('event: status\ndata: {"stage":"retrieving"}\n\n'));
          setTimeout(() => {
            controller.enqueue(encoder.encode('event: delta\ndata: {"text":"Hello "}\n\n'));
          }, 10);
          setTimeout(() => {
            controller.enqueue(encoder.encode('event: done\ndata: {"answer":"Hello"}\n\n'));
            controller.close();
          }, 20);
        },
      });
      return new Response(stream, {
        status: 200,
        headers: { "content-type": "text/event-stream; charset=utf-8" },
      });
    };

    const res = createMockRes();
    await handler(
      {
        method: "POST",
        query: { path: ["query", "stream"] },
        headers: {
          "x-session-id": "session-12345678",
          "x-proxy-secret": "attacker-override",
        },
        body: { repo_id: 1, question: "Explain" },
      },
      res,
    );

    assert.equal(res.statusCode, 200);
    assert.equal(seenHeaders["x-proxy-secret"], "super-secret-value");
    assert.equal(seenHeaders.accept, "text/event-stream");
    assert.equal(res.headers["cache-control"], "no-cache, no-transform");
    assert.equal(res.headers["x-accel-buffering"], "no");
    assert.ok(res.chunks.length >= 2);
    const fullText = Buffer.concat(res.chunks).toString("utf-8");
    assert.ok(fullText.includes('event: status\ndata: {"stage":"retrieving"}'));
    assert.ok(fullText.includes('event: done\ndata: {"answer":"Hello"}'));

    // Now test client disconnect abort propagation.
    let abortObserved = false;
    globalThis.fetch = async (_url, options) => {
      const hangingStream = new ReadableStream({
        start(controller) {
          controller.enqueue(encoder.encode('event: status\ndata: {"stage":"retrieving"}\n\n'));
          options.signal.addEventListener("abort", () => {
            abortObserved = true;
            try {
              controller.close();
            } catch {
              // Ignore if already closed.
            }
          });
        },
      });
      return new Response(hangingStream, {
        status: 200,
        headers: { "content-type": "text/event-stream" },
      });
    };
    const abortRes = createMockRes();
    const runPromise = handler(
      {
        method: "POST",
        query: { path: ["query", "stream"] },
        headers: { "x-session-id": "session-12345678" },
        body: { repo_id: 1, question: "Abort test" },
      },
      abortRes,
    );
    setTimeout(() => {
      abortRes.emit("close");
    }, 15);
    await runPromise;
    assert.equal(abortObserved, true);
    assert.equal(seenSignal.aborted, false);
  } finally {
    globalThis.fetch = prevFetch;
    if (prevUrl === undefined) delete process.env.BACKEND_API_URL;
    else process.env.BACKEND_API_URL = prevUrl;
    if (prevSecret === undefined) delete process.env.PROXY_SHARED_SECRET;
    else process.env.PROXY_SHARED_SECRET = prevSecret;
  }
});

test("consumeSseResponse handles split UTF-8 characters, CRLF boundaries, and heartbeats", async () => {
  const fullSse =
    ': heartbeat\r\nevent: delta\r\ndata: {"text":"split — 🚀"}\r\n\r\nevent: done\ndata: {"answer":"ok"}\n\n';
  const rawBytes = new TextEncoder().encode(fullSse);
  // Split directly inside multi-byte UTF-8 and \r\n sequence.
  const splitPoint = rawBytes.indexOf(0xe2) + 1;
  const crlfSplit = fullSse.indexOf("\r\n\r\n") + 1;

  const stream = new ReadableStream({
    start(controller) {
      controller.enqueue(rawBytes.slice(0, splitPoint));
      controller.enqueue(rawBytes.slice(splitPoint, crlfSplit));
      controller.enqueue(rawBytes.slice(crlfSplit));
      controller.close();
    },
  });

  const events = [];
  await consumeSseResponse(new Response(stream), (event, data) => {
    events.push({ event, data });
  });

  assert.deepEqual(events, [
    { event: "delta", data: { text: "split — 🚀" } },
    { event: "done", data: { answer: "ok" } },
  ]);
});
