const http = require("http");
const fs = require("fs");
const path = require("path");

const root = __dirname;
const port = Number(process.env.PORT || 4173);
const host = "127.0.0.1";

const types = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".onnx": "application/octet-stream",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".webp": "image/webp",
  ".svg": "image/svg+xml",
};

function send(res, status, body, headers = {}) {
  res.writeHead(status, headers);
  res.end(body);
}

function safePath(urlPath) {
  const decoded = decodeURIComponent(urlPath.split("?")[0]);
  const requested = decoded === "/" ? "/index.html" : decoded;
  const fullPath = path.normalize(path.join(root, requested));
  return fullPath.startsWith(root) ? fullPath : null;
}

async function readJsonBody(req, limitBytes = 32 * 1024 * 1024) {
  let size = 0;
  const chunks = [];
  for await (const chunk of req) {
    size += chunk.length;
    if (size > limitBytes) {
      throw new Error("Request body is too large");
    }
    chunks.push(chunk);
  }
  const text = Buffer.concat(chunks).toString("utf8");
  return text ? JSON.parse(text) : {};
}

async function handleAiAnalyze(req, res) {
  if (req.method !== "POST") {
    send(res, 405, JSON.stringify({ ok: false, error: "Method not allowed" }), {
      "Content-Type": "application/json; charset=utf-8",
    });
    return;
  }

  try {
    const payload = await readJsonBody(req);
    const endpoint = String(payload.endpoint || "").trim();
    const apiKey = String(payload.apiKey || "").trim();
    const authMode = String(payload.authMode || "bearer").trim();
    const extraHeaders = normalizeExtraHeaders(payload.extraHeaders);
    const requestBody = payload.requestBody;
    const url = new URL(endpoint);
    if (!["https:", "http:"].includes(url.protocol)) {
      throw new Error("AI endpoint must be http or https");
    }
    if (authMode !== "custom" && !apiKey) {
      throw new Error("Missing API key");
    }
    if (!requestBody || typeof requestBody !== "object") {
      throw new Error("Missing AI request body");
    }

    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 120000);
    const isAnthropicEndpoint = /\/anthropic(?:\/|$)|\/v1\/messages(?:\/|$)/i.test(url.pathname);
    const headers = {
      "Content-Type": "application/json",
      ...extraHeaders,
    };
    if (authMode !== "custom" && isAnthropicEndpoint) {
      headers["x-api-key"] = extraHeaders["x-api-key"] || extraHeaders["X-API-Key"] || apiKey;
      headers["anthropic-version"] =
        extraHeaders["anthropic-version"] || extraHeaders["Anthropic-Version"] || "2023-06-01";
    } else if (authMode !== "custom") {
      headers.Authorization = extraHeaders.Authorization || `Bearer ${apiKey}`;
    }
    const aiResponse = await fetch(url, {
      method: "POST",
      headers,
      body: JSON.stringify(requestBody),
      signal: controller.signal,
    });
    clearTimeout(timeout);

    const text = await aiResponse.text();
    let data = null;
    try {
      data = text ? JSON.parse(text) : null;
    } catch {
      data = { raw: text };
    }
    send(
      res,
      aiResponse.ok ? 200 : aiResponse.status,
      JSON.stringify({
        ok: aiResponse.ok,
        status: aiResponse.status,
        data,
        error: aiResponse.ok ? "" : data?.error?.message || data?.error || text,
      }),
      { "Content-Type": "application/json; charset=utf-8" },
    );
  } catch (error) {
    const message = error?.cause?.message
      ? `${error.message || "Request failed"} (${error.cause.message})`
      : error.message || String(error);
    send(res, 400, JSON.stringify({ ok: false, error: message }), {
      "Content-Type": "application/json; charset=utf-8",
    });
  }
}

function normalizeExtraHeaders(value) {
  if (!value) {
    return {};
  }
  if (typeof value !== "object" || Array.isArray(value)) {
    throw new Error("Extra headers must be an object");
  }
  const blocked = new Set(["host", "content-length", "connection", "transfer-encoding"]);
  const headers = {};
  for (const [name, rawValue] of Object.entries(value)) {
    const headerName = String(name).trim();
    if (!headerName || blocked.has(headerName.toLowerCase())) {
      throw new Error(`Blocked header: ${headerName || "(empty)"}`);
    }
    if (rawValue === null || rawValue === undefined || rawValue === "") {
      continue;
    }
    headers[headerName] = String(rawValue);
  }
  return headers;
}

const server = http.createServer((req, res) => {
  const pathname = (req.url || "/").split("?")[0];
  if (pathname === "/api/ai-analyze") {
    handleAiAnalyze(req, res);
    return;
  }

  const filePath = safePath(req.url || "/");
  if (!filePath) {
    send(res, 403, "Forbidden", { "Content-Type": "text/plain; charset=utf-8" });
    return;
  }

  fs.stat(filePath, (statError, stat) => {
    if (statError || !stat.isFile()) {
      send(res, 404, "Not found", { "Content-Type": "text/plain; charset=utf-8" });
      return;
    }

    const ext = path.extname(filePath).toLowerCase();
    res.writeHead(200, {
      "Content-Type": types[ext] || "application/octet-stream",
      "Cache-Control": "no-store",
    });
    fs.createReadStream(filePath).pipe(res);
  });
});

server.listen(port, host, () => {
  console.log(`AI Plane Brightener server: http://${host}:${port}/`);
});
