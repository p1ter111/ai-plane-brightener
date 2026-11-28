const assert = require("assert");
const http = require("http");
const path = require("path");
const { spawn } = require("child_process");

const ROOT = path.resolve(__dirname, "..");
const APP_PORT = 4192;
const MOCK_PORT = 4193;

function readJson(req) {
  return new Promise((resolve, reject) => {
    let body = "";
    req.setEncoding("utf8");
    req.on("data", (chunk) => {
      body += chunk;
    });
    req.on("end", () => {
      try {
        resolve(body ? JSON.parse(body) : {});
      } catch (error) {
        reject(error);
      }
    });
    req.on("error", reject);
  });
}

function listen(server, port) {
  return new Promise((resolve) => {
    server.listen(port, "127.0.0.1", resolve);
  });
}

async function waitForServer(url) {
  const started = Date.now();
  let lastError = null;
  while (Date.now() - started < 8000) {
    try {
      const response = await fetch(url);
      if (response.ok) {
        return;
      }
    } catch (error) {
      lastError = error;
    }
    await new Promise((resolve) => setTimeout(resolve, 120));
  }
  throw lastError || new Error(`Server did not start: ${url}`);
}

async function main() {
  const captured = [];
  const mockServer = http.createServer(async (req, res) => {
    try {
      captured.push({
        authorization: req.headers.authorization,
        xApiKey: req.headers["x-api-key"],
        body: await readJson(req),
      });
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ output_text: `mock ok ${captured.length}` }));
    } catch (error) {
      res.writeHead(500, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: error.message }));
    }
  });
  await listen(mockServer, MOCK_PORT);

  const app = spawn(process.execPath, ["local-server.cjs"], {
    cwd: ROOT,
    env: { ...process.env, PORT: String(APP_PORT) },
    stdio: "ignore",
    windowsHide: true,
  });

  try {
    await waitForServer(`http://127.0.0.1:${APP_PORT}/`);
    const requestBody = {
      model: "mock-vision",
      input: [
        {
          role: "user",
          content: [
            { type: "input_text", text: "check aircraft outline" },
            { type: "input_image", image_url: "data:image/png;base64,AAAA" },
            { type: "input_image", image_url: "data:image/png;base64,BBBB" },
          ],
        },
      ],
    };
    const response = await fetch(`http://127.0.0.1:${APP_PORT}/api/ai-analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        endpoint: `http://127.0.0.1:${MOCK_PORT}/vision`,
        apiKey: "test-key",
        authMode: "bearer",
        requestBody,
      }),
    });
    const payload = await response.json();

    assert.strictEqual(response.status, 200, JSON.stringify(payload));
    assert.strictEqual(payload.ok, true, JSON.stringify(payload));
    assert.strictEqual(payload.data.output_text, "mock ok 1");
    assert.strictEqual(captured[0].authorization, "Bearer test-key");
    assert.strictEqual(captured[0].body.model, "mock-vision");
    const imageParts = captured[0].body.input[0].content.filter((part) => part.type === "input_image");
    assert.strictEqual(imageParts.length, 2);
    assert.deepStrictEqual(
      imageParts.map((part) => part.image_url),
      ["data:image/png;base64,AAAA", "data:image/png;base64,BBBB"],
    );

    const textResponse = await fetch(`http://127.0.0.1:${APP_PORT}/api/ai-analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        endpoint: `http://127.0.0.1:${MOCK_PORT}/vision`,
        apiKey: "",
        authMode: "custom",
        extraHeaders: { "x-api-key": "custom-test-key" },
        requestBody: {
          model: "mock-vision",
          input: [{ role: "user", content: [{ type: "input_text", text: "ping" }] }],
        },
      }),
    });
    const textPayload = await textResponse.json();
    assert.strictEqual(textResponse.status, 200, JSON.stringify(textPayload));
    assert.strictEqual(textPayload.ok, true, JSON.stringify(textPayload));
    assert.strictEqual(textPayload.data.output_text, "mock ok 2");
    assert.strictEqual(captured[1].authorization, undefined);
    assert.strictEqual(captured[1].xApiKey, "custom-test-key");
    assert.strictEqual(captured[1].body.input[0].content[0].type, "input_text");
    assert.strictEqual(captured[1].body.input[0].content[0].text, "ping");
    console.log("ai-proxy-smoke-ok");
  } finally {
    app.kill();
    mockServer.close();
  }
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
