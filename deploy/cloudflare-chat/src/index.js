// Cloudflare Worker (free plan) for chat.futrixapi.com.
// - Static UI is served from Workers static assets.
// - /api/* is proxied to the private Hugging Face Space that runs the model on CPU.
// - Chat turns and feedback are stored in D1. The answer stream is teed so logging never
//   delays what the user sees; the server repeats the full answer in its final "done" event,
//   so the Worker only parses that one event.

const json = (obj, status = 200) =>
  new Response(JSON.stringify(obj), { status, headers: { "content-type": "application/json; charset=utf-8" } });

function backend(env, path, init = {}, ip = "") {
  const headers = new Headers(init.headers || {});
  headers.set("authorization", `Bearer ${env.HF_TOKEN}`);
  headers.set("x-client-ip", ip);
  return fetch(env.BACKEND_URL + path, { ...init, headers });
}

async function lastDone(stream) {
  const reader = stream.getReader(), dec = new TextDecoder();
  let text = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    text += dec.decode(value, { stream: true });
  }
  const meta = /event: meta\ndata: (.*)/.exec(text), end = /event: done\ndata: (.*)/.exec(text);
  if (!meta || !end) return null;
  return { ...JSON.parse(meta[1]), ...JSON.parse(end[1]) };
}

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    if (!url.pathname.startsWith("/api/")) return env.ASSETS.fetch(request);
    const ip = request.headers.get("cf-connecting-ip") || "";

    if (url.pathname === "/api/feedback" && request.method === "POST") {
      let body;
      try { body = await request.json(); } catch { return json({ detail: "bad request" }, 400); }
      const { id = "", rating = "", note = "" } = body || {};
      if (!/^[a-f0-9]{1,40}$/.test(id) || !["up", "down", "wrong"].includes(rating)) return json({ detail: "bad request" }, 400);
      ctx.waitUntil(env.DB.prepare("INSERT INTO feedback (id, ts, rating, note) VALUES (?, ?, ?, ?)")
        .bind(id, new Date().toISOString(), rating, String(note).slice(0, 500)).run());
      return json({ ok: true });
    }

    if (url.pathname === "/api/chat" && request.method === "POST") {
      const raw = await request.text();
      let resp;
      try {
        resp = await backend(env, "/api/chat", { method: "POST", body: raw, headers: { "content-type": "application/json" } }, ip);
      } catch {
        return json({ detail: "Mô hình đang khởi động, thử lại sau ít giây." }, 503);
      }
      if (!resp.ok || !resp.body) {
        const ct = resp.headers.get("content-type") || "";
        return ct.includes("json") ? resp : json({ detail: "Mô hình đang khởi động, thử lại sau ít giây." }, 503);
      }
      const [toUser, toLog] = resp.body.tee();
      ctx.waitUntil((async () => {
        const r = await lastDone(toLog);
        if (!r?.id) return;
        let input = {};
        try { input = JSON.parse(raw); } catch {}
        await env.DB.prepare("INSERT INTO chats (id, ts, mode, passage, question, answer, ms, cut) VALUES (?, ?, ?, ?, ?, ?, ?, ?)")
          .bind(r.id, new Date().toISOString(), String(input.mode || ""), String(input.passage || ""),
                String(input.question || ""), String(r.answer || ""), r.ms ?? null, r.cut ? 1 : 0).run();
      })());
      return new Response(toUser, { headers: { "content-type": "text/event-stream; charset=utf-8", "cache-control": "no-cache" } });
    }

    if (url.pathname === "/api/info") {
      try {
        const r = await backend(env, "/api/info", {}, ip);
        if (r.ok) return new Response(r.body, { headers: { "content-type": "application/json" } });
      } catch {}
      return json({ detail: "waking" }, 503);
    }
    return json({ detail: "not found" }, 404);
  },
};
