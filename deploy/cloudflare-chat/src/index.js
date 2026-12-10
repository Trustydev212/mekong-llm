// Cloudflare Worker in front of the mekong chat container.
// - Static UI is served from Workers static assets (no container needed to load the page).
// - /api/* is proxied to a single container instance that sleeps when idle.
// - Chat turns and feedback are stored in R2 (the container's disk is ephemeral):
//   the response stream is teed, so logging never delays what the user sees.
import { Container, getContainer } from "@cloudflare/containers";

export class ChatContainer extends Container {
  defaultPort = 8300;
  sleepAfter = "10m";
}

const day = () => new Date().toISOString().slice(0, 10);
const json = (obj, status = 200) =>
  new Response(JSON.stringify(obj), { status, headers: { "content-type": "application/json; charset=utf-8" } });

async function readAnswer(stream) {
  // Rebuild the answer text and message id from the SSE stream.
  const reader = stream.getReader(), dec = new TextDecoder();
  let buf = "", answer = "", id = null, ms = null;
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let cut;
    while ((cut = buf.indexOf("\n\n")) >= 0) {
      const chunk = buf.slice(0, cut);
      buf = buf.slice(cut + 2);
      const ev = /^event: (\w+)/m.exec(chunk)?.[1], data = /^data: (.*)$/m.exec(chunk)?.[1];
      if (!ev || !data) continue;
      const d = JSON.parse(data);
      if (ev === "meta") id = d.id;
      else if (ev === "delta") answer += d.t;
      else if (ev === "done") ms = d.ms;
    }
  }
  return { id, answer, ms };
}

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    if (!url.pathname.startsWith("/api/")) return env.ASSETS.fetch(request);

    if (url.pathname === "/api/feedback" && request.method === "POST") {
      let body;
      try { body = await request.json(); } catch { return json({ detail: "bad request" }, 400); }
      const { id = "", rating = "", note = "" } = body || {};
      if (!/^[a-f0-9]{1,40}$/.test(id) || !["up", "down", "wrong"].includes(rating)) return json({ detail: "bad request" }, 400);
      const row = { type: "feedback", id, rating, note: String(note).slice(0, 500), ts: new Date().toISOString() };
      ctx.waitUntil(env.LOGS.put(`feedback/${day()}/${id}-${Date.now()}.json`, JSON.stringify(row)));
      return json({ ok: true });
    }

    const container = getContainer(env.CHAT);
    if (url.pathname === "/api/chat" && request.method === "POST") {
      const raw = await request.text();
      const resp = await container.fetch(new Request(request, { body: raw }));
      if (!resp.ok || !resp.body) return resp;
      const [toUser, toLog] = resp.body.tee();
      ctx.waitUntil((async () => {
        let input = {};
        try { input = JSON.parse(raw); } catch {}
        const { id, answer, ms } = await readAnswer(toLog);
        if (!id) return;
        const row = { type: "chat", id, ts: new Date().toISOString(), mode: input.mode,
                      passage: input.passage, question: input.question, answer, ms };
        await env.LOGS.put(`chat/${day()}/${id}.json`, JSON.stringify(row));
      })());
      return new Response(toUser, { status: resp.status, headers: resp.headers });
    }
    return container.fetch(request);
  },
};
