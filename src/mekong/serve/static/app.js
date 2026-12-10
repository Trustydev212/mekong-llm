// Mekong web chat: one independent grounded question per turn, answers streamed over SSE.
{
  const $ = (id) => document.getElementById(id);
  const thread = $("thread"), welcome = $("welcome"), form = $("askForm");
  const q = $("question"), passage = $("passage"), send = $("sendBtn");
  let mode = "exact", busy = false;

  // Sample passages written for this demo.
  const EXAMPLES = [
    { title: "Sông Mê Kông", q: "Sông Mê Kông chảy qua những quốc gia nào?",
      p: "Sông Mê Kông bắt nguồn từ cao nguyên Tây Tạng, chảy qua Trung Quốc, Myanmar, Lào, Thái Lan, Campuchia rồi vào Việt Nam, nơi dòng sông chia thành nhiều nhánh trước khi đổ ra Biển Đông. Ở Việt Nam, sông thường được gọi là sông Cửu Long, nghĩa là \"chín con rồng\", theo số cửa sông đổ ra biển. Vùng đồng bằng do sông bồi đắp là vựa lúa lớn nhất cả nước, đồng thời nổi tiếng với chợ nổi và những vườn cây ăn trái." },
    { title: "Cách pha trà xanh", q: "Liệt kê các bước pha trà theo đoạn văn.",
      p: "Để pha một ấm trà xanh ngon, trước hết hãy tráng ấm bằng nước sôi cho ấm nóng đều. Cho khoảng 5 gam trà vào ấm, rót một ít nước nóng rồi chắt bỏ ngay để rửa trà. Sau đó rót nước ở khoảng 80 đến 85 độ C, đậy nắp và đợi chừng 2 đến 3 phút. Không nên dùng nước đang sôi sùng sục vì trà dễ bị đắng và mất hương." },
    { title: "Thông báo thư viện", q: "Nếu hạn trả sách của tôi là ngày 21/12 thì tôi phải trả trước ngày nào?",
      p: "Thông báo: Thư viện trường sẽ đóng cửa từ ngày 20 đến hết ngày 22 tháng 12 để kiểm kê sách. Trong thời gian này, sinh viên có thể trả sách qua hộp trả sách đặt ở cổng chính. Hạn trả của các sách mượn rơi vào những ngày trên được tự động lùi sang ngày 26 tháng 12. Thư viện mở cửa trở lại lúc 7 giờ 30 sáng ngày 23 tháng 12." },
  ];

  const ICON = {
    up: '<svg viewBox="0 0 24 24"><path d="M7 11v9H4v-9zM7 11l4-7a2 2 0 0 1 3 2l-1 4h6a2 2 0 0 1 2 2l-2 6a2 2 0 0 1-2 2H7"/></svg>',
    down: '<svg viewBox="0 0 24 24"><path d="M7 13V4H4v9zM7 13l4 7a2 2 0 0 0 3-2l-1-4h6a2 2 0 0 0 2-2l-2-6a2 2 0 0 0-2-2H7"/></svg>',
    flag: '<svg viewBox="0 0 24 24"><path d="M5 21V4M5 4h11l-2 4 2 4H5"/></svg>',
    copy: '<svg viewBox="0 0 24 24"><rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V5a1 1 0 0 0-1-1H5a1 1 0 0 0-1 1v10a1 1 0 0 0 1 1h3"/></svg>',
  };

  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
  const store = { get: (k) => { try { return localStorage.getItem(k); } catch { return null; } },
                  set: (k, v) => { try { localStorage.setItem(k, v); } catch {} } };

  // Mascot "Mê": one SVG per spot, animated through a state class on its wrapper.
  const STATES = ["is-idle", "is-thinking", "is-talking", "is-sad"];
  const mood = (node, state) => { node.classList.remove(...STATES); node.classList.add(state); };
  $("logo").innerHTML = mascotSVG(36);
  $("heroMascot").innerHTML = mascotSVG(180, "Cá heo Mê vẫy chào");
  $("dlgMascot").innerHTML = mascotSVG(56);
  const logo = $("logo");

  // Consent notice, shown until acknowledged.
  if (!store.get("mekong-notice")) $("notice").hidden = false;
  $("noticeOk").addEventListener("click", () => { $("notice").hidden = true; store.set("mekong-notice", "1"); });
  $("infoBtn").addEventListener("click", () => $("infoDlg").showModal());

  // Passage panel.
  const box = $("passageBox"), body = $("passageBody"), toggle = $("passageToggle");
  const setOpen = (open) => { body.hidden = !open; toggle.setAttribute("aria-expanded", String(open)); };
  const refreshPassage = () => {
    const n = passage.value.trim().length;
    box.classList.toggle("filled", n > 0);
    $("passageLabel").textContent = n ? "Đoạn văn đã thêm" : "Thêm đoạn văn";
    $("passageCount").textContent = n ? `${n.toLocaleString("vi-VN")}/4.000` : "";
    q.placeholder = n ? "Hỏi về đoạn văn…" : "Hỏi Mê điều gì đó…";
  };
  toggle.addEventListener("click", () => setOpen(body.hidden));
  passage.addEventListener("input", refreshPassage);
  $("clearPassage").addEventListener("click", () => { passage.value = ""; refreshPassage(); passage.focus(); });

  // Examples.
  for (const ex of EXAMPLES) {
    const b = el("button", "ex"); b.type = "button";
    b.append(el("b", null, ex.title), el("span", null, ex.q));
    b.addEventListener("click", () => { passage.value = ex.p; q.value = ex.q; refreshPassage(); setOpen(false); grow(); q.focus(); });
    $("examples").append(b);
  }

  // Mode switch.
  for (const b of document.querySelectorAll(".seg button")) {
    b.addEventListener("click", () => {
      mode = b.dataset.mode;
      for (const o of document.querySelectorAll(".seg button")) o.setAttribute("aria-checked", String(o === b));
    });
  }

  // Composer behaviour.
  const grow = () => { q.style.height = "auto"; q.style.height = Math.min(q.scrollHeight, 160) + "px"; };
  q.addEventListener("input", grow);
  q.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); form.requestSubmit(); } });
  const scrollDown = () => { thread.scrollTop = thread.scrollHeight; };

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const question = q.value.trim(), text = passage.value.trim();
    if (!question || busy) return;
    busy = true; send.disabled = true; welcome.hidden = true;

    const u = el("div", "msg user");
    if (text) u.append(el("div", "chip", "Kèm đoạn văn: " + text.slice(0, 80) + (text.length > 80 ? "…" : "")));
    u.append(el("div", "bubble", question));
    const b = el("div", "msg bot"), av = el("div", "avatar is-thinking"), col = el("div", "bot-col");
    const bubble = el("div", "bubble");
    bubble.innerHTML = '<span class="dots" aria-label="Mê đang nghĩ"><i></i><i></i><i></i></span>';
    av.innerHTML = mascotSVG(36); av.setAttribute("aria-hidden", "true");
    col.append(el("div", "who", "Mê"), bubble);
    b.append(av, col);
    thread.append(u, b); scrollDown();
    mood(logo, "is-thinking");
    q.value = ""; grow(); setOpen(false);

    try {
      await stream({ passage: text, question, mode }, bubble, col, () => { mood(av, "is-talking"); mood(logo, "is-talking"); });
      mood(av, "is-idle"); mood(logo, "is-idle");
    } catch (err) {
      bubble.classList.add("err");
      bubble.textContent = err.message || "Không kết nối được máy chủ.";
      mood(av, "is-sad"); mood(logo, "is-idle");
    } finally {
      busy = false; send.disabled = false; q.focus();
    }
  });

  async function stream(payload, bubble, wrap, onFirst) {
    const res = await fetch("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
    if (!res.ok) {
      let msg = "Có lỗi xảy ra, thử lại nhé.";
      try { const j = await res.json(); if (typeof j.detail === "string") msg = j.detail; } catch {}
      throw new Error(msg);
    }
    const reader = res.body.getReader(), dec = new TextDecoder();
    let buf = "", id = null, answer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let cut;
      while ((cut = buf.indexOf("\n\n")) >= 0) {
        const chunk = buf.slice(0, cut); buf = buf.slice(cut + 2);
        const ev = /^event: (\w+)/m.exec(chunk)?.[1], data = /^data: (.*)$/m.exec(chunk)?.[1];
        if (!ev || !data) continue;
        const d = JSON.parse(data);
        if (ev === "meta") { id = d.id; if (d.cut) wrap.append(el("div", "warn", "Đoạn văn dài quá nên đã được cắt bớt phần cuối.")); }
        else if (ev === "delta") { if (!answer) onFirst(); answer += d.t; bubble.textContent = answer; scrollDown(); }
        else if (ev === "done") { if (!answer.trim()) bubble.textContent = "(Mô hình không trả lời được câu này.)"; wrap.append(actions(id, answer, d.ms)); scrollDown(); }
      }
    }
  }

  function actions(id, answer, ms) {
    const row = el("div", "actions");
    const mk = (icon, label, rating) => {
      const btn = el("button"); btn.type = "button"; btn.innerHTML = ICON[icon];
      btn.append(document.createTextNode(label)); btn.setAttribute("aria-pressed", "false");
      if (rating) btn.addEventListener("click", () => rate(row, btn, id, rating));
      return btn;
    };
    const copy = mk("copy", "Chép");
    copy.addEventListener("click", async () => { try { await navigator.clipboard.writeText(answer); copy.lastChild.textContent = "Đã chép"; } catch {} });
    row.append(mk("up", "Hay", "up"), mk("down", "Chưa tốt", "down"), mk("flag", "Báo sai", "wrong"), copy, el("span", "time", (ms / 1000).toFixed(1) + " giây"));
    return row;
  }

  async function rate(row, btn, id, rating) {
    for (const o of row.querySelectorAll("button[aria-pressed]")) o.setAttribute("aria-pressed", "false");
    btn.setAttribute("aria-pressed", "true");
    const post = (note) => fetch("/api/feedback", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ id, rating, note }) }).catch(() => {});
    if (rating !== "wrong") { post(""); return; }
    if (row.nextElementSibling?.classList.contains("report")) return;
    const f = el("form", "report"), inp = el("input");
    inp.placeholder = "Sai ở đâu? (không bắt buộc)"; inp.maxLength = 500;
    const ok = el("button", "btn small", "Gửi"); ok.type = "submit";
    f.append(inp, ok);
    f.addEventListener("submit", (e) => { e.preventDefault(); post(inp.value.trim()); f.replaceWith(el("div", "warn", "Cảm ơn bạn! Báo lỗi đã được ghi nhận.")); });
    row.after(f); inp.focus();
  }

  // Wake the model up while the visitor reads the page; the status pill shows progress.
  const status = $("status"), statusText = status.querySelector("span");
  const setStatus = (cls, text) => { status.classList.remove("ok", "down"); if (cls) status.classList.add(cls); statusText.textContent = text; };
  (async () => {
    for (let i = 0; i < 40; i++) {
      try { const r = await fetch("/api/info"); if (r.ok) { setStatus("ok", "Mê đang thức"); return; } } catch {}
      await new Promise((ok) => setTimeout(ok, 3000));
    }
    setStatus("down", "Máy chủ chưa phản hồi");
  })();

  refreshPassage();
}
