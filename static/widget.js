/* Widget Bong Bóng Chat Nhúng 1 Dòng cho Website Nhóm 1 (Zero Dependencies)
 * Cách nhúng trên Web Nhóm 1:
 * <script src="http://localhost:8000/static/widget.js" data-api="http://localhost:8000/api/chat"></script>
 */
(function () {
  if (window.__DT_AI_WIDGET_LOADED__) return;
  window.__DT_AI_WIDGET_LOADED__ = true;

  const currentScript = document.currentScript;
  const apiUrl = (currentScript && currentScript.getAttribute("data-api")) || "/api/chat";
  const storageKey = "dt_ai_widget_user_id";
  let userId = localStorage.getItem(storageKey);
  if (!userId) {
    userId = "web_nhom1_" + Math.random().toString(36).slice(2, 9);
    localStorage.setItem(storageKey, userId);
  }

  const style = document.createElement("style");
  style.textContent = `
    .dt-ai-launcher {
      position: fixed; right: 22px; bottom: 22px; z-index: 99999;
      background: linear-gradient(135deg, #0f766e, #115e59); color: #fff;
      border: none; border-radius: 999px; padding: 13px 18px;
      font-family: "Be Vietnam Pro", "Inter", system-ui, sans-serif;
      font-size: 14.5px; font-weight: 600; cursor: pointer;
      box-shadow: 0 8px 24px rgba(15, 118, 110, 0.35);
      display: flex; align-items: center; gap: 8px;
    }
    .dt-ai-launcher:hover { filter: brightness(1.06); }
    .dt-ai-box {
      position: fixed; right: 22px; bottom: 82px; z-index: 99999;
      width: 370px; max-width: calc(100vw - 28px); height: 520px; max-height: calc(100vh - 110px);
      background: #fff; border: 1px solid #d5e2dd; border-radius: 16px;
      box-shadow: 0 16px 40px rgba(15, 35, 28, 0.22);
      display: none; flex-direction: column; overflow: hidden;
      font-family: "Be Vietnam Pro", "Inter", system-ui, sans-serif;
    }
    .dt-ai-box.open { display: flex; }
    .dt-ai-head {
      background: #0f766e; color: #fff; padding: 13px 15px;
      display: flex; justify-content: space-between; align-items: center;
    }
    .dt-ai-head-title { font-weight: 700; font-size: 14.5px; }
    .dt-ai-head-sub { font-size: 11.5px; opacity: 0.9; }
    .dt-ai-close {
      background: rgba(255,255,255,0.18); border: none; color: #fff;
      width: 28px; height: 28px; border-radius: 8px; cursor: pointer; font-size: 16px;
    }
    .dt-ai-msgs {
      flex: 1; overflow-y: auto; padding: 13px; background: #f7faf9;
      display: flex; flex-direction: column; gap: 9px;
    }
    .dt-ai-msg {
      max-width: 86%; padding: 9px 12px; border-radius: 12px;
      font-size: 13.8px; line-height: 1.5; white-space: pre-line;
    }
    .dt-ai-msg.user { align-self: flex-end; background: #0f766e; color: #fff; }
    .dt-ai-msg.bot { align-self: flex-start; background: #fff; color: #15221c; border: 1px solid #dde5e1; }
    .dt-ai-chips {
      display: flex; flex-wrap: wrap; gap: 6px; padding: 8px 12px; background: #fff; border-top: 1px solid #edf2f0;
    }
    .dt-ai-chip {
      border: 1px solid #cfe0da; background: #f0f8f6; color: #0f766e;
      border-radius: 999px; padding: 4px 10px; font-size: 12px; font-weight: 600; cursor: pointer;
    }
    .dt-ai-form {
      display: flex; gap: 6px; padding: 10px; background: #fff; border-top: 1px solid #dde5e1;
    }
    .dt-ai-form input {
      flex: 1; padding: 9px 11px; border-radius: 9px; border: 1px solid #ccd8d3;
      font-family: inherit; font-size: 13.8px; outline: none;
    }
    .dt-ai-form button {
      background: #0f766e; color: #fff; border: none; border-radius: 9px;
      padding: 0 14px; font-family: inherit; font-weight: 600; cursor: pointer;
    }
  `;
  document.head.appendChild(style);

  const launcher = document.createElement("button");
  launcher.className = "dt-ai-launcher";
  launcher.id = "dtAiWidgetLauncher";
  launcher.innerHTML = "💬 Tư vấn AI Siêu Thị DT";

  const box = document.createElement("div");
  box.className = "dt-ai-box";
  box.id = "dtAiWidgetBox";
  box.innerHTML = `
    <div class="dt-ai-head">
      <div>
        <div class="dt-ai-head-title">Trợ lý AI Siêu Thị DT</div>
        <div class="dt-ai-head-sub">Tư vấn 43 SKU · Chốt đơn nhanh 24/7</div>
      </div>
      <button class="dt-ai-close" id="dtAiClose" aria-label="Đóng">×</button>
    </div>
    <div class="dt-ai-msgs" id="dtAiMsgs"></div>
    <div class="dt-ai-chips">
      <button class="dt-ai-chip" data-q="Yến chưng đường phèn DTNest giá bao nhiêu?">Giá yến DTNest</button>
      <button class="dt-ai-chip" data-q="Rong nho tách nước hộp 12 gói giá bao nhiêu?">Rong nho 12 gói</button>
      <button class="dt-ai-chip" data-q="Dưới 300k muốn mua hộp quà biếu có những mẫu nào?">Quà dưới 300k</button>
    </div>
    <form class="dt-ai-form" id="dtAiForm">
      <input type="text" id="dtAiInput" placeholder="Hỏi giá, tư vấn hoặc đặt hàng..." autocomplete="off" />
      <button type="submit">Gửi</button>
    </form>
  `;

  document.body.appendChild(launcher);
  document.body.appendChild(box);

  const msgs = box.querySelector("#dtAiMsgs");
  const addMsg = (role, text) => {
    const el = document.createElement("div");
    el.className = "dt-ai-msg " + role;
    el.textContent = text;
    msgs.appendChild(el);
    msgs.scrollTop = msgs.scrollHeight;
  };

  addMsg("bot", "Chào anh/chị ạ! Em là Trợ lý AI của Siêu Thị DT. Anh/chị đang tìm yến chưng, rong nho hay hộp quà biếu ạ?");

  async function send(text) {
    const t = (text || "").trim();
    if (!t) return;
    addMsg("user", t);
    box.querySelector("#dtAiInput").value = "";
    try {
      const res = await fetch(apiUrl, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ user_id: userId, message: t, channel: "web_nhom1_widget" })
      });
      const data = await res.json();
      addMsg("bot", data.reply || "Dạ anh/chị chờ em chút nhé!");
    } catch (e) {
      addMsg("bot", "Không kết nối được server Chatbot AI. Anh/chị gọi Hotline 0833 83 11 83 giúp em nhé!");
    }
  }

  launcher.onclick = () => box.classList.toggle("open");
  box.querySelector("#dtAiClose").onclick = () => box.classList.remove("open");
  box.querySelector("#dtAiForm").onsubmit = (e) => {
    e.preventDefault();
    send(box.querySelector("#dtAiInput").value);
  };
  box.querySelectorAll(".dt-ai-chip").forEach((c) => {
    c.onclick = () => send(c.getAttribute("data-q"));
  });
})();
