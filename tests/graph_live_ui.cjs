// Run with node tests/graph_live_ui.cjs. Exercises the page script with a
// controllable conversation feed and timers.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const html = fs.readFileSync(path.join(__dirname, "../static/graph.html"), "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const elements = new Map();
const timers = new Map();
let timerId = 0, interval = null, intervalMs = 0, delayed = null, failNext = false;
const liveBase = process.env.GRAPH_TEST_BASE_URL;
const feed = { a: [], b: [] };

class Element {
  constructor(id) {
    this.id = id;
    this.style = { setProperty() {} };
    const classes = new Set();
    this.classList = {
      add: (...names) => names.forEach(n => classes.add(n)),
      remove: (...names) => names.forEach(n => classes.delete(n)),
      contains: n => classes.has(n),
      toggle: (n, force) => force ? classes.add(n) : classes.delete(n)
    };
    this.parentNode = { appendChild() {} };
    this.checked = id === "autoFollow";
    this.value = "";
  }
  set innerHTML(value) {
    this.html = value;
    if (this.id === "flowSvg") {
      for (const match of value.matchAll(/\bid="([^"]+)"/g)) {
        elements.set(match[1], new Element(match[1]));
      }
    }
  }
  get innerHTML() { return this.html || ""; }
  setAttribute(name, value) { this[name] = value; }
  addEventListener() {}
  querySelectorAll() { return []; }
  scrollTo() {}
}

const document = {
  getElementById(id) {
    if (id === "diagramPage") return null;
    if (!elements.has(id)) elements.set(id, new Element(id));
    return elements.get(id);
  },
  querySelectorAll() { return []; }
};
const response = data => ({ ok: true, json: async () => structuredClone(data) });
const context = vm.createContext({
  document, URLSearchParams, console, performance,
  window: { location: { search: "" }, matchMedia: () => ({ matches: true }) },
  setTimeout(fn, ms) { if (liveBase) return setTimeout(fn, ms); const id = ++timerId; timers.set(id, fn); return id; },
  clearTimeout(id) { if (liveBase) clearTimeout(id); else timers.delete(id); },
  setInterval(fn, ms) { interval = fn; intervalMs = ms; return liveBase ? setInterval(fn, ms) : 1; },
  clearInterval(id) { if (liveBase) clearInterval(id); interval = null; },
  requestAnimationFrame() { return 1; },
  cancelAnimationFrame() {},
  async fetch(url) {
    if (liveBase) return fetch(liveBase + url);
    if (failNext) { failNext = false; throw new Error("Connection unavailable"); }
    if (url === "/api/conversations") {
      return response({ items: Object.keys(feed).filter(k => feed[k].length).map(user_id => ({ user_id, channel: "messenger", message_count: feed[user_id].length })) });
    }
    const id = decodeURIComponent(url.split("/").pop());
    if (delayed && delayed.id === id) return delayed.promise;
    return response({ messages: feed[id] || [], customer_pronoun: "anh/chị" });
  }
});
const run = expression => vm.runInContext(expression, context);
const flush = async () => {
  for (let i = 0; i < 4; i++) await new Promise(resolve => setImmediate(resolve));
  while (timers.size) {
    const [id, fn] = timers.entries().next().value;
    timers.delete(id); fn();
  }
};
const turn = (id, intent, message = "Dạ vâng ạ") => [
  { id: id - 1, role: "user", message: "Tin thử", channel: "messenger" },
  { id, role: "assistant", message, intent, channel: "messenger" }
];
const get = id => document.getElementById(id);

async function main() {
  vm.runInContext(script, context);
  if (liveBase) {
    const waitFor = async predicate => {
      const deadline = Date.now() + 10000;
      while (!predicate()) {
        if (Date.now() > deadline) throw new Error("Timed out waiting for live graph");
        await new Promise(resolve => setTimeout(resolve, 50));
      }
    };
    const chat = async message => {
      const result = await fetch(liveBase + "/api/chat", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ user_id: "graph-live", message, channel: "web_test" })
      });
      assert.equal(result.status, 200);
    };
    try {
      await waitFor(() => !run("state.pollInFlight"));
      await chat("Tính giúp mình 2 SP-A + 1 SP-B");
      await waitFor(() => get("node-product").classList.contains("pass"));
      await chat("Đặt cho mình 2 hộp HOP-01");
      await waitFor(() => get("node-order").classList.contains("pass"));
      assert.ok(get("edge-product-order").classList.contains("active"));
      console.log("Graph live HTTP checks passed");
    } finally {
      if (run("state.polling")) context.togglePolling();
    }
    return;
  }
  if (process.argv.includes("--map")) {
    context.inputs = JSON.parse(fs.readFileSync(0, "utf8"));
    console.log(run("JSON.stringify(inputs.map(mapTurnToFlowPath))"));
    return;
  }
  await flush();
  assert.equal(intervalMs, 2500);
  const branches = [
    ["sticker_greeting", 1, "greeting"],
    ["greeting_smalltalk", 1, "greeting"],
    ["product_catalog", 2, "product"],
    ["hard_pricing_promo_trap", 3, "promotion"],
    ["promo_policy", 3, "promotion"],
    ["order_flow", 4, "order"],
    ["handoff", 5, "staff"],
    ["human_handoff", 5, "staff"],
    ["trap_off_topic", 6, "outside"]
  ];
  for (const [intent, branch, node] of branches) {
    context.input = { intent };
    const flow = JSON.parse(run("JSON.stringify(mapTurnToFlowPath(input))"));
    assert.equal(flow.branch, branch);
    assert.ok(flow.nodes.includes(node));
    assert.equal(flow.edges.length, flow.nodes.length - 1);
    for (const id of flow.nodes) assert.ok(elements.has("node-" + id), id);
    for (const id of flow.edges) assert.ok(elements.has("edge-" + id), id);
  }
  context.input = { intent: "company_qa", userText: "Xin chào shop" };
  assert.equal(run("mapTurnToFlowPath(input).branch"), 1);
  context.input = { intent: "promo_policy", mode_used: "deterministic_guardrail" };
  assert.equal(run("mapTurnToFlowPath(input).branch"), 3);
  context.input = { intent: "company_qa", mode_used: "deterministic_fallback", botText: "Dạ hiện em chưa có thông tin khớp với câu hỏi này ạ." };
  assert.equal(run("mapTurnToFlowPath(input).branch"), 6);
  const bounds = JSON.parse(run("JSON.stringify(FLOW_NODES)"));
  for (const n of bounds) {
    assert.ok(n.x >= 0 && n.y >= 0 && n.x + n.w <= 1440 && n.y + n.h <= 720, n.id);
  }
  feed.a = turn(2, "product_catalog");
  interval(); await flush();
  assert.ok(get("node-product").classList.contains("pass"));
  assert.ok(!get("edge-to-order").classList.contains("active"));
  feed.a.push(...turn(4, "order_flow", "Đã ghi nhận đơn hàng. Nhân viên sẽ liên hệ."));
  interval(); await flush();
  assert.ok(get("node-order").classList.contains("pass"));
  assert.ok(get("node-staff").classList.contains("pass"));
  assert.ok(get("edge-product-order").classList.contains("active"));
  assert.ok(!get("node-recipient").classList.contains("pass"));
  feed.b = turn(6, "handoff");
  let resolveOld;
  delayed = { id: "a", promise: new Promise(resolve => { resolveOld = resolve; }) };
  const oldRequest = context.loadSessionDetail("a", true);
  get("sessionSelect").value = "b";
  await context.onSelectSession();
  resolveOld(response({ messages: feed.a }));
  await oldRequest; await flush();
  assert.equal(run("state.selectedUserId"), "b");
  assert.ok(get("node-staff").classList.contains("pass"));
  assert.ok(!get("node-order").classList.contains("pass"));
  context.togglePolling();
  assert.equal(interval, null);
  context.togglePolling(); await flush();
  assert.equal(typeof interval, "function");
  failNext = true;
  interval(); await flush();
  assert.equal(get("livePill").textContent, "Mất kết nối server");
  interval(); await flush();
  assert.match(get("livePill").textContent, /LIVE/);
  context.setFlowZoom(1.25);
  assert.equal(get("flowSvg").style.width, "125%");
  context.setFlowZoom(2);
  assert.equal(get("flowSvg").style.width, "200%");
  context.setFlowZoom(1);
  assert.equal(get("flowSvg").style.width, "100%");
  console.log("Graph live UI checks passed");
}
main().catch(error => { console.error(error); process.exitCode = 1; });
