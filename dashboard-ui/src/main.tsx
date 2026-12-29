import { useState } from "react";
import { createRoot } from "react-dom/client";
import { motion } from "motion/react";
import { ease, ReducedMotionConfig, useShouldReduceMotion } from "@animate-ui/react/utils/motion";
import "./style.css";

type Order = { id: number; created_at: string; product_name: string; total_price: number; status: string };
type Summary = {
  start: string; end: string; exclude_test?: boolean;
  users: number; orders: number; active_orders?: number; confirmed_orders: number;
  order_value: number; avg_order_value?: number | null; conversion: number | null;
  deltas?: {
    order_value_pct: number | null;
    orders_pct: number | null;
    users_pct: number | null;
    conversion_pp: number | null;
  };
  avg_latency_ms: number | null; p50_latency_ms?: number | null; p95_latency_ms?: number | null;
  slow_reply_rate?: number | null; ai_containment_rate?: number | null;
  pending_support: number; new_support_in_period?: number; open_bug_reports?: number;
  daily: { date: string; messages: number; order_value: number }[];
  channels: { channel: string; users: number; converted: number; order_value?: number }[];
  products: { sku: string; name: string; quantity: number; value: number }[];
  statuses: Record<string, number>; recent_orders: Order[];
};
declare global {
  interface Window {
    dashboardReactRender?: (data: Summary | null, error?: string) => void;
    _pendingDashboard?: { data: Summary | null; error?: string } | null;
    loadDashboard: () => void;
    switchTab: (tab: string, subtab?: string) => void;
  }
}
const number = (n: number) => n.toLocaleString("vi-VN");
const money = (n: number) => number(n) + "đ";
const percent = (n: number | null | undefined) => n == null ? "—" : number(n) + "%";
const seconds = (ms: number | null | undefined) => ms == null ? "—" : (ms / 1000).toLocaleString("vi-VN", { minimumFractionDigits: 1, maximumFractionDigits: 1 }) + "s";
const shortDate = (iso: string) => {
  const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(iso || "");
  return m ? `${m[3]}/${m[2]}/${m[1]}` : iso;
};
const channelName = (c: string) => ({ messenger: "Messenger", zalo: "Zalo", web: "Web API" })[c] || c;
const empty = <div className="dash-empty">Chưa có dữ liệu.</div>;

function DeltaBadge({ value, suffix = "%" }: { value: number | null | undefined; suffix?: string }) {
  if (value == null) return null;
  const cls = value > 0 ? "up" : value < 0 ? "down" : "flat";
  const sign = value > 0 ? "+" : "";
  return <span className={"dash-delta " + cls} title="So với kỳ trước">{sign}{number(value)}{suffix}</span>;
}
const iconPaths = {
  value: "M3 6h18v12H3z M3 10h18 M7 15h3",
  orders: "M3 7l9-4 9 4v10l-9 4-9-4z M3 7l9 4 9-4 M12 11v10",
  users: "M16 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2 M10 11a4 4 0 1 0 0-8 4 4 0 0 0 0 8 M20 21v-2a4 4 0 0 0-3-3.9 M16 3.1a4 4 0 0 1 0 7.8",
  conversion: "M4 19l6-6 4 4 6-10 M14 7h6v6"
};
function DashIcon({ kind }: { kind: keyof typeof iconPaths }) {
  return <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7"
    strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={iconPaths[kind]} /></svg>;
}
function statusClass(status: string) {
  if (status === "Hoàn tất" || status === "Đã xác nhận") return "success";
  if (status === "Đang giao") return "info";
  if (status === "Hủy") return "danger";
  return "pending";
}
function StatusBadge({ status }: { status: string }) {
  return <span className={"dash-status " + statusClass(status)}>{status}</span>;
}

function Trend({ data }: { data: Summary }) {
  const [metric, setMetric] = useState<"order_value" | "messages">("order_value");
  const [selected, setSelected] = useState<number | null>(null);
  const reduce = useShouldReduceMotion();
  const rows = data.daily;
  const max = Math.max(1, ...rows.map(r => r[metric]));
  const x = (i: number) => 85 + (rows.length === 1 ? 260 : i * 490 / (rows.length - 1));
  const y = (v: number) => 150 - 125 * v / max;
  const points = rows.map((r, i) => x(i) + "," + y(r[metric])).join(" ");
  const high = Math.max(...rows.map(r => r[metric]));
  const active = selected == null ? null : rows[selected];
  const compact = (n: number) => n.toLocaleString("vi-VN", { notation: "compact", maximumFractionDigits: 1 });
  return <article className="dash-card dash-trend">
    <div className="dash-toolbar" style={{ justifyContent: "space-between" }}>
      <h2>Xu hướng theo ngày</h2>
      <select aria-label="Chỉ số biểu đồ" value={metric} onChange={e => setMetric(e.target.value as typeof metric)}>
        <option value="order_value">Giá trị đơn</option><option value="messages">Tin khách</option>
      </select>
    </div>
    <svg className="dash-chart" viewBox="0 0 600 185" role="img" aria-label="Xu hướng theo ngày">
      {Array.from({ length: 5 }, (_, i) => <g key={i}>
        <line x1="85" x2="575" y1={150-i*31.25} y2={150-i*31.25} stroke="var(--border)" strokeDasharray={i ? "3 4" : undefined} />
        <text x="77" y={154-i*31.25} textAnchor="end">{compact(max*i/4)}</text>
      </g>)}
      {rows.length > 1 && <motion.polyline key={metric + data.start} points={points} fill="none" stroke="var(--accent)"
        strokeWidth="3" strokeLinejoin="round" initial={reduce ? false : { pathLength: 0 }}
        animate={{ pathLength: 1 }} transition={{ duration: 1.25, ease: ease.out }} />}
      {rows.map((r, i) => <g key={r.date}>
        <motion.circle key={metric + r.date} cx={x(i)} cy={y(r[metric])} r={selected === i ? 6 : 4} fill="var(--accent)"
          onMouseEnter={() => setSelected(i)} onClick={() => setSelected(i)}
          initial={reduce ? false : { opacity: 0 }} animate={{ opacity: 1 }}
          transition={{ duration: .25, delay: reduce ? 0 : 1.05 * i / Math.max(1, rows.length-1) }}>
          <title>{r.date + " · " + (metric === "order_value" ? money(r[metric]) : number(r[metric]))}</title>
        </motion.circle>
        {(rows.length <= 7 || i === 0 || i === rows.length-1 || (i % 6 === 0 && i < rows.length-3)) &&
          <text x={x(i)} y="174" textAnchor="middle">{r.date.slice(8,10) + "/" + r.date.slice(5,7)}</text>}
      </g>)}
      {active && selected != null && <line x1={x(selected)} x2={x(selected)} y1="20" y2="150" stroke="var(--accent)" strokeDasharray="4 4" pointerEvents="none" />}
    </svg>
    <div className="dash-chart-footer">
      <span className="dash-note">Cao nhất: {metric === "order_value" ? money(high) : number(high)}</span>
      <select aria-label="Xem chi tiết theo ngày" value={selected ?? ""} onChange={e => setSelected(e.target.value === "" ? null : Number(e.target.value))}>
        <option value="">Chọn ngày</option>{rows.map((r,i) => <option key={r.date} value={i}>{shortDate(r.date)}</option>)}
      </select>
    </div>
    {active && <div className="dash-chart-detail" aria-live="polite">{shortDate(active.date)} · <strong>{metric === "order_value" ? money(active[metric]) : number(active[metric])}</strong></div>}
  </article>;
}

function Dashboard({ data }: { data: Summary }) {
  const reduce = useShouldReduceMotion();
  const [prodSort, setProdSort] = useState<"value" | "quantity">("value");
  const sortedProducts = [...data.products].sort((a, b) =>
    prodSort === "quantity" ? (b.quantity - a.quantity || b.value - a.value) : (b.value - a.value || b.quantity - a.quantity)
  );
  const d = data.deltas;
  const cards: {
    icon: keyof typeof iconPaths;
    label: string;
    value: number | null;
    suffix?: string;
    delta?: number | null;
    deltaSuffix?: string;
    note?: string;
  }[] = [
    {
      icon: "value",
      label: "Giá trị đơn",
      value: data.order_value,
      suffix: "đ",
      delta: d?.order_value_pct,
      note: data.avg_order_value != null ? `TB ${money(data.avg_order_value)}/đơn` : "Không tính đơn hủy"
    },
    {
      icon: "orders",
      label: "Đơn hàng",
      value: data.orders,
      delta: d?.orders_pct,
      note: number(data.confirmed_orders) + " đã xác nhận"
    },
    {
      icon: "users",
      label: "Khách nhắn tin",
      value: data.users,
      delta: d?.users_pct
    },
    {
      icon: "conversion",
      label: "Tỷ lệ chuyển đổi",
      value: data.conversion,
      suffix: "%",
      delta: d?.conversion_pp,
      deltaSuffix: " đ%",
      note: "Khách chốt / tổng khách"
    }
  ];
  const openOrders = () => window.switchTab("history", "orders");
  const openBugs = () => window.switchTab("history", "bugs");
  return <>
    <div className="dash-period">{shortDate(data.start)} – {shortDate(data.end)}{data.exclude_test ? " · Đã ẩn luồng test" : ""}</div>
    <div className="dash-grid">{cards.map(c => <article className="dash-card" key={c.label}>
      <div className="dash-kpi-head"><div className="dash-label">{c.label}</div><span className={"dash-kpi-icon " + c.icon}><DashIcon kind={c.icon} /></span></div>
      <div className="dash-value-row">
        <div className="dash-value">{c.value == null ? "—" : number(c.value) + (c.suffix || "")}</div>
        <DeltaBadge value={c.delta} suffix={c.deltaSuffix} />
      </div>
      {c.note && <div className="dash-note">{c.note}</div>}
    </article>)}</div>
    <div className="dash-panels">
      <Trend data={data} />
      <article className="dash-card dash-channel"><h2>Hiệu quả theo kênh</h2>
        {data.channels.length ? data.channels.map((c, i) => <div className="dash-row" key={c.channel}>
          <div style={{ flex: 1, minWidth: 0 }}><strong>{channelName(c.channel)}</strong>
            <div className="dash-bar"><motion.span style={{ originX: 0 }}
              initial={reduce ? false : { scaleX: 0 }} animate={{ scaleX: data.users ? c.users/data.users : 0 }}
              transition={{ duration: .95, ease: ease.out, delay: reduce ? 0 : .2 + i * .18 }} /></div>
          </div>
          <div className="dash-channel-numbers">
            <strong>{money(c.order_value ?? 0)}</strong>
            <span>{percent(c.users ? Math.round(1000*c.converted/c.users)/10 : null)} chốt · {number(c.users)} khách</span>
          </div>
        </div>) : empty}
      </article>
      <article className="dash-card">
        <div className="dash-toolbar" style={{ justifyContent: "space-between", marginBottom: 4 }}>
          <h2 style={{ margin: 0 }}>Top sản phẩm</h2>
          <select aria-label="Sắp xếp top sản phẩm" value={prodSort} onChange={e => setProdSort(e.target.value as typeof prodSort)}>
            <option value="value">Doanh thu</option><option value="quantity">Số lượng</option>
          </select>
        </div>
        {sortedProducts.length ? sortedProducts.map(p => <div className="dash-row" key={p.sku}>
          <div><strong>{p.name}</strong><div className="dash-note">{p.sku}</div></div>
          <div className="dash-channel-numbers"><strong>{money(p.value)}</strong><span>{number(p.quantity)} sp</span></div>
        </div>) : empty}
      </article>
      <article className="dash-card"><h2>Trạng thái đơn hàng</h2>
        {Object.keys(data.statuses).length ? Object.entries(data.statuses).map(([s,n]) =>
          <div className="dash-row dash-row-link" key={s} role="button" tabIndex={0} onClick={openOrders}
            onKeyDown={e => (e.key === "Enter" || e.key === " ") && openOrders()}>
            <StatusBadge status={s} /><strong>{number(n)}</strong>
          </div>) : empty}
      </article>
      <article className="dash-card"><h2>Vận hành chatbot</h2>
        <div className="dash-row"><span>AI tự xử lý</span><strong>{percent(data.ai_containment_rate)}</strong></div>
        <div className="dash-row"><span>Phản hồi trung vị (p50)</span>
          <div className="dash-channel-numbers">
            <strong>{seconds(data.p50_latency_ms ?? data.avg_latency_ms)}</strong>
            {data.p95_latency_ms != null && <span>p95: {seconds(data.p95_latency_ms)}</span>}
          </div>
        </div>
        <div className="dash-row dash-row-link" role="button" tabIndex={0} onClick={openOrders}
          onKeyDown={e => (e.key === "Enter" || e.key === " ") && openOrders()}>
          <span>Phiếu hỗ trợ chờ</span>
          <div className="dash-channel-numbers">
            <strong>{number(data.pending_support)}</strong>
            <span>{data.new_support_in_period ? `+${number(data.new_support_in_period)} trong kỳ` : "tồn hiện tại"}</span>
          </div>
        </div>
        {data.open_bug_reports != null && (
          <div className="dash-row dash-row-link" role="button" tabIndex={0} onClick={openBugs}
            onKeyDown={e => (e.key === "Enter" || e.key === " ") && openBugs()}>
            <span>Case lỗi đang mở</span><strong>{number(data.open_bug_reports)}</strong>
          </div>
        )}
        <button type="button" className="btn dash-action-btn" onClick={openOrders}>Mở đơn &amp; hỗ trợ</button>
      </article>
      <article className="dash-card"><h2>Đơn gần đây</h2>
        {data.recent_orders.length ? data.recent_orders.map(o => <div className="dash-row dash-row-link" key={o.id}
          role="button" tabIndex={0} onClick={openOrders}
          onKeyDown={e => (e.key === "Enter" || e.key === " ") && openOrders()}>
          <div><strong>Đơn #{o.id}</strong> · {o.product_name}<div className="dash-note">{o.created_at}</div></div>
          <div style={{ textAlign: "right" }}><strong>{money(o.total_price)}</strong><div><StatusBadge status={o.status} /></div></div>
        </div>) : empty}
      </article>
    </div>
  </>;
}

const element = document.getElementById("dashContent");
if (element) {
  const root = createRoot(element);
  let revision = 0;
  const render = (data: Summary | null, error?: string) => {
    root.render(<ReducedMotionConfig>
      {data ? <Dashboard key={++revision} data={data} /> : <div className="dash-empty">Không tải được dashboard. {error}
        {" "}<button className="btn" onClick={() => window.loadDashboard()}>Thử lại</button></div>}
    </ReducedMotionConfig>);
  };
  window.dashboardReactRender = render;
  if (window._pendingDashboard) {
    const pending = window._pendingDashboard;
    window._pendingDashboard = null;
    render(pending.data, pending.error);
  } else if (document.getElementById("tab-dashboard")?.classList.contains("active")) {
    window.loadDashboard();
  }
}
