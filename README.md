# Chatbot AI Bán Hàng & Chăm Sóc Khách Hàng — Đội 2A

Hệ thống Chatbot AI tư vấn & chốt đơn tự động trên **Facebook Fanpage (Meta Messenger Webhook)**, đi kèm **Trang Quản Trị Dữ Liệu có tab Dashboard BI** (cho cả đội vận hành không cần sửa code), **Live Execution Graph** trực quan hóa từng bước xử lý thời gian thực, và endpoint headless `POST /api/chat` sẵn sàng tích hợp Website.

> **Dữ liệu mẫu sạch tích hợp sẵn (Offline-ready cho VPS DT Lab)**
> Repo đi kèm bộ dữ liệu mẫu sạch `data/seed_products.json` (**43 SKU**) và `data/seed_qa.json` (**126 câu Q&A**), tự động nạp vào SQLite nội bộ khi khởi động lần đầu để chạy demo độc lập trên VPS mà không cần khóa API ngoài. Cơ sở dữ liệu vận hành (`*.db`), khóa riêng và thông tin kết nối cục bộ (`.env`) đều nằm trong `.gitignore`.

---

## 1. Kiến Trúc Tổng Thể (`AgentCore` & Harness Engineering)

```text
Khách hàng nhắn Facebook Fanpage / Zalo Bot / Web API
  └─► FastAPI Webhook & Headless API (/webhook, /webhook/zalo, /api/chat)
        └─► AgentCore (app/agent_core.py — Native Tool-Calling + 5 lớp Harness)
              ├── 1. Pre-Guard & L2 Cache: chặn prompt injection / bẫy sớm, trả nhanh câu lặp (tự hủy đệm khi đổi dữ liệu)
              ├── 2. 8 công cụ tất định (app/agent_tools.py): search_products, get_product_images, quote_cart,
              │      lookup_knowledge, prepare_order_summary, confirm_order (chốt đơn 2 bước), cancel_order, escalate_to_human
              ├── 3. RAG nội bộ 0đ API (app/qa_rag.py): BM25 (từ + bigram) + Vector 256d char 3-5-gram lưu cache SQLite
              ├── 4. Output Verifier & 1-Shot Self-Repair: đối chiếu giá/SKU/quà tặng, chặn cam kết y tế và lỗi lặp từ
              └── 5. Circuit Breaker & Multi-Provider Failover: Primary (FPT Qwen4-35B-A3B) -> Backup (Groq) -> Offline Fallback
        ├─► Lưu hội thoại + trace ẩn SĐT (SQLite chat_messages)
        ├─► Lưu Đơn hàng & Phiếu hỗ trợ (+ Đồng bộ Google Sheets nếu cấu hình)
        └─► Gửi phản hồi + ảnh sản phẩm thật (tối đa 3 ảnh) qua Messenger / Zalo / Web
```

---

## 2. Cài Đặt Lần Đầu Cho Thành Viên (Clone & Chạy Ngay)

**Yêu cầu:** Máy đã cài **Python 3.10+** (khi cài trên Windows nhớ tích chọn `Add python.exe to PATH`).

### Cách 1: Windows (1 chạm — Khuyên dùng)

```powershell
git clone https://github.com/dangken147/chatbot-dt-doi2a.git
cd chatbot-dt-doi2a
```

Sau đó **nhấn đúp `Chay_Chatbot_Local.bat`**. Ở lần chạy đầu tiên, file này sẽ tự động:
1. Tạo tệp `.env` từ `.env.example` (nếu chưa có).
2. Tạo môi trường ảo `.venv` và cài toàn bộ thư viện trong `requirements.txt`.
3. Khởi động server ở cổng `8000` và tự mở trình duyệt.

### Cách 2: macOS / Linux / Chạy thủ công bằng dòng lệnh

```bash
git clone https://github.com/dangken147/chatbot-dt-doi2a.git
cd chatbot-dt-doi2a
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env               # Windows PowerShell: Copy-Item .env.example .env
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### Đường dẫn truy cập sau khi chạy

- **Trang Quản Trị:** `http://127.0.0.1:8000`
  - **Dashboard BI:** Theo dõi AOV, doanh thu & đơn hàng, tỷ lệ bot tự xử lý, độ trễ p50/p95, sản phẩm quan tâm nhiều và biểu đồ theo kênh. Luồng test/eval được ẩn khỏi thống kê vận hành thật.
  - **Context tài liệu:** Cấu hình danh tính thương hiệu, Hồ sơ công ty, quản lý System Prompt có lưu phiên bản + rollback, và thêm/sửa/xóa/Import-Export CSV **Kho Q&A & Từ khóa 3 cấp**.
  - **SKU:** Tìm kiếm, lọc nhóm và thêm/sửa/xóa/Import CSV danh mục sản phẩm trực tiếp vào SQLite nội bộ.
  - **Khuyến mãi:** Bật/tắt cộng dồn (`allow_stacking`), chỉnh `Mua X tặng Y`, `Đơn từ N giảm M`, `Phí ship` và test bẫy ngay tại chỗ.
  - **API & Kết nối:** Điền & lưu nóng cấu hình LLM (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`), Meta Fanpage Webhook, Google Sheets vào `.env` cục bộ; có nút **Test kết nối** và **Giả lập Meta Webhook JSON**.
  - **Lịch sử chat & Live Graph:** Xem hội thoại theo kênh (`Messenger` / `Web API`), nhắn thử trực tiếp, quản lý **Đơn hàng / Cần hỗ trợ**, xem sơ đồ xử lý trực tiếp và chạy **Auto-Eval**.
- **Trang Demo Live Execution Graph độc lập:** `http://127.0.0.1:8000/graph`

### Dashboard React

Tab Dashboard dùng React, Animate UI và Motion. FastAPI phục vụ bản build tại
`static/dashboard-build/`, nên khi chạy chatbot bình thường không cần khởi động
Node.js. Mã nguồn nằm trong `dashboard-ui/`.

Khi sửa giao diện Dashboard, cài Node.js 20.19+ hoặc 22.12+ và chạy:

```powershell
Set-Location dashboard-ui
npm.cmd ci
npm.cmd run build
Set-Location ..
```

Lưu cả `static/dashboard-build/` cùng thay đổi mã nguồn để bản chạy FastAPI
nhận giao diện mới. Các tab quản trị khác tiếp tục dùng HTML/CSS/JavaScript.

---

## 3. Hướng Dẫn Cắm Facebook Fanpage Thật Trong 5 Bước

1. Chạy `Chay_Chatbot_Local.bat` (port `8000`).
2. Chạy `Bat_Tunnel_Fanpage.bat` (dùng `cloudflared`, không cần tài khoản) để lấy URL HTTPS dạng `https://xxxx.trycloudflare.com`.
3. Vào **Meta for Developers** → Chọn App → **Messenger → API Setup**:
   - **Callback URL:** `https://xxxx.trycloudflare.com/webhook`
   - **Verify Token:** Tự đặt chuỗi bất kỳ và điền khớp với `META_VERIFY_TOKEN` trong tab **API & Kết nối**.
   - Bấm **Verify and Save**, sau đó Subscribe trường **`messages`**.
4. Tạo **Page Access Token** cho Fanpage thử nghiệm → dán vào ô `META_PAGE_ACCESS_TOKEN` ở tab **API & Kết nối** → bấm **Lưu cấu hình** → bấm **Test Meta Token**.
5. Dùng tài khoản Facebook khác nhắn tin vào Fanpage → xem tin nhắn và phản hồi tự động xuất hiện ngay trong tab **Lịch sử chat**.

---

## 3B. Kết Nối Zalo Bot Cá Nhân (Bot Platform)

1. Tạo Bot ở `bot.zaloplatforms.com` → lấy **Bot Token** (ảnh chụp màn hình chứa token thì không gửi token qua chat; dán trực tiếp vào ô cấu hình).
2. Chạy `Chay_Chatbot_Local.bat` + `Bat_Tunnel_Fanpage.bat` để có URL HTTPS công khai.
3. Trong tab **API & Kết nối**, mục **C. Zalo Bot cá nhân**:
   - `ZALO_BOT_TOKEN`: Bot Token.
   - `ZALO_BOT_WEBHOOK_SECRET`: chuỗi tự đặt (8–256 ký tự), điền **khớp đúng** ô Secret Token bên trang Bot.
   - `ZALO_BOT_WEBHOOK_URL`: `https://<tunnel>/webhook/zalo`.
   - Bấm **Lưu** → **Test Zalo** (gọi `getMe`) → **Đăng ký Webhook với Zalo** (hoặc dán URL + Secret ở trang quản lý Bot).
4. Nhắn tin cho Bot → phản hồi xuất hiện trong **Lịch sử chat** (kênh `zalo`). Chưa có token thật vẫn test được bằng thẻ **Giả lập Zalo Bot Webhook** (`POST /api/webhook/zalo/simulate`, không gửi tin thật).

> Bảo mật: `.env` đã có sẵn 3 khóa trống `ZALO_BOT_TOKEN`, `ZALO_BOT_WEBHOOK_SECRET`, `ZALO_BOT_WEBHOOK_URL`. Không commit token; server tự bỏ qua tin do chính bot gửi để chống lặp.

---

## 4. Kết Nối Website (Headless API)

Khi cần gắn khung chat trên Website ngoài, gọi đúng 1 endpoint:

```http
POST http://<host>:8000/api/chat
Content-Type: application/json

{
  "user_id": "web_khach_01",
  "message": "Cho mình xem bảng giá sản phẩm",
  "channel": "web"
}
```

---

## 5. Kiểm Thử Tự Động, Đánh Giá RAG (`0đ` API) & Lưu Ý Bảo Mật

```powershell
# 1. Chạy toàn bộ bộ kiểm thử hồi quy offline (cô lập mạng & .env)
$env:LLM_MODE='offline'; .\.venv\Scripts\python.exe -m pytest -q

# 2. Đo định lượng Golden RAG và tìm kiếm sản phẩm (0 API calls)
.\.venv\Scripts\python.exe scripts/eval_rag_retrieval.py

# 3. Thống kê trace vận hành, Verifier & failover đa nhà cung cấp (read-only)
.\.venv\Scripts\python.exe scripts/analyze_traces.py --agent-only

# 4. Xuất bug case từ chat_bug_reports thành khung test hồi quy offline
.\.venv\Scripts\python.exe scripts/export_bug_regression.py --status open --format pytest-stub
```

**Kết quả kiểm thử offline hiện tại:**

| Hạng mục | Kết quả đo thực tế | Công cụ kiểm chứng |
| :--- | :--- | :--- |
| Bộ test hồi quy offline | `280 passed, 0 failed` | `pytest -q` (khóa mạng/API ngoài) |
| Golden Retrieval Eval (`qa_rag` / `lookup_knowledge`) | Recall@3 `100.0%` · Tỷ lệ nhận nhầm `0.0%` | `scripts/eval_rag_retrieval.py` |
| Golden Retrieval Eval (`search_products`) | Recall@1 `100.0%` · Recall@3 `100.0%` · MRR `1.000` | `scripts/eval_rag_retrieval.py` |

- Các tệp `.env`, `credentials.json`, `*.key`, `*.pem`, `*.db` đã nằm trong `.gitignore` — **tuyệt đối không commit API Key, Page Access Token hoặc dữ liệu khách hàng thật lên GitHub**.
- Khi dùng model cỡ nhỏ hoặc muốn giữ ngữ cảnh gọn, nên đặt `COMPACT_AFTER_MESSAGES=6` trong `.env`.

---

## 6. Deploy VPS DT Lab V4.2 — Nhóm 2A

Môi trường VPS DT Lab V4.2 sử dụng cấu hình trong `dtlab/` (`dtlab/Dockerfile`, `dtlab/compose.yaml`), giới hạn tài nguyên container **168 MiB RAM** (`network_mode: none`), cơ sở dữ liệu SQLite bền vững lưu tại `/state/dt_chatbot.db`. Trang web công khai của nhóm: [https://nhom2a.upbase.vn/](https://nhom2a.upbase.vn/).

### Chuẩn bị

- `dtlab/` nằm cùng cấp với `app/`, chứa `Dockerfile` và `compose.yaml` tương thích runtime `dtlab-runtime:py312-1`.
- Dữ liệu mẫu sạch (`43` SKU + `126` Q&A) được tự động nạp từ `data/seed_products.json` và `data/seed_qa.json` khi `/state/dt_chatbot.db` chưa có bảng; không đưa database vận hành hoặc dữ liệu khách hàng thật vào Git.
- Vì container chạy `network_mode: none` (không truy cập Internet ra ngoài), hệ thống tự động vận hành ở chế độ offline fallback sạch (tra giá, khuyến mãi, Q&A RAG, tạo đơn nháp/chốt đơn và Dashboard BI đầy đủ).

### Triển khai và cập nhật trên VPS

Đăng nhập SSH tài khoản nhóm `dtb2a` rồi chạy lần lượt từng lệnh (xác nhận viết hoa `OK` khi hệ thống hỏi; riêng `dt publish` gõ `PUBLIC`):

```text
dt git pull
dt compose build
dt compose up -d
dt health
dt db check
dt publish
```

> **Lưu ý quan trọng của DT Lab V4.2:** Mọi lệnh `dt compose up -d`, `start`, `stop`, `restart`, `down` đều tự động đưa website về trạng thái `PRIVATE`. Luôn chạy `dt publish` (xác nhận `PUBLIC`) ở bước cuối cùng và kiểm tra lại bằng `dt publish status` rồi mở [https://nhom2a.upbase.vn/](https://nhom2a.upbase.vn/) ở tab ẩn danh.

### Kiểm tra, giám sát và bàn giao

```text
dt health
dt db check
dt publish status
dt compose stats
dt compose logs
```

- Khi cần chia sẻ link xem thử riêng tư (hết hạn sau 2 giờ, không mở công khai), dùng `dt review` và đóng lại bằng `dt review close` sau khi hoàn tất.
- Khi có bản sao lưu trước khi nâng cấp schema, dùng `dt db backup` rồi `dt db migrate`.
- Trước khi bàn giao, ghi lại mã commit SHA đang chạy, kết quả `dt health` (`HTTP 200`), trạng thái `dt publish status`, rồi gõ `exit` để thoát phiên SSH.
