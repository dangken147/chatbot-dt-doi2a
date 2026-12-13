# Chatbot AI Bán Hàng & Chăm Sóc Khách Hàng — Đội 2A

Hệ thống Chatbot AI tư vấn & chốt đơn tự động trên **Facebook Fanpage (Meta Messenger Webhook)**, đi kèm **Trang Quản Trị Dữ Liệu 5 Phân Hệ** (cho cả đội vận hành không cần sửa code), **Live Execution Graph** trực quan hóa từng bước xử lý thời gian thực, và endpoint headless `POST /api/chat` sẵn sàng tích hợp Website.

> **Trạng thái mặc định (Vỏ rỗng sạch):** Repo chỉ chứa mã nguồn, tệp mẫu `.env.example` và cấu trúc JSON rỗng trong `data/`. Không chứa API Key, Token, hay cơ sở dữ liệu thật (`dt_chatbot.db` tự sinh cục bộ khi chạy và bị chặn bởi `.gitignore`). Thành viên sau khi clone có thể nhập trực tiếp hoặc Import CSV dữ liệu sản phẩm/Q&A ngay trên Trang Quản Trị.

---

## 1. Kiến Trúc Tổng Thể

```text
Khách hàng nhắn Facebook Fanpage (hoặc Web API)
  └─► GET/POST /webhook (Meta Webhook + Chốt chặn bỏ tin is_echo của Page)
        └─► ChatEngine (Python FastAPI + SQLite nội bộ)
              ├── 1. Bộ nhớ hội thoại + Auto-Compact tất định theo ID khách
              ├── 2. Máy trạng thái đặt đơn 6 bước (kiểm tra SĐT 10 số + bắt buộc xác nhận)
              ├── 3. Bộ tính giá cứng theo SKU + giải bẫy khuyến mãi (đọc nóng từ tab Khuyến mãi)
              ├── 4. Guardrail chặn bẫy y tế / đối thủ / ngoài ngành / prompt injection + 4B Verifier
              ├── 5. Phân tầng & khớp từ khóa 3 cấp (Exact -> Expanded -> Related)
              └── 6. LLM OpenAI-compatible (Model 4B / Groq / vLLM) + Tự động dự phòng Offline Hybrid
        ├─► Lưu lịch sử chat bền vững (SQLite chat_messages)
        ├─► Lưu Đơn hàng & Cần hỗ trợ (+ Đồng bộ Google Sheets nếu cấu hình)
        └─► HTTP POST Graph API /me/messages trả lời lại khách trên Messenger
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

- **Trang Quản Trị 5 Phân Hệ:** `http://127.0.0.1:8000`
  - **Context tài liệu:** Cấu hình danh tính thương hiệu, Hồ sơ công ty, quản lý System Prompt có lưu phiên bản + rollback, và thêm/sửa/xóa/Import-Export CSV **Kho Q&A & Từ khóa 3 cấp**.
  - **SKU:** Tìm kiếm, lọc nhóm và thêm/sửa/xóa/Import CSV danh mục sản phẩm trực tiếp vào SQLite nội bộ.
  - **Khuyến mãi:** Bật/tắt cộng dồn (`allow_stacking`), chỉnh `Mua X tặng Y`, `Đơn từ N giảm M`, `Phí ship` và test bẫy ngay tại chỗ.
  - **API & Kết nối:** Điền & lưu nóng cấu hình LLM (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`), Meta Fanpage Webhook, Google Sheets vào `.env` cục bộ; có nút **Test kết nối** và **Giả lập Meta Webhook JSON**.
  - **Lịch sử chat & Live Graph:** Xem hội thoại theo kênh (`Messenger` / `Web API`), nhắn thử trực tiếp, quản lý **Đơn hàng / Cần hỗ trợ**, xem sơ đồ xử lý trực tiếp và chạy **Auto-Eval**.
- **Trang Demo Live Execution Graph độc lập:** `http://127.0.0.1:8000/graph`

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

## 5. Kiểm Thử Tự Động & Lưu Ý Bảo Mật

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

- Các tệp `.env`, `credentials.json`, `*.key`, `*.pem`, `*.db` đã nằm trong `.gitignore` — **tuyệt đối không commit API Key, Page Access Token hoặc dữ liệu khách hàng thật lên GitHub**.
- Khi dùng model nhỏ (`4B`), nên giữ `COMPACT_AFTER_MESSAGES=6` trong `.env` để hội thoại dài không vượt ngữ cảnh.
