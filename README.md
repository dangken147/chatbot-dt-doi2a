# Chatbot AI DT Food — Đội 2A (Upbase × Duy Trang / DT Group)

Hệ thống Chatbot AI tư vấn & chốt đơn tự động trên **Facebook Fanpage (Meta Messenger Webhook)**, đi kèm **Trang Quản Trị Dữ Liệu 5 Phân Hệ** (cho cả đội `4` người vận hành không cần sửa code) và endpoint headless `POST /api/chat` sẵn sàng kết nối Website Nhóm 1 khi cần (ngày `29/12`).

---

## 1. Kiến Trúc Tổng Thể (Khớp 100% Sơ Đồ Luồng Anh Nhật)

```text
Khách hàng nhắn Facebook Fanpage
  └─► GET/POST /webhook (Meta Webhook + Chốt chặn If bỏ tin is_echo của Page)
        └─► ChatEngine (Python FastAPI + SQLite nội bộ)
              ├── 1. Bộ nhớ hội thoại theo ID khách (giữ 5 lượt gần nhất cho model 4B)
              ├── 2. Máy trạng thái đặt đơn 6 bước (kiểm tra SĐT 10 số + bắt buộc xác nhận)
              ├── 3. Bộ tính giá cứng 43 SKU + giải bẫy khuyến mãi (đọc nóng từ tab Khuyến mãi)
              ├── 4. Guardrail chặn bẫy y tế / đối thủ / ngoài ngành / prompt injection
              ├── 5. Phân tầng & khớp từ khóa 3 cấp (Exact -> Expanded -> Related)
              └── 6. Model 4B (API anh Phúc/anh Nhật) + Tự động dự phòng Offline Hybrid
        ├─► Lưu lịch sử chat bền vững (SQLite chat_messages)
        ├─► Lưu Đơn hàng & Cần hỗ trợ (+ Đồng bộ Google Sheets nếu cấu hình)
        └─► HTTP POST Graph API /me/messages trả lời lại khách trên Messenger
```

---

## 2. Chạy Hệ Thống Trong 1 Chạm

1. **Chạy server local + Trang Quản Trị:**
   - Nhấn đúp `Chay_Chatbot_Local.bat` hoặc chạy:
     ```powershell
     .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
     ```
   - Mở trình duyệt: **`http://127.0.0.1:8000`**
2. **Mở 5 phân hệ trong Trang Quản Trị:**
   - **Context tài liệu:** Đổi tên thương hiệu & văn phong trong `5` giây (mặc định `DT Food — Yến sào Duy Trang`), chỉnh Hồ sơ công ty (`80 ha` Ninh Hòa vs `9,81 ha` QUACERT, `5` GCN), quản lý System Prompt có lưu phiên bản theo ngày + rollback, và thêm/sửa/xóa/Import-Export CSV **Kho Q&A & Từ khóa `3` cấp**.
   - **SKU (`43` mã):** Tìm kiếm, lọc nhóm và thêm/sửa/xóa trực tiếp vào SQLite nội bộ.
   - **Khuyến mãi:** Bật/tắt cộng dồn (`allow_stacking`), chỉnh `Mua X tặng Y`, `Đơn từ N giảm M`, `Phí ship` và bấm test bẫy ngay tại chỗ.
   - **API & Kết nối:** Điền & lưu nóng cấu hình Model `4B`, Meta Fanpage Webhook, Google Sheet vào `.env` local (đã ẩn key và chặn commit Git), bấm **Test kết nối** hoặc **Giả lập Meta Webhook JSON**.
   - **Lịch sử chat:** Xem toàn bộ hội thoại khách hàng theo kênh (`Messenger` / `Web API`), nhắn thử trực tiếp như khách Fanpage, quản lý **Đơn hàng / Cần hỗ trợ** và chạy **Auto-Eval `35+` câu**.

---

## 3. Hướng Dẫn Cắm Facebook Fanpage Thật Trong 5 Bước

1. Chạy `Chay_Chatbot_Local.bat` (port `8000`).
2. Chạy `Bat_Tunnel_Fanpage.bat` (dùng `cloudflared`, không cần tài khoản) để lấy URL HTTPS dạng `https://xxxx.trycloudflare.com`.
3. Vào **Meta for Developers** → Chọn App → **Messenger → API Setup**:
   - **Callback URL:** `https://xxxx.trycloudflare.com/webhook`
   - **Verify Token:** Khớp với `META_VERIFY_TOKEN` trong tab **API & Kết nối** (mặc định `dt_doi2a_verify_2026`).
   - Bấm **Verify and Save**, sau đó Subscribe trường **`messages`**.
4. Tạo **Page Access Token** cho Fanpage thử nghiệm → dán vào ô `META_PAGE_ACCESS_TOKEN` ở tab **API & Kết nối** → bấm **Lưu cấu hình** → bấm **Test Meta Token**.
5. Dùng nick Facebook khác nhắn tin vào Fanpage → xem tin nhắn và phản hồi tự động xuất hiện ngay trong tab **Lịch sử chat**.

---

## 4. Kết Nối Website Nhóm 1 (Bước Mở Rộng Ngày 29/12)

Đội 2A **không** dựng website thương mại điện tử. Khi Nhóm 1 cần gắn form chat trên website của họ, chỉ cần gọi đúng `1` API:

```http
POST http://<host>:8000/api/chat
Content-Type: application/json

{
  "user_id": "web_khach_01",
  "message": "Giá sữa yến trẻ em bao nhiêu?",
  "channel": "web"
}
```

---

## 5. Chạy Kiểm Thử Tự Động & Bảo Mật Trước Demo `31/12`

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

- File `.env` và `credentials.json` đã nằm trong `.gitignore`, **không bao giờ đẩy API Key / Page Token lên GitHub**.
- Trước buổi Demo `31/12`, vào tab **Lịch sử chat → Đơn hàng** xóa các đơn thử nghiệm dư thừa nếu cần.
