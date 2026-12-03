# Chatbot AI Siêu Thị DT — Đội 2A (Upbase Internship)

Hệ thống Chatbot AI tư vấn & bán hàng tự động cho **Siêu Thị DT (Công ty CP DT Food — DT Group)** chạy Local gọn nhẹ bằng **Python FastAPI + SQLite**, thiết kế trọn gói cho cả 3 giai đoạn (`03/12 – 31/12/2026`).

---

## 1. Chạy nhanh trong 5 giây (1-Click)

1. Nhấp đúp file **`Chay_Chatbot_Local.bat`** (hoặc chạy lệnh):
   ```powershell
   D:\Chatbot_DT_Doi2A\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```
2. Trình duyệt tự mở:
   - **Bảng điều khiển Demo & Quản trị (4 tab):** `http://127.0.0.1:8000/`
   - **Trang mô phỏng Web bán hàng Nhóm 1 đã gắn bong bóng chat:** `http://127.0.0.1:8000/shop-demo`

---

## 2. Cấu trúc dự án

```text
D:\Chatbot_DT_Doi2A\
├── app/
│   ├── config.py        # Đọc .env, quản lý chế độ AI (auto/live/offline) & phiên bản prompt
│   ├── database.py      # SQLite nội bộ (43 SKU, Kho QA, Memory 3-5 lượt, Đơn hàng, Cần hỗ trợ)
│   ├── matcher.py       # Router 6 nhánh + Khớp từ khóa 3 mức (Exact -> RapidFuzz -> Tags)
│   ├── pricing.py       # Code tính giá cứng 43 SKU 10/2026 & bẫy khuyến mãi (0% AI tự nhẩm)
│   ├── order_flow.py    # Máy trạng thái nhận đơn 6 bước + kiểm tra SĐT Việt Nam đủ 10 số
│   ├── llm_client.py    # Gọi API Model 4B chuẩn OpenAI (timeout 8s -> tự fallback Offline Hybrid)
│   ├── sheets_sync.py   # Đồng bộ song song Đơn hàng & Cần hỗ trợ lên Google Sheets (nếu cấu hình)
│   ├── engine.py        # Bộ điều phối chính + Trình tự chấm điểm 35+ câu (Đúng / Sai / Nguy hiểm)
│   └── main.py          # FastAPI Server, CORS mở cho Nhóm 1, Meta Messenger Webhook (lọc is_echo)
├── data/
│   ├── products_43sku.json              # Trọn bộ 43 SKU chính xác 100% Bảng giá 10/2026
│   ├── company_profile.json             # Profile 09/2025 + 5 GCN 2027-2028 + 80 ha vs 9,81 ha QUACERT
│   ├── promotions.json                  # Cấu hình khuyến mãi & phí ship
│   ├── qa_knowledge.csv                 # 35 câu hỏi chuẩn 7 chủ đề (mẫu nhập từ Google Sheet)
│   ├── sample_dialogues_6_flows.md      # 6 hội thoại mẫu + Bảng so sánh công cụ GĐ1
│   └── prompts/system_prompt_v1_2026-12-04.txt
├── static/
│   ├── index.html            # Giao diện Demo Chat, Đơn hàng/Hỗ trợ, Kho CSV & Tự chấm 35+ câu
│   ├── widget.js             # Bong bóng chat nhúng 1 dòng cho Website bán hàng Nhóm 1
│   └── shop_nhom1_demo.html  # Trang giả lập Web Nhóm 1
├── tests/test_end_to_end.py  # Bộ kiểm thử tự động pytest
└── Chay_Chatbot_Local.bat
```

---

## 3. Cách cộng tác cho cả 4 thành viên (Không xung đột Git)

- **Trần Nguyễn Hoài Diệu, Phạm Thanh Lâm, Nguyễn Gia Huy** soạn và mở rộng bộ câu hỏi (`50–100` câu) trên **Google Sheet** theo đúng 9 cột của `data/qa_knowledge.csv`.
- Tải Google Sheet dạng `.csv` → mở tab **3. Kho tri thức** tại `http://127.0.0.1:8000/` → bấm **Nạp CSV vào Chatbot**.
- Chuyển sang tab **4. Tự kiểm tra** → bấm **Chạy kiểm tra tự động ngay** để xem báo cáo `Đúng / Sai / Nguy hiểm`.

---

## 4. Hướng dẫn cắm kết nối GĐ2 & GĐ3

### A. Cắm API Model 4B của anh Phúc
Mở file `.env` (tạo từ `.env.example`, tuyệt đối không commit `.env` lên Git) và điền 3 dòng:
```env
LLM_MODE=auto
LLM_BASE_URL=https://endpoint-vps-cua-anh-phuc/v1
LLM_API_KEY=your_api_key_here
LLM_MODEL=qwen-4b
LLM_TIMEOUT_SEC=8
```
Nếu VPS chậm quá `8` giây hoặc lỗi mạng, bot tự chuyển sang **Offline Hybrid** để không bao giờ im ngang.

### B. Gắn vào Website bán hàng của Nhóm 1
Đưa cho Nhóm 1 đúng 1 dòng `<script>` dán trước thẻ `</body>`:
```html
<script src="http://localhost:8000/static/widget.js" data-api="http://localhost:8000/api/chat"></script>
```

### C. Nối Meta Messenger Webhook (Fanpage test)
1. Mở tunnel (Cloudflare Tunnel / ngrok) trỏ về `http://127.0.0.1:8000`.
2. Trên Meta for Developers, dán Callback URL `https://<domain-cua-ban>/webhook` và Verify Token trùng `META_VERIFY_TOKEN` trong `.env`.
3. Điền `META_PAGE_ACCESS_TOKEN` vào `.env`. Hệ thống đã chặn sẵn `is_echo=true` để không bao giờ tự trả lời chính mình.

### D. Đồng bộ Google Sheets Đơn hàng & Cần hỗ trợ
1. Tạo Service Account JSON lưu thành `credentials.json` trong thư mục dự án (đã có trong `.gitignore`).
2. Chia sẻ quyền Editor Google Sheet cho email Service Account, điền `GSHEET_ID=...` vào `.env`.

---

## 5. Chạy kiểm thử tự động

```powershell
D:\Chatbot_DT_Doi2A\.venv\Scripts\python.exe -m pytest D:\Chatbot_DT_Doi2A\tests\test_end_to_end.py -v
```
