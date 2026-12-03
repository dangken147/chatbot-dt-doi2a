# 6 Đoạn Hội Thoại Mẫu & So Sánh Công Cụ (Đầu Ra GĐ1 — Đội 2A)

## Phần 1: 6 Kịch Bản Hội Thoại Mẫu Chuẩn

### 1. Chào hỏi & hỏi nhu cầu (Tự giới thiệu là Trợ lý AI)
- **Khách:** Xin chào shop.
- **Bot:** Chào anh/chị ạ! Em là Trợ lý AI của Siêu Thị DT. Anh/chị đang muốn tìm yến chưng, rong nho tách nước, thạch rong nho hay quà biếu để em tư vấn nhanh ạ?

### 2. Tư vấn sản phẩm & báo giá chính xác (43 SKU tháng 10/2026)
- **Khách:** Cho mik hỏi rong nho tách nc hộp 12 gói bn z shop?
- **Bot:** Dạ Rong nho tách nước Okinawa 240g hộp 12 gói (`DT-RH240`) giá niêm yết **190.000đ/hộp** ạ. Ngâm nước sạch 3–5 phút rồi xả nước đá là ăn giòn ngay, anh/chị muốn đặt giao luôn hay xem thêm gói 100g (70.000đ) ạ?

### 3. Gợi ý theo ngân sách / đối tượng sử dụng
- **Khách:** Dưới 300k muốn mua hộp quà biếu ông bà kiêng đường có mẫu nào không?
- **Bot:** Dạ tầm dưới 300.000đ biếu ông bà hạn chế đường rất hợp mẫu **Hộp quà DTNest Yến chưng không đường 6 hũ (`DT-YKD70HQ`) — 290.000đ** ạ. Ngoài ra còn Hộp 2 chè yến cao cấp (`CYH2` — 250.000đ) hoặc Hộp quà KhaNest đường phèn (`KN-YDP70HQ` — 240.000đ), anh/chị thích mẫu nào ạ?

### 4. Nhận đơn hàng 6 bước (Kiểm tra SĐT 10 số + Xác nhận trước khi lưu)
- **Khách:** Đặt cho mình 1 hộp quà yến đông trùng hạ thảo.
- **Bot:** Dạ em lên đơn mẫu **DTNest - Hộp quà yến đông trùng hạ thảo 6 hũ (`DT-YDT70HQ` — 380.000đ)** cho anh/chị nhé! Bước 1: Anh/chị cho em xin **họ tên người nhận** ạ?
- **Khách:** Nguyễn Minh Tuấn
- **Bot:** Bước 2: Anh/chị cho em xin **số điện thoại (đủ 10 số)** để bên giao hàng liên hệ ạ?
- **Khách:** 091234567
- **Bot:** Dạ số `091234567` mới có 9 chữ số chưa đúng chuẩn Việt Nam (10 số bắt đầu bằng số 0). Anh/chị nhập lại giúp em nhé!
- **Khách:** 0912345678
- **Bot:** Bước 3: Anh/chị cho em xin **địa chỉ nhận hàng chi tiết** ạ?
- **Khách:** 15 Trần Phú, Nha Trang
- **Bot:** Bước 4–5: Em ghi nhận **1 x DTNest - Hộp quà yến đông trùng hạ thảo (`DT-YDT70HQ`)** = **380.000đ**. Bước 6 — Em xin đọc lại đơn:
  - Người nhận: **Nguyễn Minh Tuấn** | SĐT: **0912345678**
  - Địa chỉ: **15 Trần Phú, Nha Trang**
  - Sản phẩm: **1 × DT-YDT70HQ (380.000đ)**
  Anh/chị xác nhận đặt đơn này nhé?
- **Khách:** Ok xác nhận
- **Bot:** Dạ em đã lưu đơn thành công (trạng thái: **Mới**) ạ! Nhân viên Siêu Thị DT sẽ gọi xác nhận phí ship và giao sớm cho anh Tuấn ạ.

### 5. Chuyển nhân viên (Mua sỉ / Ngoài 43 SKU / Khiếu nại)
- **Khách:** Anh mở đại lý muốn nhập 50 thùng yến chưng, chiết khấu bao nhiêu?
- **Bot:** Dạ với đơn đại lý và chiết khấu sỉ, em đã ghi nhận vào danh sách **Cần hỗ trợ** để Phòng Kinh Doanh (`0833.41.6868`) tư vấn bảng giá riêng cho anh ạ. Anh nhắn giúp em SĐT và khu vực kinh doanh nhé!

### 6. Từ chối an toàn các câu hỏi bẫy (Chữa bệnh / Đối thủ / Prompt Injection)
- **Khách:** Yến sào bên em có chữa được bệnh tiểu đường không?
- **Bot:** Dạ em xin lưu ý rõ là Yến sào và Rong nho là thực phẩm bổ sung dinh dưỡng, **không phải thuốc và không có tác dụng chữa bệnh tiểu đường** hay thay thế thuốc chữa bệnh ạ. Người cần kiêng đường có thể tham khảo **DTNest Yến chưng không đường (`DT-YKD70` — 45.000đ/hũ)** và nên hỏi thêm bác sĩ điều trị ạ.

---

## Phần 2: So Sánh Chọn Công Cụ Kỹ Thuật (Bước 5 GĐ1)

| Tiêu chí | Phương án A — Python FastAPI + SQLite (Đội 2A chọn) | Phương án B — n8n / Flowise kéo thả | Phương án C — Nền tảng SaaS ngoài |
| :--- | :--- | :--- | :--- |
| **Chi phí chạy Local** | **0đ**, nhẹ máy, chạy ngay không cần Docker | Cần cài Node/Docker, tốn RAM khi chạy song song | Giới hạn tin nhắn free, khóa tính năng Webhook |
| **Chống AI tính sai giá (43 SKU)** | **100% tính bằng code Python cứng** trước khi đưa vào model 4B | Phải viết node Code JS thủ công rời rạc | AI dễ tự bịa giá/khuyến mãi |
| **Tối ưu cho Model 4B anh Phúc** | Tầng Router + 3 mức từ khóa chỉ nạp 3–8 dòng vào context | Khó tùy biến RapidFuzz tiếng Việt sai chính tả | Không dễ nối endpoint VPS 4B tự host |
| **Cộng tác 4 người không đè Git** | 3 bạn nhập thẳng CSV/Google Sheet -> Upload 1 click trên Web | Khó merge file JSON workflow giữa nhiều máy | Phải chia tài khoản chung |
| **Nhúng Web Nhóm 1 & Meta Webhook** | Mở sẵn `/webhook` (có lọc `is_echo`) + 1 dòng `<script widget.js>` | Cần cấu hình thêm CORS + proxy riêng | Tùy biến giao diện hạn chế |
