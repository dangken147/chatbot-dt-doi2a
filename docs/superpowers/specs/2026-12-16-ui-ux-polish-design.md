# Thiết Kế Nâng Cấp UI/UX Toàn Dự Án (3 Trang Static)

**Ngày:** 2026-12-16  
**Phạm vi:** `static/index.html`, `static/graph.html`, `static/ai_map.html`  
**Trạng thái:** Đã chốt qua `/grill-me` (3 quyết định thiết kế)

---

## 1. Mục tiêu & Lý do
Nâng cấp trải nghiệm sử dụng, khả năng tiếp cận (A11y), phản hồi thao tác và tính nhất quán thị giác trên toàn bộ giao diện quản trị (`static/index.html`, `static/graph.html`, `static/ai_map.html`) theo hướng an toàn tuyệt đối với các bài kiểm thử hồi quy hiện có, chia thành 3 Phase độc lập để bàn giao cho OpenCode thực thi từng bước.

## 2. Phương án đã chọn vs Phương án loại bỏ
- **Đã chọn — Giữ nguyên 3 file HTML hiện tại, nâng cấp UX/A11y/Responsive & đồng bộ token:**
  - *Ưu điểm:* Không phá vỡ đường dẫn `FileResponse` trong `app/main.py`, không làm gãy các pytest kiểm tra chuỗi/ID trực tiếp trên `static/index.html` và `static/graph.html`, OpenCode sửa khu trú từng file an toàn.
  - *Đánh đổi:* `static/index.html` vẫn giữ cấu trúc đơn file (5.616+ dòng) — chấp nhận được để đổi lấy độ an toàn và tốc độ thực thi.
- **Loại bỏ — Tách CSS/JS ra `static/css/` & `static/js/`:** Đòi hỏi cấu hình cache-busting, thêm request và tăng rủi ro lệch diff khi OpenCode sửa trên nhiều file.
- **Loại bỏ — Chỉ vá lỗi tối thiểu hoặc đại tu giao diện mới hoàn toàn:** Thiếu đồng bộ A11y/Responsive/Modern Web Guidance hoặc vượt quá phạm vi cần thiết (ponytail).

## 3. Phạm vi 3 Phase (Goals / Non-Goals / Anti-Goals)
### Goals
1. **Phase 1 — Sửa lỗi tương tác & An toàn dữ liệu:**
   - Sửa lỗi chết sự kiện ở Tab Chính sách (`#policyAccordion` -> `#policyGroupsHost`).
   - Đồng bộ URL hash 2 chiều (`#tab=<tab>` / `#tab=<tab>:<subtab>`) để F5 giữ nguyên tab.
   - Thay toàn bộ 8 lời gọi `confirm()` bằng `<dialog id="confirmModal" closedby="any">` dùng chung, hỗ trợ Promise `confirmDialog(...)`.
   - Thêm cảnh báo `beforeunload` khi có dữ liệu chưa lưu (`promoDirty`, `policyDirty`, `settingsDirty`, `identityDirty`, `companyDirty`, `promptDirty`, `regionDirty`).
   - Vô hiệu hóa nút bấm trong lúc đang gửi API (`saveIdentity`, `saveCompany`, `saveNewPrompt`, `saveQaItem`, `saveSkuItem`, `savePromotions`, `savePolicies`, `saveRegionRules`) chống bấm đúp.
2. **Phase 2 — Phản hồi, A11y & Modern Web Guidance:**
   - Nâng cấp `toast(msg, type)` hỗ trợ phân loại (`info` / `ok` / `warn` / `err`) dùng `popover="manual"` (có fallback `position: fixed`) để nổi trên cả `<dialog>.showModal()`, stack tối đa 4 thông báo, có nút đóng thủ công và live region đọc màn hình.
   - Bổ sung `aria-current="page"` cho `.nav-btn.active`; chuẩn hóa `.subtabs` với `role="tablist"`, `role="tab"`, `aria-selected`, điều hướng phím `ArrowLeft`/`ArrowRight`/`Home`/`End`.
   - Chuyển `#compactSummaryBar` thành nút bấm bàn phím được (`<button type="button">` hoặc `role="button"` + `tabindex="0"` + `aria-expanded` + Enter/Space).
   - Bổ sung `@media (prefers-reduced-motion: reduce)` trong cả 3 file HTML (tắt/làm dịu `livePulse`, `chat-spin`, `animatePacketOnEdge`, transition chuyển động).
   - Áp dụng 2 khuyến nghị từ `modern-web-guidance`: `state.turns.toReversed()` (`static/graph.html:1164`) và `box.replaceChildren()` (`static/index.html:3370`).
3. **Phase 3 — Đồng bộ Token & Responsive 3 trang:**
   - Đồng bộ bộ CSS token (`--text`, `--muted`, `--accent-soft`, font stack) giữa `index.html`, `graph.html`, `ai_map.html`.
   - Khắc phục lỗi touch target `< 44px` trên `#tab-api .btn` ở `pointer: coarse` (`static/index.html:1136`).
   - Sửa chiều cao iframe `#graphFrame` và `#aiMapFrame` để giảm double-scrollbar trên màn hình nhỏ.
   - Bổ sung gợi ý cuộn ngang (scroll fade/indicator) cho thanh `.nav` trên mobile (`<= 960px`).

### Non-Goals & Anti-Goals
- **Không** tách file CSS/JS riêng, không thêm thư viện build/CDN/npm mới (100% vanilla offline).
- **Không** thay đổi payload API backend (`app/*.py`) hay xóa/đổi tên các ID được test kiểm tra (`qaImportModal`, `setVisionModel`, `chatImageFile`, `skuChannelFilter`, `mSkuChannelOnline`, `mSkuChannelOffline`, `skuPromoList`, `btnAddSkuPromo`, `promoDirtyBadge`, `promoAdvancedDetails`, `promoSkuSearch`, `promoTestDirtyWarn`, `promo-acc-summary`, `vision_sku_match`).
- **Không** tạo inline `onclick="...${esc(..."` (vi phạm `test_09_frontend_has_no_inline_esc_xss_event_handlers`).
- **Không** tự động tạo thêm trang demo mới hoặc dữ liệu mẫu vào `data/`.
