# HRT-P043 HirotaBridge — hồ sơ kiểm toán và bàn giao PI

**Ngày chốt hồ sơ:** 2026-11-04  
**Nguồn chính:** `HirotaBridge.pdf` (25 trang; SHA-256 `F26E1A31E9642ED8EA53B8C407F6813C8BC63952EF85EA4B3DD109B24C4D0814`)  
**Quy trình chi phối:** `Dinh_huong_va_quy_trinh_chot_v1.1.md` (SHA-256 `D389748A3FFA9CA3BFFF82580D12D5B5E326DC26EA4ED4BBEF940F933969FAB0`)

## Quyết định kiểm toán

P043 vẫn là bài đầu theo overlay v1.1. Phạm vi phương trình, câu hỏi và kết quả trong PDF được giữ nguyên. Hồ sơ hiện tại **không đạt cổng khóa kết luận thống kê hoặc nộp bài**: workspace không có mã HirotaBridge, predictions theo seed × trajectory, mã bootstrap, log môi trường, hay tệp kiểm tra lịch sử được overlay nhắc đến. Vì thế kết quả số trong bài chỉ được ghi là **tác giả báo cáo trong PDF**; không phải thực nghiệm đã tái lập trong lượt kiểm toán này.

Lý thuyết có thể chấp nhận **có điều kiện** cho Fourier semidiscretization hữu hạn chiều, miền hữu hạn và các giả định regularity/tube đã nêu. Không có cơ sở để gọi đó là định lý continuum, uniform-in-resolution, hay bảo đảm thay solver. Novelty của một phương pháp tổng quát chưa vượt kiểm toán: solver-correction, derivative-informed learning, Hirota/FNO và các công trình bilinear trong lineage đều có tiền lệ. Câu chuyện khoa học còn có thể bảo vệ nếu là phân tích có giới hạn, giữ nguyên kết quả bất lợi, và đóng kiểm toán thống kê/tái lập.

**Trạng thái:** limited writing/editing có thể tiếp tục theo v1.1; claims/statistical conclusion freeze = HOLD; Q1 readiness = HOLD; venue fit = chưa đánh giá. Đây không phải bảo đảm sẽ được tạp chí Q1 chấp nhận.

## Nội dung gói

- `01_EXECUTIVE_REVIEW.md` — kết luận, claim boundary và điểm cần PI quyết định.
- `02_THEORY_AUDIT.md` — kiểm tra định lý, bilinear/tau, first jet và theory-to-code.
- `03_RESULTS_AND_STATISTICS.md` — Table 6, tương phản âm, phép tính số học và bootstrap gate.
- `04_LITERATURE_AUDIT.md` — truy vấn, 26 công trình gần nhất, mức độ đọc và đối chiếu cơ chế.
- `05_RED_TEAM_REVIEW.md` — hai lượt reviewer-style tách vai trò, không giả làm phản biện độc lập bên ngoài.
- `06_REPRODUCIBILITY_GAPS.md` — artifact cần để đóng gate mà không huấn luyện lại mặc định.
- `07_BOUNDED_PAPER_ROUTE.md` — luận điểm và thí nghiệm/kiểm tra tối thiểu được phép kết luận.
- `08_ARTIFACT_RECOVERY_AND_UPDATED_LITERATURE.md` — lượt truy tìm artifact công khai và cập nhật prior-art gần nhất sau kiểm toán ban đầu.
- `claim_ledger.json`, `gate_state.json`, `source_manifest.json`, `literature_search_log.json` — dữ liệu máy đọc được.
- `table6_transcription.json`, `audit_table6.py`, `table6_arithmetic_audit.json` — bản chép có nguồn và phép tính số học trên số đã làm tròn.

Không đưa PDF bài báo, toàn văn trích xuất, screenshots, dữ liệu hoặc code của nguồn vào ZIP. Mọi URL DOI/arXiv là liên kết nguồn để người dùng truy cập trực tiếp.

## Phạm vi kiểm toán đã thực hiện

Đã đọc PDF địa phương, kiểm tra trực quan trang tiêu đề/phương trình/Table 6, đối chiếu overlay v1.1 và handoff 2026-10-31, xem danh mục ZIP trong workspace, tìm artifact theo tên/nội dung, rà nguồn primary bên ngoài đến ngày ghi trên. Lượt bổ sung đã tra cứu các kho công khai theo tiêu đề/tác giả và đọc method-level bài SC-NO 2026. Đã chạy `audit_table6.py`, chỉ kiểm tra bản chép và số học dẫn xuất. Không chạy huấn luyện, PDE solver, bootstrap, Colab/GPU/QPU hoặc kiểm tra mã mô hình vì các artifact cần thiết không có trong workspace và v1.1 không yêu cầu huấn luyện lại. Tài nguyên máy đã được kiểm kê theo skill; GPU nhìn thấy ở mức quản lý nhưng runtime/framework chưa được xác nhận.

