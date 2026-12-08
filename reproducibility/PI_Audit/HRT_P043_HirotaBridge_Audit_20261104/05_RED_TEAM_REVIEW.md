# Hai lượt phản biện đối kháng

Đây là hai lượt review nội bộ do cùng tác nhân thực hiện theo hai vai trò độc lập về câu hỏi; không phải phản biện của chuyên gia bên ngoài. Các điểm nêu đều gắn với bằng chứng trong PDF hoặc artifact thiếu, không suy đoán lỗi code.

## Lượt 1 — Reviewer phương pháp/toán/novelty

### Điểm mạnh có căn cứ

- Câu hỏi có phạm vi rõ: nominal integrable Hirota solver đã có; phần finite-defect correction và support reversion phải chứng minh đóng góp gì.
- Model tách nominal flow khỏi ba defect direction, có six-regime confirmation, matched Residual-FNO, centered-sensitivity reference và ablation riêng.
- Manuscript giữ kết quả bất lợi: Residual-FNO thắng ở Defect OOD; tangent loss không cải thiện endpoint; tau không được xác nhận incremental benefit.
- Theorem định lượng rõ assumptions và không tự tuyên bố continuum/uniform-in-resolution.

### Vấn đề chính

1. **Mới tổng quát chưa được chứng minh.** Prior-correction có APHYNITY/ANI/HMgNO/S-SSFM+FNO; FNO đã áp dụng trực tiếp vào Hirota; derivative supervision có nhiều method. Cụm “không có comparator chứa toàn bộ thành phần” không đủ làm lập luận novelty nếu tổ hợp chỉ là ghép module.
2. **Đối chứng không tách từng cơ chế trong so sánh chính.** Residual-FNO bỏ đồng thời defect decomposition, tau, source jet và gate. Ablations tách các module quanh full model, nhưng muốn gán superiority trước Residual-FNO cho một mechanism cụ thể vẫn phải thận trọng.
3. **Gate chứng minh contraction chứ không chứng minh accuracy/no-harm.** Chỉ một shift compound có ablation rõ; defect magnitude không nằm trong feature support.
4. **Theorem chuẩn hóa một perturbation fact tổng quát.** Không có constant uniform theo (N), no continuum transfer, và no theorem trực tiếp về learned predictor ngoài error decomposition có điều kiện.
5. **Source-jet statement dễ bị đọc quá rộng.** Full predictor mất exact PDE first jet khi (gamma<1). Cần đặt ranh giới này ngay cạnh claim, không chỉ limitations.

### Phán quyết reviewer 1

Không đạt novelty pass cho một **general solver-anchored neural operator method** hoặc “breakthrough theorem”. Có thể giữ một contribution hẹp dạng case study/validity analysis nếu số liệu được xác minh và novelty được định vị là câu hỏi/thí nghiệm về ranh giới lợi ích của cấu trúc trong near-integrable Hirota, không phải novelty do tên architecture.

## Lượt 2 — Reviewer thống kê/tái lập/ứng dụng

### Critical blockers

1. Raw predictions/IDs, training seeds, bootstrap implementation và execution logs không có. Không thể xác thực paired intervals, seed × trajectory dependence, test integrity, hay exact estimates.
2. Bốn tỷ lệ marginal CI width anchor/HB gần (sqrt{5}) (2.22–2.28). Đây không phải chứng cứ có bug, nhưng buộc kiểm tra cách nested bootstrap lấy trajectory indices dùng chung qua seed. Không đủ dữ liệu để xác nhận hiện trạng.
3. 95% intervals của Table 6 và timing T4 chỉ source-reported. Phép audit mới kiểm tra 42 mean-in-interval và arithmetic từ số làm tròn.
4. Test là một họ mô hình dimensionless/synthetic, không có calibration cho fiber, measurement data, noise/amplifier, polarization hoặc dimensional mapping. Mọi claim thực nghiệm quang học thật vượt phạm vi.
5. Không thể đánh giá venue/Q1 fit khi reproducibility và novelty gate chưa đóng. Bài tự ghi preprint submitted; không có venue-specific audit trong lượt này.

### Falsifiers cần giữ

- Nếu bootstrap lại không giữ cluster/paired structure, cập nhật CI và mọi claim phụ thuộc CI; không đổi mean để cải thiện kết quả.
- Nếu raw outputs không khớp Table 6, đóng băng kết luận cho đến khi truy nguyên đúng commit/run; không chọn checkpoint/seed mới theo test.
- Nếu correction không hơn anchor ở regime hữu ích hoặc gate không giúp khi support shift được khóa trước, bài chỉ còn là mô tả phương pháp kèm kết quả âm; PI quyết định rescope/drop.
- Nếu thêm defect-shift information vào gate sau khi nhìn test thì đó là phương pháp/experiment mới và cần dữ liệu test độc lập mới.

### Phán quyết reviewer 2

Kết quả hiện tại chưa thể coi là independently verified. Manuscript có thể được chỉnh lý nội bộ, nhưng không khóa kết luận/CI và không nộp từ gói bằng chứng hiện có. Không chạy huấn luyện lại mặc định; bước trước tiên là lấy đúng artifacts lịch sử.

## Delta review sau lượt tra cứu 2026-11-04

Reviewer-style pass sau khi đọc SC-NO (arXiv:2608.29888) làm yếu thêm mọi phát biểu rộng về tính mới của derivative/sensitivity supervision. SC-NO dùng solver-derived Jacobians theo trường đầu vào PDE; P043 dùng tangent theo các hướng defect vô hướng nên hai đối tượng không đồng nhất. Tuy vậy, P043 không được nhận công novelty cho derivative-informed learning, và ablation của chính P043 không cho thấy tangent loss tăng accuracy. SC-NO không đóng vai trò phủ định hoàn toàn một nghiên cứu near-integrable Hirota, nhưng bắt buộc định vị đúng object và giữ kết quả âm.

Phản biện về gate cũng được làm cụ thể hơn: support factor được tạo từ đặc trưng trạng thái/coefficients, còn Defect OOD thay đổi defect magnitude. Nếu gate không nhận defect coordinates, nó không thể nhận biết trượt support theo trục defect đó; Compound OOD có thay đổi base state/equation nên là tình huống khác. Đây là cách đọc phù hợp với thiết kế và các kết quả đã báo cáo, nhưng raw gate values/predictions chưa có nên không khẳng định trực tiếp đây là cơ chế nhân quả đã được xác nhận.

NO-CRED (DOI 10.3390/computation14110267) là một review/framework mới về credibility của neural operators, không phải phương pháp tương đương. Nếu P043 được sửa hoặc nộp lại sau khi review này xuất hiện, cần trích dẫn và tránh trình bày đánh giá đa chiều về credibility nói chung như đóng góp riêng của P043.

**Phán quyết sau delta:** giữ P043 trên roadmap và giữ nhãn `HOLD`; đường bài khả thi nhất vẫn là case study/validity analysis có claim hẹp. Không có bằng chứng mới làm novelty, CI, theory-to-code hoặc Q1-fit chuyển sang PASS.

