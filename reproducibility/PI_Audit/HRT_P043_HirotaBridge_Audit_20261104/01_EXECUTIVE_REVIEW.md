# Kết luận kiểm toán PI

## Một câu kết luận

HirotaBridge có thể tiếp tục như một nghiên cứu trường hợp có kiểm soát về hiệu chỉnh near-integrable Hirota và giới hạn của support-aware reversion; hiện chưa có bằng chứng tái lập tại workspace để khóa các CI/kết luận, và chưa có cơ sở gọi thành phần solver-plus-neural-correction hoặc định lý hiện tại là một phương pháp tổng quát mới.

## Đã đạt được gì

1. **Phạm vi được giữ đúng roadmap.** Overlay v1.1 khóa HirotaBridge (HRT-P043) là bài đầu, giữ họ phương trình không thứ nguyên, ba defect, miền Fourier tuần hoàn, sáu chế độ và kết quả hiện có. Không trộn nhánh QML/neuron lượng tử vào bài này.
2. **PDF là phiên bản khớp overlay.** Tiêu đề trang đầu và metadata PDF khớp tên khoa học dài trong v1.1; dòng running header ngắn ở các trang sau không phải lệch phiên bản. PDF ghi “Preprint submitted to Elsevier”; hồ sơ không suy đoán trạng thái xử lý hiện tại.
3. **Phương trình và biểu diễn bilinear đã được rà trực quan.** Eq. (1) có các hệ số (i) phù hợp với bilinear pair Eq. (6); các đồng nhất thức Eq. (8) và tau periodic reconstruction Eq. (9)–(11) nhất quán đại số theo mô tả.
4. **Định lý được giới hạn đúng.** Lập luận Taylor–Gronwall hợp lý trong không gian Fourier hữu hạn chiều, trên tube bị chặn và thời gian hữu hạn, nếu các giả định Eq. (25) giữ. Kết quả này không cho uniform-in-(N), continuum hay long-range guarantee.
5. **Bản chép Table 6 đã được kiểm tra.** Tất cả 42 trung bình nằm trong khoảng CI đã in. Tỷ số độ rộng CI anchor/HirotaBridge Family/Pulse/Equation/Compound lần lượt là 2.261, 2.224, 2.278, 2.242. Overhead batch-1 tính từ thời gian PDF là 14.097%; centered-sensitivity/HirotaBridge latency là 11.090×. Đây là số học trên PDF đã làm tròn, không phải tái tính dữ liệu.

## Những kết quả trong bài phải giữ cả mặt thuận và bất lợi

- So với full-map FNO/DeepONet, HirotaBridge báo lỗi thấp hơn ở các chế độ xa chân trời huấn luyện; lợi ích này không tách được khỏi nominal solver anchoring.
- So với nominal integrable anchor, ID và Defect không có cải thiện được CI paired xác nhận: chênh lệch báo cáo lần lượt (+0.0031;[-0.0049,0.0122]) và (+0.0042;[-0.0266,0.0352]). Family/Compound bằng nhau ở độ chính xác in bảng.
- So với Residual-FNO cùng solver, HirotaBridge thấp hơn ở Family/Pulse/Equation/Compound theo PDF, chưa phân biệt ở ID, và **thua ở Defect OOD**: (0.3198) so với (0.2673), chênh lệch paired (+0.0523;[0.0108,0.0928]).
- Thành phần gate có bằng chứng ablation rõ nhất trong một regime: bỏ gate làm Compound error tăng từ (0.3431) lên (0.5036), paired diff (-0.1607;[-0.1966,-0.1332]). Kết quả không chứng minh gate giảm error trong mọi OOD.
- Bỏ tangent loss không gây hại theo endpoint metric đã chọn; ID thậm chí tốt hơn nhẹ theo PDF. Tau có điểm ước lượng nhưng CI không chứng minh incremental benefit. Không gán cải thiện endpoint cho hai thành phần này.
- Centered sensitivity có mean error thấp nhất cả sáu chế độ nhưng batch-1 latency cao hơn khoảng 11.09×. Đây không phải speedup ở cùng độ chính xác và không chứng minh lợi thế tổng chi phí của learned method.

## Cổng đang mở

| Cổng | Trạng thái | Bằng chứng/thiếu sót |
|---|---|---|
| Phạm vi P043 | PASS theo overlay | v1.1 khóa câu hỏi và protocol |
| Đọc/đối chiếu nguồn nội bộ | PASS cho PDF và overlay | Hash được ghi; PDF kiểm tra trực quan |
| Lý thuyết semidiscrete | CONDITIONAL PASS | Chỉ fixed Fourier (N), finite horizon, giả định Eq. (25) |
| Tính nhất quán full model–source jet | CẦN DIỄN GIẢI CHÍNH XÁC | Khi (gamma<1), full predictor không còn PDE first jet ở (z=0) |
| Novelty tổng quát | UNRESOLVED / không đạt PASS | Có tiền lệ trực tiếp solver-correction, Hirota-FNO, derivative-informed operator |
| Kết quả/Table 6 | SOURCE-REPORTED ONLY | Không có predictions hay mã để tái sinh |
| Bootstrap/CI | HOLD | Không có raw seed×trajectory table và implementation |
| Code–theory–result alignment | NOT TESTED | Không có source code/checkpoint/config/output |
| Numerical reference convergence | NOT TESTED độc lập | PDF mô tả các kiểm tra, log/tệp không có |
| Chi phí T4 | SOURCE-REPORTED ONLY | Không có timing log/môi trường |
| Q1/venue/submission | HOLD / NOT ASSESSED | Novelty, stats, reproducibility chưa đóng |

## Quyết định làm bài

Không bỏ P043 và không quay lại nhánh neuron lượng tử. Cho phép **chỉnh lý có giới hạn** theo đúng v1.1, với bài được định vị là nghiên cứu trường hợp/đánh giá cơ chế–validity trên một họ Hirota xác định, không tự nhận là một solver-correction paradigm mới. Trước khi khóa abstract/kết luận hoặc nộp, cần thu hồi artifacts hiện có và chạy kiểm toán bootstrap/reproducibility. Nếu không lấy được artifact, phải hạ mọi phát biểu CI thành “as reported in the supplied PDF” và PI cần quyết định có chấp nhận bài dạng case-study/negative-mechanism hay không.

Không có kết luận nào trong hồ sơ này nói kết quả chắc chắn đạt Q1. Novelty search đã khảo sát công trình gần nhất nhưng chưa đóng tương đương đầy đủ cho gate/support mechanism; do đó không ghi `SURVIVES_DOCUMENTED_SEARCH_BOUNDARY` hoặc `PROVEN_NOVEL`.

