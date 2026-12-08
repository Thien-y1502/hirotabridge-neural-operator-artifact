# Lộ trình bài P043 trong phạm vi đã khóa

## Luận điểm trung tâm khả dụng

**Câu hỏi:** khi một nominal integrable Hirota flow đã sẵn có, defect-conditioned learned displacement và một support-based contraction có thể giúp gì trong repeated near-integrable propagation, và tại những shift nào chúng không giúp?

**Loại đóng góp nên tự mô tả:** nghiên cứu trường hợp về operator correction/validity boundary trên một họ Hirota không thứ nguyên đã khai báo; không tự gọi đây là solver replacement, general-purpose hybrid method, quantum method, hay breakthrough theorem.

Điểm đáng bàn nếu CI được xác minh: (i) long-horizon full-map baseline suy giảm trong protocol này, (ii) structured correction thường gần nominal anchor và không cho universal gain, (iii) matched generic residual thắng ở Defect OOD, (iv) gate có lợi trong Compound OOD cụ thể, (v) tangent/tau không cho accuracy contribution ổn định, và (vi) sensitivity accuracy–latency trade-off. Tính mới của chính câu hỏi/đánh giá còn cần PI và editor/reviewer judgment; đây không phải novelty PASS.

## Claim language được phép nếu artifacts xác nhận

- “Trong các mô hình và regimes được kiểm tra, nominal-solver anchoring đi cùng endpoint error thấp hơn các full-map FNO/DeepONet đã so sánh tại (z=2).”
- “Không thấy cải thiện thống kê rõ so với anchor trong ID/Defect; Residual-FNO có error thấp hơn trong Defect OOD.”
- “Gate giảm error của no-gate control trong Compound OOD theo protocol đã khóa; kết quả không chứng minh no-harm hoặc tổng quát hóa cho mọi shift.”
- “Định lý cho khai triển bậc nhất với remainder bậc hai ở fixed Fourier resolution và finite horizon, dưới boundedness/regularity assumptions đã nêu.”
- “Latency số là của implementation/device/batch được đo; centered sensitivity có accuracy tốt hơn nhưng latency lớn hơn.”

## Claim bị cấm với evidence hiện tại

- “HirotaBridge vượt nominal solver / Residual-FNO ở mọi điều kiện.”
- “Neural correction được chứng minh cần thiết vì FNO/DeepONet yếu hơn.”
- “Support gate bảo đảm reliability, uncertainty calibration, safety hoặc giảm error với nghiệm thật trong OOD nói chung.”
- “Derivative/tangent loss làm accuracy tốt hơn.”
- “Tau input mang thêm thông tin vật lý.”
- “Theorem continuum, uniform theo resolution, solver replacement, hoặc speedup (11\times) tại cùng accuracy.”
- “Phương pháp solver-plus-network, derivative-informed learning, hoặc neural operator cho Hirota là mới tổng quát.”
- Bất kỳ con số/CI nào như thực nghiệm đã tái lập khi chỉ có PDF.

## Chuỗi hoàn thiện hữu hạn

1. Thu hồi artifacts nêu trong `06_REPRODUCIBILITY_GAPS.md`; không retrain mặc định.
2. Chạy exact-source/hash audit, recompute Table 6 và paired nested bootstrap; giữ seed/trajectory IDs và negative results.
3. Chỉnh full-model source-jet statement; ghi rõ Eq. (22b) là response regularizer; chỉ gọi theorem là finite-(N), finite-(Z).
4. Chốt novelty wording sau đối chiếu phương pháp với ANI/HMgNO/S-SSFM+FNO và exact-Hirota FNO; giữ novelty tổng quát UNRESOLVED nếu không có khác biệt năng lực kiểm tra được.
5. PI duyệt claim ledger và paper type. Chỉ sau đó chạy venue-fit và submission package checks. Nếu raw data/code không thu hồi được, quyết định bounded rescope hay HOLD; không lấp chỗ trống bằng số mới.

## Thí nghiệm mới có cần không?

Theo overlay v1.1, không bắt buộc retrain cho bài hiện tại. Trước hết chỉ cần audit dữ liệu/run đã tồn tại. Thí nghiệm mới chỉ được mở sau khi PI duyệt scope thay đổi; nếu cần, phải tạo protocol độc lập và test set mới, vì không thể dùng confirmation đã xem để điều chỉnh gate/loss/architecture rồi tiếp tục gọi là confirmation.

