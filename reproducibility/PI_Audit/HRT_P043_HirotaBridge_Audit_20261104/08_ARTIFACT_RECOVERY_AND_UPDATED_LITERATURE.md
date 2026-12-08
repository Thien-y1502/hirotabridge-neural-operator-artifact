# Lượt tiếp tục: artifact công khai, prior-art mới và bước tiếp theo

**Ngày kiểm tra:** 2026-11-04  
**Paper:** HRT-P043 / HirotaBridge  
**Mục tiêu:** quay lại lộ trình P043 theo overlay v1.1; không chuyển sang nhánh quantum-neuron.

## 1. Kết quả truy tìm artifact

### Workspace

Đã rà danh sách file, nội dung có thể tìm bằng `rg`, mục lục các ZIP hiện có và thư mục audit. Workspace có PDF HirotaBridge, overlay v1.1, handoff và các notebook/artefact của nhánh khác. Không tìm thấy mã train/inference/data-generation P043, prediction/error matrix seed × trajectory, checkpoint P043, split/config/environment manifest, bootstrap script/output, convergence log, hoặc timing log. Checkpoint trong `research_phase2` thuộc nghiên cứu quantum khác nên không được dùng thay thế.

### Nguồn công khai

| Truy vấn | Kết quả | Giới hạn diễn giải |
|---|---|---|
| Tìm kiếm web theo tiêu đề đầy đủ và biến thể “HirotaBridge”, “Solver-Anchored Neural Operators” + tác giả | Không thấy bài P043, kho mã hay phụ lục khớp tiêu đề | Không chứng minh các tài sản không tồn tại; bản thảo ghi “Preprint submitted to Elsevier” và có thể chưa công khai |
| GitHub REST repository search: `"HirotaBridge"`, `"Bilinear Neural Network Library"`, `hirota bilinear neural network Nguyen Minh Tuan` | 0 repository result cho từng truy vấn | Đây là tìm tên repository; không phải GitHub code search toàn văn |
| Crossref title query cho tiêu đề bài | Không có bản ghi P043 trong các kết quả hiển thị | Truy vấn title-search không đủ để xác nhận trạng thái xử lý ở Elsevier |
| ORCID public works endpoint | HTTP 403 | Không tính là kết quả âm |
| Semantic Scholar search endpoint | HTTP 429 | Không tính là kết quả âm |
| Tìm trong PDF bản thảo các mục code/data/repository/supplement | Không thấy tuyên bố truy cập mã hoặc dữ liệu trong phần chữ trích xuất | Chỉ mô tả bản PDF địa phương; trạng thái hồ sơ nộp không được truy cập |

Kết luận đúng mức: **không thu hồi được artifact qua các nguồn đã kiểm tra**. Trạng thái là `NOT_FOUND_WITHIN_SEARCH_BOUNDARY`, không phải `DOES_NOT_EXIST`. Không có thư/email nào được gửi.

## 2. Cập nhật prior-art quan trọng

### Sensitivity-Constrained Neural Operators (SC-NO)

[Behroozi et al., arXiv:2608.29888](https://arxiv.org/abs/2608.29888), đăng ngày 2026-08-30, đã được đọc ở mức phương pháp. SC-NO bổ sung loss khớp Jacobian do solver cung cấp giữa đầu vào PDE dạng trường và nghiệm; để giảm chi phí, họ lấy mẫu các hàng Jacobian, dùng automatic differentiation hoặc discrete adjoints, và báo cáo forward, inverse, rollout cùng chi phí. Bài nêu rõ mục tiêu là chiến lược huấn luyện dùng trên nhiều kiến trúc operator, không phải kiến trúc operator mới.

Đối tượng đạo hàm không trùng hẳn P043: SC-NO học ∂u/∂p theo các trường đầu vào PDE có nhiều bậc tự do; P043 Eq. (22b) dùng centered finite-difference tangent của response branch theo ba hướng defect vô hướng tại defect bằng không. Vì vậy:

- Phát biểu rộng “đạo hàm/tangent supervision cho neural operators là mới” bị bác bỏ.
- Riêng cách tham số hóa tangent theo defect của P043 còn khác về biến và bài toán, nhưng phải được so với các phương pháp derivative-informed khác ở đúng object/target; khác object tự nó chưa đủ chứng minh đóng góp mới.
- P043 đã có derivative-informed FNO control dùng cùng tangent targets. Theo PDF, bỏ tangent loss không làm giảm accuracy endpoint và ID tốt hơn nhẹ. Không được nhận tangent supervision là nguồn tăng accuracy.

### NO-CRED và độ tin cậy của operator

[Sanjalawe et al., “From Fast Surrogates to Credible Solvers”](https://doi.org/10.3390/computation14110267) giới thiệu khung NO-CRED về verification, physical fidelity, validation, uncertainty, shift, cost và reproducibility. Đây là khung đánh giá chung, không phải phương pháp correction cho Hirota. Bài chỉ mới xuất hiện trong tìm kiếm hiện tại; trang publisher bị giới hạn khi mở toàn văn, nên cần kiểm tra lại metadata/version nếu P043 được sửa hoặc nộp lại sau mốc này.

## 3. Kế thừa Bilinear của nhóm

Các nguồn publisher xác nhận dòng BNNM gần đây gồm [HSI (2025), Tuan & Son](https://link.springer.com/article/10.1007/s40819-025-01933-7), [breaking-soliton bậc sáu (2026)](https://accscience.com/journal/IJOCTA/16/2/10.36922/IJOCTA025510233), [Benney–Luke bậc sáu (2026)](https://journal.hep.com.cn/ijocta/EN/10.36922/IJOCTA025460203) và [AKNS kết hợp BNNM/PINN (2026)](https://www.sciencedirect.com/science/article/pii/S2772415826000088). Những bài này xây dựng/khảo sát nghiệm của từng phương trình bằng Hirota-BNNM hoặc PINN. P043 học propagation map quanh một nominal solver dưới perturbation coefficients; đó là đối tượng nghiên cứu khác và là sự tiếp nối hợp lệ của nền Bilinear, miễn là manuscript phân biệt rõ mục tiêu, code, dữ liệu và claim.

## 4. Kết luận red-team đã cập nhật

P043 vẫn là paper đầu theo overlay v1.1; không đổi thứ tự roadmap. Tuy nhiên, hồ sơ hiện **chưa qua gate kết quả, thống kê, code-theory alignment hoặc novelty tổng quát**. Trục có thể bảo vệ vẫn hẹp: nghiên cứu trường hợp về defect-conditioned correction và support-aware reversion quanh một solver Hirota xác định, cùng các điều kiện mà correction không cải thiện nominal anchor. Không gọi đây là neural-operator paradigm mới, định lý continuum, bảo đảm no-harm, hay phương án vượt solver.

Kết quả Table 6 vẫn chỉ là số tác giả báo cáo trong PDF. Việc rà công khai không tạo thêm prediction, CI, checkpoint hoặc execution log. Gói hiện tại không có cơ sở gọi Q1-ready.

## 5. Bước đóng gate tiếp theo

1. Thu hồi từ nhóm tác giả đúng bản frozen source/commit, split và config hashes, prediction/error table có `method × regime × seed × trajectory_id × z`, solver/reference logs, bootstrap code/output và raw timing records. Không cần retrain nếu provenance và dữ liệu hiện có hợp lệ.
2. Đối chiếu same-trajectory nesting và paired bootstrap theo contract; kiểm tra các CI Table 6 trước khi dùng ngôn ngữ suy luận. Giữ trung bình đã in; chỉ sửa interval/kết luận nếu tái tính cho thấy cần.
3. Map source code với Eq. (13), (17), (21), (22b), đặc biệt distinction giữa source jet của response branch và first jet của full predictor khi support gate nhỏ hơn 1.
4. Nếu artifact gốc không tồn tại/không có provenance, mọi phép chạy mới phải được gọi là **independent reproduction/new experiment**, không được trình bày như xác nhận lại kết quả gốc. Khi đó cần đóng một contract mới trước khi train và giữ nguyên P043 làm đối chiếu source-reported.

## 6. Tài nguyên thực thi tại thời điểm kiểm tra

Detector của skill `get-available-resources` v1.5 quan sát thấy 24 logical CPU và một NVIDIA RTX A2000 Laptop GPU với 8 GB VRAM ở mức management query. RAM khả dụng/giới hạn tiến trình không xác định; CUDA/framework runtime và quyền truy cập device chưa được kiểm tra. Python hiện có PyTorch `2.15.0+cpu`; CUDA không khả dụng trong runtime PyTorch đã kiểm tra. Đây là inventory, không phải xác nhận có thể chạy thí nghiệm. Chưa chạy solver/training/Colab/QPU.

**Tài liệu quy trình tài nguyên:** Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents* (v2). arXiv:2609.00065. https://doi.org/10.48550/arXiv.2609.00065. Nguồn arXiv [ghi nhận v2 ngày 2026-09-02](https://arxiv.org/abs/2609.00065).
