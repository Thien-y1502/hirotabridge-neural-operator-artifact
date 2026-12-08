# Khoảng trống tái lập và gói cần thu hồi

## Tìm kiếm trong workspace

Đã kiểm tra PDF và overlay; danh sách nội dung các ZIP hiện có; file names/nội dung bằng `rg`; và thư mục `research_operator/HRT_P043_HirotaBridge_Audit_20261104`. Hiện có `HirotaBridge.pdf`, quy trình v1.1, handoff 2026-10-31 (source-reported), một số notebook/artefact khác không thuộc P043, nhưng **không có**:

- `audit_checks.py` được overlay nhắc;
- `source_manifest.json` và `literature_ledger.json` được overlay nhắc là đã tạo;
- code train/inference/data generation cho HirotaBridge;
- predictions hoặc metrics dạng seed × trajectory × method × regime;
- trajectory ID/split manifest, checkpoint, config/commit/environment lock;
- bootstrap script/output/log;
- numerical convergence log, timing log/T4 profile;
- artifact zip nào chứa những file trên.

Các checkpoint Quantum/Hirota ở `research_phase2` thuộc dự án quantum khác; không được dùng làm bằng chứng P043.

## Tệp cần PI/nhóm tác giả cung cấp

Để đóng audit mà không retrain trước:

1. **Mã bất biến:** commit/tag chứa chính xác source đã tạo PDF; model, data-generation, solver, metrics, ablation, timing và bootstrap scripts.
2. **Run provenance:** config cho từng model/regime/seed; split hash; Python/dependency/CUDA/GPU/driver; training log/checkpoint ID; numerical solver settings.
3. **Raw prediction/error matrix:** mỗi hàng có `method, regime, train_seed, trajectory_id, z, primary_error`; giữ predictions hoặc true/predicted complex fields nếu license/privacy cho phép. Đặc biệt xác nhận same 200 trajectory IDs qua seed/method.
4. **Reference-data artifacts:** initial fields, perturbed target outputs hoặc content-addressed archive location, solver/refinement logs và failure records. Không cần gửi lại dataset nếu có thể tạo từ code và version pin.
5. **Bootstrap source + output:** exact 10,000-resample implementation, random seed, index-generation trace hoặc fixture; estimand; paired contrasts; treatment của seed và trajectory factor. Bổ sung fixture nhân bản cùng vector trajectory qua 5 seed như overlay yêu cầu.
6. **Latency evidence:** raw repetitions, warm-up policy, synchronization, batch size, device, precision, solver inclusion/exclusion; script đo 11 saved distances.
7. **Hồ sơ lịch sử:** `audit_checks.py`, output/commit/log; version của `source_manifest.json` và `literature_ledger.json` nếu tồn tại ngoài workspace.

## Thứ tự kiểm toán khi nhận artifacts

1. Hash và verify provenance; kiểm tra no test-based tuning, trajectory IDs, split independence.
2. Chạy checks đại số/first-jet đã có trong source; so sánh exact equations với forward code, đặc biệt γ gate và Eq. (22b).
3. Kiểm tra numerical reference trên frozen trajectories từ log; nếu chưa có convergence evidence, tái chạy solver check trên đúng cấu hình trước khi model rerun.
4. Tái dựng Table 6 means từ raw predictions; tái chạy hierarchical bootstrap với IDs ghép cặp; xác nhận CI width behavior bằng synthetic cloned-seed fixture.
5. Reconcile all figures, ablations, runtimes and claim ledger with one immutable source manifest. Không retrain khi các bước này pass.
6. Nếu cần retrain do code/predictions thiếu hoặc sai, đó là run mới; khóa contract trước khi chạy, không xem test để chọn model/seed.

## Hạn chế provenance hiện tại

Overlay v1.1 nói `audit_checks.py` đã chạy trên fixture tổng hợp; file/log không hiện diện. Handoff ngày 2026-10-31 nói không chạy bootstrap trong handoff đó. Hai ghi chú có thể cùng đúng nếu test fixture thuộc lượt trước; không thể xác định run provenance cụ thể. Cả hai đều không thay thế bootstrap được tính từ Table 6 predictions.

