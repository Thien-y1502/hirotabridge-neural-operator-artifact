# Kiểm tra lý thuyết và tính nhất quán

## 1. Họ phương trình và bilinear map

Trang 4 của PDF cho

\[
q_z=i\alpha(q_{tt}+2|q|^2q)-\beta(q_{ttt}+6|q|^2q_t)-a q-rq\,\partial_t|q|^2+i d_4q_{tttt}.
\]

Các defect directions được tách thành $P_1(q)=-q$, $P_2(q)=-q\partial_t|q|^2$, $P_3(q)=i q_{tttt}$. Phép nhân phương trình nominal với $i$ cho bilinear equation $(iD_z+\alpha D_t^2+i\beta D_t^3)(g\cdot f)=0$; với $q=g/f$, $f=e^s$, $s_{tt}=|q|^2$, các công thức Eq. (8) khôi phục đúng nonlinear terms ở zero defect. Bài có bảng nguồn gốc công thức, tách phần kế thừa và phần study-defined.

**Phạm vi:** đây là kiểm tra đại số trên công thức PDF; không phải kiểm tra implementation hay symbolic unit check của tệp audit_checks.py.

## 2. Tau periodic reconstruction

Trên vòng tuần hoàn, phương trình $s_{tt}=|q|^2$ không có nghiệm periodic nếu mean intensity khác 0. Bài xử lý zero mode bằng $\mu=L^{-1}\int|q|^2dt$, giải periodic Poisson $\sigma_{tt}=|q|^2-\mu$ với zero mean, sau đó khôi phục phần cong trung bình bậc hai và điều kiện affine tại $t_0$ theo Eq. (11). Cách này giải đúng trở ngại zero mode trên miền periodic khi $q$ đủ trơn. Descriptor $(\mu,\sigma,\sigma_t)$ là biến đổi xác định của $q$, nên không bổ sung thông tin vật lý/đầu vào độc lập; lợi ích có thể có chỉ là conditioning của mạng và cần ablation.

## 3. Định lý 1: đúng trong giới hạn được ghi

Với fixed Fourier resolution $N$, đặt vector field semidiscrete thực hữu hạn chiều (trạng thái complex được hiểu như cặp real/imaginary). Trên convex bounded tube $U_N$, Eq. (25) giả sử chặn $DH_N$, $D^2H_N$, defect fields và đạo hàm defect. Nếu hai nghiệm nominal/perturbed ở trong tube trên $[0,Z]$, bước đầu dùng Grönwall cho

\[
\sup_{z\le Z}\|q_N^\delta-q_N^H\|\le \|\delta\|_2 A_{Z,N},\qquad
A_{Z,N}=P_{0,N}Z\exp\{(L_N+d_0M_{P,N})Z\}.
\]

Sau khi trừ tangent $\xi_k'=DH_N(q_N^H)\xi_k+P_{k,N}(q_N^H)$, remainder nhận nguồn bậc hai từ Taylor remainder của $H_N$ và biến thiên $P_{k,N}$. Hằng số Eq. (29),

\[
C_{Z,N}=e^{L_NZ}Z\left(\tfrac12M_{2,N}A_{Z,N}^2+M_{P,N}A_{Z,N}\right),
\]

đúng dạng một chặn admissible theo lập luận proof. Không thấy mâu thuẫn nội tại trong phép trừ tangent và hai lần Grönwall nếu các bound trong tube được hiểu là đạo hàm Fréchet theo không gian thực.

**Không được suy rộng:** $C_{Z,N}$ phụ thuộc $N,Z$; không có chặn uniform theo resolution, continuum well-posedness/regularity theorem, global stability, hay bảo đảm cho defect ngoài miền local. Đây là khai triển perturbation hữu hạn chiều theo kỹ thuật ODE chuẩn, chuyên biệt hóa cho vector field Hirota; đóng góp toán học hiện thể hiện là consistency/interpretation, không phải định lý tổng quát đột phá.

## 4. First jet và support gate

Nhánh response có dạng

\[
\hat\rho_{\theta,k}(\epsilon,z)=z c_kP_k(q_0)+z^2C_{\theta,k}(q_0,\alpha,\beta,\epsilon,z).
\]

Do đó giá trị nhánh bằng 0 và đạo hàm theo $z$ tại 0 bằng $c_kP_k(q_0)$. Nhưng full predictor là

\[
\hat q_\epsilon(z)=\Phi_z^{[m]}(q_0)+\gamma(x)\sum_k\epsilon_k\hat\rho_{\theta,k}(\epsilon,z).
\]

Nếu anchor nhất quán tại $z=0$ và $\gamma$ không phụ thuộc $z$, thì

\[
\partial_z\hat q_\epsilon(0)=H(q_0)+\gamma(x)\sum_k\epsilon_kc_kP_k(q_0),
\]

trong khi PDE defect yêu cầu $H(q_0)+\sum_k\epsilon_kc_kP_k(q_0)$. Hai biểu thức chỉ trùng khi $\gamma=1$ (hoặc tổng defect source bằng 0). Vì vậy “source-consistent jet” là tính chất nhánh $\rho$, và là full-predictor property chỉ trong vùng gate bằng 1; ngoài support khi gate co, full predictor cố ý không giữ PDE first jet. Cần nói chính xác điều này trong abstract/introduction/discussion.

Gate Eq. (18)–(20) chứng minh một phát biểu hình học hẹp: chuẩn của learned displacement so với nominal anchor không tăng sau nhân $0<\gamma\le1$. Nó **không** chứng minh sai số với nghiệm perturbed truth giảm, không phải xác suất lỗi, và không bảo vệ defect shift không hiện trong sáu base-state features.

## 5. Tangent objective và theory-to-code

Eq. (22b) so response branch tại finite-defect training coordinates với tangent target lấy ở zero defect. Do đó đây là regularizer của finite-defect response theo local tangent target; không tự động là Jacobian matching của full gated predictor, cũng không cho chứng minh derivative accuracy. V1.1 yêu cầu đúng như vậy. Không có source code hoặc output tensor để xác minh target construction, $h=0.05$, chuẩn hóa loss, scaling $\eta_k=c_k\xi_k$, hay việc $\gamma$ trong forward path khớp phương trình.

| Mệnh đề | Trạng thái kiểm tra |
|---|---|
| Bilinear identities nominal Eq. (6)–(8) | Đối chiếu algebra từ PDF: nhất quán |
| Tau periodic zero mode/reconstruction Eq. (9)–(11) | Lý do và công thức khớp; chưa code-test |
| Local first-order expansion / $O(\|\delta\|^2)$ | Proof outline hợp lý dưới giả định finite-$N$, finite-$Z$, tube |
| Source-jet for full predictor with gate | Chỉ đúng khi $\gamma=1$; ngoài support có mismatch có chủ ý |
| Eq. (22b) equals full Jacobian supervision | Không; đó là cách diễn giải quá rộng |
| Theorem applies uniformly as grid refines | Không được chứng minh |
| Implementation matches equations | NOT_TESTED; source code absent |

