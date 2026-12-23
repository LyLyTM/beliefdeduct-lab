# beliefdeduct-lab

Oracle **belief tracking exact** cho game suy luận xã hội (social deduction):
posterior vai trò ẩn bằng `Fraction`, planner thu thập thông tin bằng DP
chính xác, và đo lường điều gì xảy ra khi likelihood do "LLM" cấp bị lệch
hiệu chuẩn, khi gián điệp ngụy trang, và khi gián điệp phối hợp với nhau.

Lấy cảm hứng từ *Neuro-Symbolic LLM Agents for Social Deduction Games:
Belief Tracking under Deception* (Zhang và cộng sự, arXiv:2612.36094, nộp
22/12/2026) — bài rút POSG xuống POMDP trên vai trò ẩn, LLM cấp likelihood
hành động, bộ theo dõi ký hiệu cập nhật posterior, planner chọn hành động
thu thập thông tin, kèm profile Bayes qua các ván. **Lab này chỉ đọc
abstract**, không tái lập hệ thống/kết quả của tác giả trên Tofu Kingdom hay
The Resistance; mô hình dưới đây do lab tự định nghĩa tường minh để kiểm
chứng exact ở quy mô nhỏ.

## Mô hình của lab

- `n` người chơi khác, đúng `k` gián điệp; trạng thái ẩn là tập gián điệp.
  Agent điều khiển là người tốt và biết vai của mình.
- Mỗi vòng, mỗi người phát tín hiệu nhị phân (1 = hành vi đáng ngờ):
  gián điệp với xác suất `p_spy`, người tốt `p_good`. Ngụy trang =
  gián điệp kéo `p_spy` về phía `p_good`.
- "LLM" cấp likelihood `q_spy, q_good` cho bộ theo dõi ký hiệu; `q` có thể
  lệch hiệu chuẩn so với `p` thật. Posterior tính exact bằng `Fraction`.
- Planner: mỗi bước thẩm vấn một người (test nhiễu), hoặc chọn đội nhiệm vụ
  (mission fail nếu gián điệp trên đội phá hoại). Mọi đánh giá đều liệt kê
  exact cây kết quả — không lấy mẫu.
- Biến thể: gián điệp phối hợp (cùng sao chép một lần rút chung / cùng buộc
  tội một mục tiêu), buộc tội chéo, profile đối thủ qua nhiều ván, dừng tuần
  tự theo ngưỡng posterior.

## Phát hiện chính (exact, n=5, k=2, p=(3/5, 1/5) trừ khi ghi khác)

- **Độ chính xác MAP chỉ phụ thuộc thứ hạng đếm tín hiệu.** Mọi
  `q_spy > q_good` cho cùng MAP accuracy (0,7278 ở T=6) bất kể độ lớn
  likelihood — MAP luôn là k người đếm tín hiệu cao nhất. Likelihood sai độ
  lớn chỉ phá posterior/Brier/log score: quá tự tin q=(9/10,1/10) Brier
  0,3945 so 0,3588 hiệu chuẩn, log score −1,083 so −0,733; ECE marginal
  0,074 so đúng 0 khi hiệu chuẩn. Nhưng **đảo dấu likelihood thì thảm họa**:
  q=(1/5,3/5) cho MAP accuracy 0,0006 và posterior trên sự thật 0,0018 —
  bộ theo dõi tự tin tuyệt đối vào đáp án sai.
- **Ngụy trang hoàn hảo = không thông tin**: `p_spy = p_good` thì posterior
  bằng prior mãi mãi (accuracy 1/10). Accuracy T=6 theo p_spy:
  1/5→0,1000; 3/10→0,2247; 2/5→0,3874; 1/2→0,5639; 3/5→0,7278; 4/5→0,9441.
  Theo số vòng (hiệu chuẩn): T=0→0,1000; 2→0,4208; 4→0,6026; 6→0,7278;
  8→0,8140; 10→0,8732; 12→0,9137; entropy posterior 3,322→0,336 bit.
- **Planner: greedy entropy = tối ưu DP** ở mọi horizon H=1..6 đã kiểm
  (H=6: 0,5718), trong khi thẩm vấn người đáng ngờ nhất là chiến lược tệ
  nhất (H=4: 0,2714, dưới cả ngẫu nhiên 0,3699 và xoay vòng 0,4634, so tối
  ưu 0,4710) — test người đã gần chắc là gián điệp gần như không cho thông
  tin mới. Xoay vòng kẹt ở H=5 (0,4634, bằng H=4) vì quay lại người đầu tiên.
- **Đội nhiệm vụ**: đội sạch cỡ n−k với phá hoại chắc chắn có xác suất thành
  công **bằng đúng MAP accuracy** (chọn đội tối ưu ≡ đoán tập gián điệp).
  Trong mô hình đối xứng này, đội marginal-thấp-nhất luôn trùng tối ưu
  joint; nhưng với posterior bất đối xứng thì khác: lab tìm được phản ví dụ
  tường minh (seed cố định) nơi đội marginal thấp nhất có xác suất fail
  0,8785 so 0,8224 của tối ưu joint — marginal không đủ để chọn đội.
- **Gián điệp phối hợp giúp bộ theo dõi, không hại.** Cùng sao chép một lần
  rút chung (rho=1, n=4, T=6): MAP accuracy 0,8567 so 0,7897 độc lập, Brier
  0,1890 so 0,2804 — phối hợp tạo cực trị dễ đọc hơn dù marginal không đổi.
  Buộc tội cùng một mục tiêu cũng vậy: 0,6478 so 0,5895 (n=4, 2 vòng).
  Tempering likelihood (mũ 0,5) trong trường hợp này làm Brier tệ đi
  (0,2802) thay vì sửa quá tự tin.
- **Dừng tuần tự**: ngưỡng posterior 1/2 → accuracy 0,6806 sau trung bình
  3,64 vòng; 7/10 → 0,7826 / 5,10 vòng; 9/10 → 0,8993 / 7,95 vòng
  (trần 12 vòng). Profile đối thủ: predictive theta học từ lịch sử ván đã
  lộ vai di chuyển đúng hướng (3/10 tín hiệu gián điệp → 0,3346;
  27/30 → 0,8941 trên lưới 5 điểm).

## Kiểm chứng

- Oracle độc lập: posterior cập nhật từng tín hiệu một (không dùng thống kê
  đếm) khớp posterior theo đếm; bản gộp quỹ đạo hoán vị S_n khớp brute-force
  từng số ở n=4; rho=0 của mô hình phối hợp khớp tracker độc lập.
- 24 test `unittest`, thư viện chuẩn thuần. Benchmark 8 bảng:
  `python3 -m benchmarks.bench`; test: `python3 -m unittest discover -s tests`.

## Giới hạn

Chỉ đọc abstract của bài gốc; không gian trạng thái–quan sát, cách LLM cấp
likelihood và planner thật của tác giả cần toàn văn. Mô hình tín hiệu nhị
phân độc lập có điều kiện là đơn giản hóa của lab: hành động thật trong
Resistance/Tofu Kingdom giàu cấu trúc hơn, gián điệp thích ứng theo belief
của người tốt (phản ứng chiến lược) chưa được mô hình hóa, và profile mới
học một tham số theta trên lưới rời rạc.

## English summary

Exact belief-tracking oracle for small social-deduction games, inspired by
arXiv:2612.36094 (abstract only; the authors' system and results are not
reproduced). Hidden spy assignment, binary signals, LLM-supplied likelihoods
that may be miscalibrated, exact Fraction posteriors, exact DP interrogation
planning, mission-team choice, coordinated-spy variants, accusation rounds,
cross-game opponent profiles and sequential stopping. Key exact findings:
MAP accuracy depends only on the ranking of signal counts (any
q_spy > q_good gives identical accuracy; reversed likelihoods are
catastrophic at 0.0006), perfect mimicry yields zero information, greedy
entropy interrogation equals the optimal DP while interrogating the most
suspected player is worse than random, clean-team success equals MAP
accuracy exactly, lowest-marginal teams can differ from the joint optimum
under asymmetric posteriors, and coordinated spies paradoxically help the
tracker (0.8567 vs 0.7897) because coordination creates readable extremes.
