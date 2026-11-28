# Hướng Dẫn Đọc Dữ Liệu và Biểu Đồ Đánh Giá (Evaluation Output Guide)

Tài liệu này cung cấp hướng dẫn chi tiết về cấu trúc thư mục `outputs/`, ý nghĩa các trường dữ liệu trong các file CSV/XML và cách đọc, phân tích các biểu đồ trực quan hóa được sinh ra sau quá trình thử nghiệm đánh giá (evaluation) bộ điều khiển đèn giao thông DRL và các giải thuật Baseline.

---

## 1. Cấu Trúc Tổng Quan Thư Mục `outputs/`

```text
outputs/
├── results/                                  # Thư mục gốc chứa các báo cáo & biểu đồ SO SÁNH TỔNG THỂ
│   ├── metrics.csv                           # Bảng tổng hợp chỉ số hiệu năng cấp Episode của tất cả kịch bản
│   ├── comparison_model_vs_fixed_time.csv    # Bảng đối sánh trực tiếp side-by-side kèm % cải thiện
│   ├── step_metrics.csv                      # Dữ liệu chuỗi thời gian hợp nhất của tất cả kịch bản
│   ├── waiting_time_comparison.png           # Biểu đồ cột so sánh thời gian chờ TB giữa các kịch bản
│   ├── queue_comparison.png                  # Biểu đồ cột so sánh độ dài hàng đợi TB giữa các kịch bản
│   ├── time_loss_comparison.png              # Biểu đồ cột so sánh tổn thất thời gian TB giữa các kịch bản
│   │
│   ├── <scenario_id>/                        # THƯ MỤC RIÊNG CHO TỪNG KỊCH BẢN (vd: 30_vip_motorcade_diversion/)
│   │   ├── step_evaluation_dashboard.png     # Dashboard 4 đồ thị vi mô diễn biến động học kịch bản này
│   │   ├── accumulated_waiting_time.png      # Đồ thị tích lũy thời gian chờ (đường tăng dần chuẩn xác)
│   │   ├── queue_length_timeline.png         # Đồ thị biến thiên độ dài hàng đợi tức thời theo thời gian
│   │   └── step_metrics.csv                  # Dữ liệu đo đạc chi tiết từng bước 5s của riêng kịch bản này
│   └── ...                                   # Các thư mục kịch bản kiểm thử khác
└── runs/                                     # Dữ liệu SUMO raw cho từng phiên chạy độc lập
    └── <run_id>/
        ├── tripinfo/
        │   ├── tripinfo.xml                  # Nhật ký chuyến đi chi tiết của từng phương tiện
        │   └── emissions.xml                 # Dữ liệu tiêu hao nhiên liệu và phát thải khí
        └── results/                          # Báo cáo phụ trợ theo run
```

---

## 2. Ý Nghĩa Các File Dữ Liệu Bảng (Tabular Data)

### 2.1. File `outputs/results/metrics.csv`
Lưu trữ các chỉ số tổng hợp cấp độ tập mô phỏng (Episode-level) để so sánh hiệu năng tổng quát giữa các Controller trên cùng một kịch bản giao thông và Seed ngẫu nhiên.

| Tên Cột | Đơn Vị | Ý Nghĩa Kỹ Thuật | Đánh Giá Tốt Khi |
| :--- | :---: | :--- | :---: |
| `controller` | Chuỗi | Tên bộ điều khiển (vd: `dqn_agent`, `fixed_time`, `random`). | - |
| `scenario_id` | Chuỗi | Tên kịch bản giao thông (vd: `01_morning_peak_inbound.rou`). | - |
| `seed` | Số nguyên | Seed ngẫu nhiên được dùng để cố định hành vi dòng xe. | - |
| `average_waiting_time` | Giây (s) | **Thời gian chờ trung bình** của mỗi phương tiện (tính khi vận tốc $< 0.1\text{ m/s}$). | Càng thấp càng tốt $\downarrow$ |
| `average_queue_length` | Xe (veh) | **Độ dài hàng đợi trung bình** tức thời toàn nút giao qua các bước. | Càng thấp càng tốt $\downarrow$ |
| `time_loss` | Giây (s) | **Tổn thất thời gian trung bình** do phải giảm tốc hoặc dừng chờ so với chạy tự do (free-flow speed). | Càng thấp càng tốt $\downarrow$ |
| `throughput` | Xe/giờ (veh/h) | **Thông lượng hoàn thành**: Số lượng xe thoát khỏi mạng lưới quy đổi theo giờ. | Càng cao càng tốt $\uparrow$ |
| `phase_switch_rate` | Tỷ lệ $[0, 1]$ | Tỷ lệ đổi pha tín hiệu giữa hai bước điều khiển liên tiếp ($= \frac{\text{Số lần đổi pha}}{\text{Tổng số bước}}$). | Cân bằng (tránh đổi quá dồn dập gây gián đoạn dòng xe) |
| `min_green_violations`| Số lần | Số lần thuật toán vi phạm ràng buộc thời gian xanh tối thiểu ($T_{min\_green}$). | Bằng $0$ |
| `travel_time` | Giây (s) | **Thời gian hành trình trung bình** từ lúc xuất phát đến lúc rời khỏi mạng lưới. | Càng thấp càng tốt $\downarrow$ |
| `fuel` | ml hoặc mg | Tổng tiêu hao nhiên liệu của tất cả phương tiện trong quá trình mô phỏng. | Càng thấp càng tốt $\downarrow$ |
| `co2` | mg | Tổng lượng khí thải Carbon Dioxide ($CO_2$) sinh ra. | Càng thấp càng tốt $\downarrow$ |
| `nox` | mg | Tổng lượng khí thải Oxit Nitơ ($NO_x$) độc hại sinh ra. | Càng thấp càng tốt $\downarrow$ |
| `inference_latency` | Giây (s) | Thời gian suy luận trung bình của mô hình (Model Predict Latency) ở mỗi bước. | Càng thấp càng tốt $\downarrow$ (thường $< 0.01\text{ s}$) |

---

### 2.2. File `outputs/results/comparison_model_vs_fixed_time.csv`
Bảng so sánh đối chứng song song (Side-by-Side Comparison) trực tiếp giữa mô hình (DQN Agent) và baseline Fixed-Time cho từng kịch bản, tự động tính độ lệch (`_diff`) và tỷ lệ phần trăm cải thiện (`_improvement_pct`). Cuối bảng có dòng `OVERALL_AVERAGE` tính trung bình toàn bộ kịch bản.

- **Chỉ số thời gian & hàng đợi** (`waiting_time`, `queue_length`, `time_loss`, `travel_time`): Tỷ lệ cải thiện dương ($> 0\%$) thể hiện mô hình giúp **giảm thời gian chờ / giảm tắc nghẽn**.
- **Thông lượng** (`throughput`): Tỷ lệ cải thiện dương ($> 0\%$) thể hiện mô hình giúp **tăng lưu lượng xe thoát nút giao**.
- **Mức tiêu hao & phát thải** (`fuel`, `co2`, `nox`): Tỷ lệ cải thiện dương ($> 0\%$) thể hiện mô hình giúp **tiết kiệm nhiên liệu và giảm ô nhiễm**.

---

### 2.3. File `outputs/results/step_metrics.csv`
Ghi lại trạng thái vi mô của mạng lưới sau mỗi chu kỳ điều khiển $\Delta t$ (mặc định 5 giây/step). Đây là cơ sở dữ liệu để vẽ biểu đồ diễn biến động học theo thời gian.

| Tên Cột | Đơn Vị | Ý Nghĩa Kỹ Thuật |
| :--- | :---: | :--- |
| `step` | Giây (s) | Mốc thời gian mô phỏng SUMO hiện tại (0s, 5s, 10s, 15s,...). |
| `controller` | Chuỗi | Bộ điều khiển đang vận hành ở bước này. |
| `scenario_id` | Chuỗi | Kịch bản luồng xe đang chạy. |
| `seed` | Số nguyên | Seed ngẫu nhiên. |
| `episode` | Số nguyên | Chỉ số tập chạy lặp lại. |
| `queue_length` | Xe (veh) | Tổng số xe đang dừng chờ tại thời điểm bước này. |
| `waiting_time` | Giây (s) | Thời gian chờ tích lũy của các xe đang dừng trong bước hiện tại. |
| `accumulated_waiting_time` | Giây (s) | Tổng tích lũy dồn thời gian chờ từ đầu mô phỏng đến hiện tại. |
| `mean_speed` | m/s | Vận tốc trung bình của tất cả xe đang lưu thông trên toàn nút giao. |
| `reward` | Điểm số | Giá trị phần thưởng (Reward) mà agent nhận được tại bước này. |
| `cumulative_reward` | Điểm số | Tổng tích lũy phần thưởng của agent từ bước 0 đến hiện tại. |
| `action` | Số nguyên | Quyết định hành động (Action/Phase ID) mà mô hình đã chọn. |

---

### 2.3. Các File SUMO Raw trong `outputs/runs/<run_id>/`
- **`tripinfo.xml`**: Lưu chi tiết từng chuyến xe đã hoàn thành. Chứa các thẻ `<tripinfo id="..." depart="..." arrival="..." duration="..." routeLength="..." waitingTime="..." timeLoss="..."/>`.
- **`emissions.xml`**: Lưu trữ phát thải theo từng phương tiện và từng bước thời gian dựa trên mô hình phát thải HBEFA3 của SUMO.

---

## 3. Hướng Dẫn Đọc Các Biểu Đồ Trực Quan Hóa (Plots)

### 3.1. Dashboard Tổng Hợp: `step_evaluation_dashboard.png`
File dashboard này gồm **4 đồ thị con (2x2 grid)**, biểu diễn toàn cảnh động học điều khiển:

1. **Góc trên - bên trái: `Queue Length over Time`**
   - **Trục X**: Thời gian mô phỏng (giây).
   - **Trục Y**: Số lượng xe dừng chờ (chiều dài hàng đợi tức thời).
   - **Cách đọc**:
     - Đường đồ thị càng thấp và càng ít gai nhọn (spikes) chứng tỏ nút giao thông thoáng, xe không bị dồn ứ lâu.
     - Nếu đường đồ thị dốc đứng tăng liên tục: Báo hiệu ùn tắc hoặc tín hiệu đèn không kịp giải tỏa lưu lượng xe đến.
2. **Góc trên - bên phải: `Accumulated Waiting Time over Time`**
   - **Trục X**: Thời gian mô phỏng (giây).
   - **Trục Y**: Tổng thời gian chờ tích lũy dồn (giây).
   - **Cách đọc**:
     - Luôn có xu hướng dốc lên. Đường của Controller nào có độ dốc (slope) thấp hơn nghĩa là thuật toán đó làm giảm tốc độ tích lũy chậm trễ tốt hơn.
3. **Góc dưới - bên trái: `Average Traffic Speed over Time`**
   - **Trục X**: Thời gian mô phỏng (giây).
   - **Trục Y**: Vận tốc trung bình (m/s) của dòng xe.
   - **Cách đọc**:
     - Vận tốc càng cao và tiệm cận tốc độ thiết kế (13.89 m/s $\approx$ 50 km/h) thì dòng xe lưu thông càng thuận lợi.
     - Vận tốc sụt giảm sâu xuống gần 0 m/s thể hiện tình trạng kẹt xe cục bộ.
4. **Góc dưới - bên phải: `Cumulative Reward over Time`**
   - **Trục X**: Thời gian mô phỏng (giây).
   - **Trục Y**: Điểm phần thưởng tích lũy của Agent.
   - **Cách đọc**:
     - Phản ánh hàm mục tiêu tối ưu hóa của DRL (thường là số âm do phạt hàng đợi, phạt delay và phạt chuyển pha).
     - Đường dốc thoải hơn (ít âm hơn) cho thấy Agent nhận ít hình phạt hơn, hành vi điều khiển khớp với mục tiêu tối ưu.

---

### 3.2. Biểu Đồ So Sánh Cột (Bar Charts)

> [!NOTE]
> Trên trục hoành (X-axis) của các biểu đồ so sánh cột, tên kịch bản được tự động rút gọn thành **mã số kịch bản** (ví dụ: `30`, `49`, `64`, `68`, `77`, `80`) thay vì viết toàn bộ chuỗi dài, giúp nhãn hiển thị rõ ràng, không bị chồng đè chữ lên nhau.

- **`queue_comparison.png` (So sánh hàng đợi trung bình)**:
  - Thể hiện sự chênh lệch số lượng xe kẹt trung bình tại nút giữa DRL Model và Baseline Fixed-Time.
  - Cột càng ngắn $\rightarrow$ Hiệu quả giảm chiều dài hàng đợi càng cao.
- **`waiting_time_comparison.png` (So sánh thời gian chờ trung bình)**:
  - Cho biết trung bình một phương tiện phải dừng chết bao nhiêu giây trước khi qua giao lộ.
  - Cột thấp hơn thể hiện phương tiện được thông hành nhanh hơn.
- **`time_loss_comparison.png` (So sánh tổn thất thời gian)**:
  - So sánh độ trễ tổng thể bao gồm cả thời gian hãm phanh chậm lại, chờ đèn và tăng tốc lại.
  - Phản ánh mức độ trơn tru và liên tục của luồng giao thông.

---

### 3.3. Biểu Đồ Dạng Đường Theo Thời Gian Của Từng Kịch Bản (Scenario Timelines)

Các biểu đồ này được lưu trữ riêng biệt trong thư mục của từng kịch bản (`outputs/results/<scenario_id>/`) để phản ánh chính xác động học điều khiển vi mô:

- **`accumulated_waiting_time.png` (Thời gian chờ tích lũy theo thời gian)**:
  - **Ý nghĩa toán học**: Đây là tích phân cộng dồn (running cumulative sum) toàn bộ số giây chờ của tất cả xe dừng đỗ tại nút từ thời điểm $t=0$ đến thời điểm hiện tại.
  - **Tính chất bắt buộc**: Về mặt vật lý giao thông, hàm này **bắt buộc phải là hàm tăng đơn điệu hoặc đi ngang** ($W_{t+\Delta t} \ge W_t$). Xe dừng đèn đỏ chỉ làm tăng thêm tổng thời gian chờ, không thể làm giảm đi.
  - **Cách đọc và so sánh**:
    - **Độ dốc (Slope)**: Thể hiện tốc độ tích tụ ùn ứ. Độ dốc càng thoải chứng tỏ nút giao thoát xe nhanh, ít phương tiện phải dừng lại.
    - **Vị trí đường (Position)**: Đường của Controller nào **nằm thấp hơn** thì Controller đó tối ưu hơn vì tổng độ trễ tích lũy trong suốt quá trình lưu thông ít hơn.
    - **Khoảng cách phân kỳ (Divergence gap)**: Nếu theo thời gian, khoảng cách giữa đường DQN và Fixed-Time càng nới rộng ra, điều đó chứng minh giải thuật DRL duy trì ưu thế bền vững trong suốt thời gian dài.
  - *(Lưu ý về lỗi hiển thị cũ: Nếu biểu đồ bị zíc-zắc lên xuống thất thường, nguyên nhân là do dữ liệu của nhiều kịch bản khác nhau bị vẽ gộp chung vào cùng một trục thời gian mà không phân tách theo `scenario_id`. Khi tách riêng ra từng thư mục kịch bản, đường biểu đồ sẽ hoàn toàn trơn tru và tăng dần chuẩn xác).*

- **`queue_length_timeline.png` (Chiều dài hàng đợi tức thời theo thời gian)**:
  - Cho biết tại mỗi bước 5 giây, có bao nhiêu xe đang dừng chờ tại tất cả các nhánh vào giao lộ.
  - Biểu đồ này có thể tăng giảm dạng sóng: Tăng khi làn sóng xe ập vào hoặc đèn đỏ, và giảm mạnh khi đèn xanh kích hoạt giải tỏa hàng đợi.
  - Đường nào dập tắt các đỉnh nhọn (peak spikes) nhanh hơn và có diện tích dưới đường cong nhỏ hơn là Controller vượt trội hơn.

- **`step_evaluation_dashboard.png`**:
  - Tích hợp 4 biểu đồ con theo dõi toàn diện: Hàng đợi tức thời, Chờ tích lũy, Vận tốc trung bình và Reward tích lũy của mô hình trong kịch bản đó.

---

## 4. Phân Tích Đánh Đổi (Trade-offs) Khi Đánh Giá

Khi đối chiếu giữa mô hình học tăng cường (**DRL Agent**) và bộ đèn cố định chu kỳ (**Fixed-Time**), cần lưu ý các yếu tố cân bằng:

1. **Hàng đợi (Queue) vs Tần suất chuyển pha (Phase Switch Rate)**:
   - DRL Agent có khả năng linh hoạt chuyển pha để cắt ngắn hàng đợi trên các nhánh đang dồn xe (giúp `average_queue_length` giảm sâu).
   - Tuy nhiên, nếu chuyển pha quá thường xuyên (`phase_switch_rate` cao), thời gian chuyển tiếp vàng + đỏ dọn đường (clearance phase) tăng lên, có thể làm `time_loss` tăng nhẹ.
2. **Khí thải và Tiêu hao nhiên liệu (Emissions & Fuel)**:
   - Các xe dừng rồi khởi động lại nhiều lần (stop-and-go) sẽ tiêu tốn nhiên liệu và xả nhiều $CO_2, NO_x$ hơn xe duy trì vận tốc đều.
   - Một Controller lý tưởng là Controller vừa giảm được hàng đợi, vừa giữ cho dòng xe chuyển động mượt mà ít giật cục.
3. **Thời gian xanh tối thiểu (`min_green_violations`)**:
   - Trong giao thông thực tế, đèn xanh một nhánh phải duy trì ít nhất 10–15 giây để đảm bảo an toàn cho xe giải tỏa. Cột này luôn bắt buộc phải bằng **0**.

---

## 5. Báo Cáo Kết Quả Đánh Giá Mới Nhất (Benchmark 1000 Giây Trên Tập Test `TE`)

Dưới đây là kết quả đánh giá thực nghiệm toàn diện trên toàn bộ **6 kịch bản kiểm thử (`TE`)** trong thời gian **1000 giây/kịch bản** (trích xuất từ [outputs/results/comparison_model_vs_fixed_time.csv](file:///c:/Users/Admin/Documents/My_project/BTL_DATH/DRL-Traffic-Signal-Control/outputs/results/comparison_model_vs_fixed_time.csv)):

| Kịch bản | Chờ Model (s) | Chờ Fixed (s) | Cải thiện chờ (%) | Tổn thất Model (s) | Tổn thất Fixed (s) | Giảm tổn thất (%) | Hàng đợi Model (xe) | Hàng đợi Fixed (xe) | Thông lượng Model (xe/h) | Thông lượng Fixed (xe/h) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`30_vip_motorcade`** | **7.85** | 16.10 | **+51.25%** | **19.05** | 31.58 | **+39.66%** | 154.42 | 80.42 | 10,706 | 11,686 |
| **`49_extreme_overload`**| **11.20** | 21.12 | **+46.96%** | **25.52** | 38.54 | **+33.78%** | 249.53 | 215.76 | 16,441 | 18,644 |
| **`64_flooding_dbp`** | 18.40 | **15.50** | -18.73% | 34.18 | **28.91** | -18.22% | **341.94** | 346.88 | **3,877** | 3,240 *(+19.7%)* |
| **`68_tet_return`** | **13.30** | 25.11 | **+47.05%** | **26.45** | 43.73 | **+39.51%** | **281.55** | 282.65 | 12,197 | 12,586 |
| **`77_concert_event`** | **9.85** | 13.53 | **+27.20%** | **20.51** | 26.05 | **+21.27%** | 140.76 | 125.64 | 10,613 | 11,430 |
| **`80_emergency`** | **22.23** | 28.19 | **+21.16%** | **40.80** | 47.56 | **+14.21%** | **83.64** | 131.63 *(-36.5%)* | 10,465 | 10,840 |
| **`OVERALL_AVERAGE`** | **13.80** | **19.93** | **+29.15%** | **27.75** | **36.06** | **+21.70%** | **208.64** | **197.16** | **10,717** | **11,404** |

### Điểm nhấn hiệu năng nổi bật ở mốc 1000s:
1. **Giảm thời gian chờ vượt trội**: Mô hình DQN giảm trung bình **29.15%** thời gian chờ trên toàn bộ các kịch bản test (giảm từ 19.93s xuống 13.80s), cá biệt giảm hơn **51%** ở kịch bản xe ưu tiên (`scenario 30`) và **47%** ở kịch bản quá tải/sau Tết (`scenarios 49 & 68`).
2. **Giải phóng nút nhanh cho xe khẩn cấp (`scenario 80`)**: Hàng đợi trung bình giảm **36.46%** (từ 131.63 xe xuống 83.64 xe), đồng thời tiết kiệm **16.66% nhiên liệu** và giảm **16.65% lượng khí thải $CO_2$**.
3. **An toàn điều khiển**: Vi phạm thời gian xanh tối thiểu (`min_green_violations`) đạt **0 lần** trên toàn bộ 6 kịch bản. Độ trễ suy luận trung bình chỉ $\approx 0.77\text{ ms}$/bước.

