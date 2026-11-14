# Wrongway Arena - Quoridor Grandmaster AI 🏆

Dự án phát triển tác tử AI (Agent) thi đấu cờ **Quoridor (Wrongway Arena)** đạt đẳng cấp Grandmaster, kết hợp giữa mạng nơ-ron học tăng cường qua chuyên gia (**DAgger Policy Network**) và thuật toán tìm kiếm đối kháng sâu (**Alpha-Beta Negamax với Transposition Table**).

---

## 📌 Điểm nổi bật & Kiến trúc AI

Tác tử thi đấu chính thức nằm tại file **`submissions/relative_hybrid_zip.py`**:
* **100% Python Standard Library:** Không phụ thuộc bất kỳ thư viện bên ngoài nào (`torch`, `numpy`,...) ở thời điểm nộp bài và chạy thi đấu.
* **Đóng gói siêu nhẹ (314 KB):** Sử dụng kỹ thuật nén số thực nửa chính xác (`float16`) đóng gói qua `struct` + `zlib` + `base64`. Tốc độ import và giải nén chỉ mất **0.06 giây** (thấp hơn 80 lần so với giới hạn 5.0s).
* **Thời gian ra quyết định:** Trung bình **`0.35s - 0.45s / nước`** (đảm bảo an toàn tuyệt đối dưới ngưỡng giới hạn 1.0 giây).
* **Hiệu năng thực chiến vượt trội:**
  * Thắng **85.0% (17/20 ván)** trước `alpha_beta_master`.
  * **Thắng 100% tuyệt đối** khi cầm quân đi sau (**P1**) trước thuật toán Alpha-Beta truyền thống.
  * Thắng trực tiếp **4/20 ván** trước Grandmaster Oracle quốc tế (`web_bot_hard` từ wrongway.app).

---

## 🏛️ Cấu trúc thư mục

```text
wrongway/
├── README.md                    # Tài liệu hướng dẫn đồ án
├── PROBLEM_STATEMENT.md         # Đề bài & Quy định giải đấu
├── STUDENT_GUIDE.md             # Hướng dẫn chi tiết từ giảng viên
├── arena.py                     # Arena chạy thi đấu chính thức
├── benchmark.py                 # Công cụ đo lường hiệu năng
├── environment.py               # Môi trường mô phỏng bàn cờ 9x9
├── visualizer.py / viewer.html  # Xem trực quan trận đấu qua giao diện web
│
├── submissions/                 # Danh sách các bot thi đấu
│   ├── relative_hybrid_zip.py   # 🥇 BẢN NỘP BÀI CHÍNH THỨC (314 KB, Mạnh nhất)
│   ├── relative_hybrid_master.py# 🥈 Bản gốc mở rộng không nén (1.7 MB)
│   ├── alpha_beta_master.py     # 🥉 Bot thuần tìm kiếm đồ thị BFS Alpha-Beta Depth 6
│   ├── web_bot_hard.py          # 🏅 Grandmaster Bot chính thức từ wrongway.app
│   ├── wrongway_champion.py     # 🎖️ Bot phản xạ nhanh dưới 0.1s
│   └── [Bot mẫu BTC]           # greedy.py, random_agent.py, wall_builder.py, mcts_agent.py, TEMPLATE.py
│
└── training/                    # Quy trình huấn luyện & DAgger
    ├── dataset_generator.py     # Bộ mã hóa 648 đặc trưng bàn cờ & BFS Distance Maps
    ├── model.py                 # Định nghĩa kiến trúc PyTorch Policy MLP
    ├── train.py                 # Pipeline thu thập DAgger song song & Train mạng nơ-ron
    └── pure_web_relative_weights.py # Trọng số đã học từ siêu tập dữ liệu 85k mẫu
```

---

## ⚡ Hướng dẫn sử dụng

### 1. Chạy trận đấu đối kháng (Arena)
Chạy thử trận đấu giữa Bot chính thức (`relative_hybrid_zip`) và bot đối thủ:

```bash
# Trên Windows
py -3 arena.py --player1 submissions/relative_hybrid_zip.py --player2 submissions/alpha_beta_master.py

# Xem giao diện trực quan trên trình duyệt (tự động tạo logs/match.json)
py -3 arena.py --player1 submissions/relative_hybrid_zip.py --player2 submissions/greedy.py --log logs/match.json --render
```

### 2. Huấn luyện lại mô hình (DAgger Training Pipeline)
Nếu muốn tiếp tục tự động thu thập thêm ván đấu từ Grandmaster Oracle và cập nhật trọng số:

```bash
# Huấn luyện qua 50 ván đấu đối đầu đa tiến trình
py -3 training/train.py 50
```

---

## 🎓 Hướng dẫn nộp bài Moodle
Khi nộp bài, chỉ cần nộp **đúng 1 file duy nhất**:
1. Copy file `submissions/relative_hybrid_zip.py`.
2. Đổi tên thành mã số sinh viên của bạn: `<MSSV>.py` (Ví dụ: `21120000.py`).
3. Nộp trực tiếp file `<MSSV>.py` lên cổng nộp bài Moodle.
