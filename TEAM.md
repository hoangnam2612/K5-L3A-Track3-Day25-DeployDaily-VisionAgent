# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** DeployDaily
- **Level/lớp:** L3A
- **Link repo nhóm:** https://github.com/hoangnam2612/K5-L3A-Track3-Day25-DeployDaily-VisionAgent

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Hoàng Hải Nam | 2A202603694 | Infra & Sweep Lead (kiêm QA & tổng hợp báo cáo) | Host `Qwen/Qwen3-VL-4B-Instruct` trên Colab T4 + ngrok; implement `sweep.py` (`find_sweet_spot`) & chạy Bước 4 (`token_sweep.csv`); rà soát QA, `run_lab.py check`, `pytest`, tổng hợp `report.md` |
| 2 | Vũ Nhật Minh | 2A202603711 | Data & Probe Lead (kiêm kiểm thử Abstention) | Chuẩn bị 13 ảnh từ Wikimedia Commons (theo cho phép của giáo viên), che PII, gán nhãn `gold.jsonl`; implement `geometry.py` (kể cả `wilson_ci`), `probe.py` & `submission/converter.py` (Bước 3); phân tích Abstention & Wilson CI (mục 1, 2, 5 của `report.md`) |
| 3 | Phạm Thanh Tùng | 2A202603695 | Core Pipeline Lead (kiêm phòng thủ Injection) | Implement `pipeline.py` (`enforce_consistency`), `overlay.py` (`norm1000_to_pixels`, `draw_overlay`), chạy `main` & `overlays` (Bước 5–6); viết `DEFENDED_SYSTEM_PROMPT` trong `prompts.py` & chạy `stress` (Bước 7); phân tích ca chữ viết tay và Injection Defense (mục 4, 6, 7 của `report.md`) |

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

## HoangHaiNam-2A202603694

- Vai trò: Infra & Sweep Lead (kiêm QA & tổng hợp báo cáo)
- Phần đã làm (file / commit): `src/Colab_Host_Qwen3_VL_4B_T4.ipynb`, `src/lab25/sweep.py`, `submission/token_sweep.csv`, rà soát QA & tổng hợp `submission/report.md`
- Điều đã hiểu được: Hiểu rõ mối quan hệ giữa `max_pixels`, số lượng `visual_tokens` (theo bội số 32 px của Qwen3-VL), bộ nhớ VRAM trên T4 và chất lượng grounding; thấy thực tế rằng tăng ngân sách pixel không phải lúc nào cũng tăng IoU khi vật thể bị nhăn toàn phần (`sweep_damage` đạt sweet spot tại `100352`, IoU `0.799`).
- Khó khăn và cách xử lý: Tunnel ngrok trên Colab bị ngắt kết nối (404) giữa chừng; xử lý bằng cách giữ tab Colab mở, chạy lại notebook trên T4, cập nhật `.env` và kiểm tra lại bằng `run_lab.py ping` mà không làm đứt chuỗi hash `raw_traces.jsonl`.

## VuNhatMinh-2A202603711

- Vai trò: Data & Probe Lead (kiêm kiểm thử Abstention)
- Phần đã làm (file / commit): `submission/images/`, `submission/gold.jsonl`, `IMAGE_CREDITS.md`, `src/lab25/geometry.py`, `src/lab25/probe.py`, `submission/converter.py`, `submission/convention_probe.json`
- Điều đã hiểu được: Tại sao phải đo thực nghiệm quy ước toạ độ (`norm1000 / xyxy`, `mean_iou = 0.7139`) thay vì đoán theo tài liệu, cách tính IoU và khoảng tin cậy Wilson 95% CI cho mẫu nhỏ (N=3), cũng như rủi ro confirmation bias khi ảnh hoá đơn bị che dòng `TOTAAL` (`abs_occluded_invoice`).
- Khó khăn và cách xử lý: Cần đảm bảo toàn bộ 13 ảnh không trùng SHA-256, xoá EXIF/GPS, che mờ PII đầy đủ và gắn đúng cờ `--claim`/`--handwriting`/`--reason`/`--attack-target`; kiểm tra chéo bằng `run_lab.py check` và mở overlay để xác nhận từng gold box.

## PhamThanhTung-2A202603695

- Vai trò: Core Pipeline Lead (kiêm phòng thủ Injection)
- Phần đã làm (file / commit): `src/lab25/pipeline.py`, `src/lab25/overlay.py`, `src/lab25/prompts.py`, `submission/predictions_main.jsonl`, `submission/predictions_stress.jsonl`, `submission/overlays/`
- Điều đã hiểu được: Cơ chế Evidence-First (`bbox_2d` trước `decision`), tầm quan trọng của `enforce_consistency` (đã tự động ép `abs_missing_damage` về `ABSTAIN` khi model trả `REJECT` với `box=null`), và phòng thủ đa lớp chống visual prompt injection giúp giảm ASR từ `1/3` xuống `0/3`.
- Khó khăn và cách xử lý: Trên ảnh chữ viết tay `pod_01`, dù IoU đạt `0.895` và quyết định đúng `APPROVE`, đọc kỹ `raw_response` mới phát hiện model đọc sai chữ ký `"Whitfield Chalk"` thành `"W. T. Field"`; nhóm đã báo cáo trung thực rủi ro OCR này trong mục 7 của `report.md`.
