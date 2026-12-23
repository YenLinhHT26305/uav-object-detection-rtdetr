# Mã ứng dụng

| Thư mục | Chức năng |
|---|---|
| `local_demo/` | Phát hiện ảnh/video trên CPU, cổng 7861 |
| `baseline_explorer/` | Giải thích baseline, SOEP, SAHI và Optuna, cổng 7862 |
| `huggingface_demo/` | Bản Gradio/ZeroGPU triển khai lên Space |
| `tools/` | Kiểm tra repo/tài nguyên và đóng gói bản triển khai |

Tải gói dữ liệu cần thiết theo README gốc trước khi chạy. Launcher ưu tiên `.venv/` ở root; máy hiện tại vẫn có thể dùng `local_demo/.venv/` cũ để giữ nguyên môi trường đã cài. Thư mục môi trường cũ không đưa vào Git.

Kiểm tra frontend cơ bản không cần server: `node sourceDEMO/local_demo/tests/metrics.test.cjs` và `node sourceDEMO/local_demo/tests/ui_state.test.cjs`. Kiểm thử DOM tích hợp cần cài jsdom tại sourceDEMO/local_demo, server và tài nguyên demo. Các kiểm thử trình duyệt của explorer cần Python có Playwright.
