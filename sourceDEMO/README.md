# Mã ứng dụng

| Thư mục | Chức năng |
|---|---|
| `local_demo/` | Phát hiện ảnh/video trên CPU, cổng 7861 |
| `baseline_explorer/` | Giải thích baseline, SOEP, SAHI và Optuna, cổng 7862 |
| `huggingface_demo/` | Bản Gradio/ZeroGPU triển khai lên Space |
| `tools/` | Kiểm tra repo/tài nguyên và đóng gói bản triển khai |

Tải các gói cần thiết theo [README gốc](../README.md#tải-tài-nguyên-riêng--chỗ-điền-link-google-drive) trước khi chạy. Gói dataset đã có [link tải và hướng dẫn giải nén](../dataset/README.md); checkpoint và các gói ứng dụng được tải riêng. Launcher ưu tiên `.venv/` ở root; máy hiện tại vẫn có thể dùng `local_demo/.venv/` cũ để giữ nguyên môi trường đã cài. Thư mục môi trường cũ không đưa vào Git.

Kiểm tra frontend cơ bản không cần server: `node sourceDEMO/local_demo/tests/metrics.test.cjs` và `node sourceDEMO/local_demo/tests/ui_state.test.cjs`. Kiểm thử DOM tích hợp cần cài jsdom tại sourceDEMO/local_demo, server và tài nguyên demo. Các kiểm thử trình duyệt của explorer cần Python có Playwright.
