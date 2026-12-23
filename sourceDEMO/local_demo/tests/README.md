# Kiểm thử giao diện

Từ root repo, chạy hai bộ kiểm thử không cần server:

```text
node sourceDEMO/local_demo/tests/metrics.test.cjs
node sourceDEMO/local_demo/tests/ui_state.test.cjs
```

Kiểm thử DOM: vào sourceDEMO/local_demo, cài `npm install`, rồi chạy `npm run test:integration` khi server local đang chạy và đã khôi phục dữ liệu. `DV_BASE_URL` đổi địa chỉ server, `DV_JSDOM` có thể chỉ tới module jsdom đã cài. Fixture JSON nằm tại tests/fixtures. Kết quả kiểm thử ghi trong .tmp ở root và không đưa vào Git.

`api_smoke.py` cần checkpoint và dữ liệu thật. Kiểm thử Space dùng mẫu do api_smoke.py tạo và một server/Space đang hoạt động. Các bộ này không tự chạy chỉ từ một bản clone thiếu dữ liệu.
