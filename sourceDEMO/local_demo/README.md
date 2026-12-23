# Ứng dụng ảnh và video local

Chạy start.bat, mở http://127.0.0.1:7861. Cần gói A+B+C+D+E theo README gốc. Ứng dụng đọc ảnh validation/nhãn, prediction đã lưu và checkpoint từ các đường dẫn research gốc trong outputs; không chỉ dùng inputs của Space.

Bốn phương pháp: baseline, baseline + SAHI + FI, SOEP A1 và SOEP A1 + SAHI + FI. Ảnh mới chạy trên CPU; hỗ trợ nhãn YOLO tùy chọn, phóng trực tiếp trong khung, thống kê và tải PNG/CSV. Nhãn Roboflow là nhãn tự động chưa xác minh thủ công.

Video xử lý các frame được chọn, dùng BoT-SORT không ReID, xuất MP4/CSV. Số ID quan sát là ước lượng, không phải số đối tượng thật đã xác nhận. Lấy cách frame làm FPS video đầu ra khác FPS nguồn và khác tốc độ suy luận model.

SOEP A1 không SPDConv/NWD/Mosaic. SAHI tile 512, baseline overlap 15%, SOEP overlap 20%, NMS IoU 0,4, có nhánh toàn ảnh. Không huấn luyện lại trong demo.

Kiểm thử frontend tại tests/README.md. API smoke cần checkpoint/dữ liệu đầy đủ; kiểm thử DOM cần jsdom, fixture và server. Môi trường, cache, video xuất và báo cáo QA không đưa vào Git.
