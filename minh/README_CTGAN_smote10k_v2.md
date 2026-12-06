# SynthGuard – CTGAN trên `smote_10k_v2` (file của leader, bản v2)

Người làm: Nguyễn Hồng Minh (AI) · Gửi: nhóm Cyber, Team Leader

## 1. Đã làm gì

Theo yêu cầu của leader, train **1 CTGAN** trên file `unsw_nb15_attacks_smote_10k_v2.csv` (121.920 dòng, 49 cột, 9 lớp tấn công), có bước hậu xử lý cắt giá trị âm và làm tròn số nguyên. Quy trình giống hệt bản `smote_10k` trước đó (cùng code `fix_pipeline.py`, cùng notebook `08_ctgan_smote10k.ipynb`), chỉ đổi file đầu vào và `TAG = smote10k_v2`.

- Mô hình train trên **toàn bộ 121.920 dòng**, nên "member" của MIA là toàn bộ file train này.
- **Chưa kiểm tra** trùng lặp với `holdout_set` cho bản v2. Với bản v1, kiểm tra cho 0 / 122.318 dòng trùng, nhưng file có dòng SMOTE tự sinh nên con số đó cũng chưa chứng minh được là không rò rỉ. Cần leader xác nhận file `smote_10k_v2` được tạo chỉ từ phần train.
- File v2 có một điểm lạ: các cột mã có rất nhiều giá trị khác nhau (ví dụ `L7_PROTO` 5.981 giá trị, `ICMP_TYPE` 18.946, `PROTOCOL` 239, `MIN_TTL` 208), `L7_PROTO` còn có giá trị lẻ. Có thể SMOTE đã nội suy ra mã không có thật. Cần leader xác nhận có chủ ý không.

## 2. Các file

| File | Nội dung |
|---|---|
| `ctgan_unsw_nb15_smote_10k_smote10k_v2.pt` | Mô hình CTGAN đã train |
| `synthetic_ctgan_unsw_nb15_smote_10k_smote10k_v2.csv` | Dữ liệu sinh ra (90.044 dòng, **chưa lọc**) |
| `best_params_smote10k_v2.json` | Tham số dùng để train (và `tuned_epochs`) |
| `optuna_trials_smote10k_v2.csv` | 8 lần thử Optuna |
| `summary_smote10k_v2.csv` | Tóm tắt kiểm tra |
| `per_class_smote10k_v2.csv` | Số dòng và nhãn khớp theo từng lớp |

## 3. Cách làm

1. **Tiền xử lý** (`fix_pipeline.py`): cột mã (protocol, flags, TTL...) coi là cột rời rạc, giữ 30 mã phổ biến nhất, gộp phần còn lại vào "other" rồi khôi phục bằng mã thật; cột lệch mạnh dùng log1p khi train, đổi ngược khi sinh; bỏ cột hằng và cột ID ngẫu nhiên khi train, đặt lại khi xuất file.
2. **Hậu xử lý**: cắt giá trị âm về 0, không vượt max thật, làm tròn cột nguyên, thay NaN/inf.
3. **Sinh dữ liệu có điều kiện theo nhãn**: yêu cầu từng lớp một, chỉ giữ dòng có nhãn đúng lớp yêu cầu (nhãn không bị ghi đè). Nếu bộ sinh bỏ qua điều kiện thì lớp đó ít dòng hơn dữ liệu thật.
4. **Tune hyperparameter bằng Optuna (TPE)**, 8 lần thử trên mẫu nhỏ (tối đa 1.500 dòng mỗi lớp = 13.500 dòng, chia 70/30: 9.450 train, 4.050 hold-out), không gian tìm kiếm thu hẹp quanh mặc định của CTGAN. Điểm = trung bình của (nhãn khớp macro) và (TSTR macro-F1). Điểm tốt nhất **0,2797** (trial 7), thấp nhất 0,0887; 8 lần thử mất khoảng 14 phút.
5. **Train cuối**: dùng cấu hình tốt nhất, 100 epoch trên toàn bộ file, GPU RTX 3060, **32,2 phút**. Tham số chính: `batch_size 1000`, `pac 1`, `embedding_dim 128`, generator `256x256x256`, discriminator `256x256`, `generator_lr` ≈ 0,000185, `discriminator_lr` ≈ 0,000118 (chi tiết xem `best_params_smote10k_v2.json`).

## 4. Kết quả

| Chỉ số | Kết quả v2 | Kết quả v1 (để so sánh) |
|---|---|---|
| Tỉ lệ dòng không hợp lệ (âm / không nguyên / NaN) | **0,000** | 0,000 |
| Giá trị âm, NaN | 0, 0 | 0, 0 |
| Cột mã hợp lệ (`cat_validity_min`) | 1,000 | 1,000 |
| Dòng sinh ra / dòng thật | 90.044 / 121.920 | 93.260 / 123.977 |
| Nhãn khớp (macro) | **0,184** (ngẫu nhiên với 9 lớp ≈ 0,11) | 0,157 |
| Điểm Optuna tốt nhất | 0,2797 | 0,2902 |
| Thời gian train cuối | 32,2 phút | 34,6 phút |

| Lớp | Dòng thật | Dòng sinh ra | Nhãn khớp v2 | Nhãn khớp v1 | Dòng thiếu v2 |
|---|---|---|---|---|---|
| Exploits | 32.100 | 32.055 | 0,523 | 0,475 | 45 |
| Backdoor | 9.787 | 9.658 | 0,434 | 0,311 | 129 |
| DoS | 9.904 | 9.654 | 0,275 | 0,338 | 250 |
| Shellcode | 9.931 | 4.953 | 0,230 | 0,118 | 4.978 |
| Fuzzers | 21.319 | 12.100 | 0,090 | 0,089 | 9.219 |
| Generic | 9.288 | 8.108 | 0,067 | 0,057 | 1.180 |
| Worms | 9.748 | 6.299 | 0,020 | 0,015 | 3.449 |
| Analysis | 10.000 | 1.064 | 0,012 | 0,009 | 8.936 |
| Reconnaissance | 9.843 | 6.153 | 0,007 | 0,005 | 3.690 |

"Nhãn khớp" = Random Forest train trên dữ liệu thật (chính file train) đoán loại tấn công của từng dòng sinh ra, so với nhãn CTGAN gán.

## 5. Còn hạn chế (cần lưu ý khi dùng)

- **Đã sửa:** giá trị âm, NaN, cột mã sai, cột rác (các lỗi Cyber báo về định dạng dữ liệu).
- **Chưa sửa hết:** nhãn khớp macro mới 0,184. Bốn lớp (Exploits, Backdoor, DoS, Shellcode) khớp rõ trên mức ngẫu nhiên, còn Fuzzers, Generic, Worms, Analysis, Reconnaissance gần như không khớp.
- **Thiếu dòng ở 5 lớp** (Fuzzers 9.219, Analysis 8.936, Shellcode 4.978, Reconnaissance 3.690, Worms 3.449): bộ sinh bỏ qua điều kiện nhãn nên không đủ số dòng yêu cầu. Tổng thiếu 31.876 dòng (bản v1 khoảng 30.700).
- **So sánh v1 và v2 chỉ mang tính tham khảo:** hai file khác nhau, mỗi bản chỉ chạy một lần, chưa lặp nhiều seed, nên chênh lệch 0,157 và 0,184 chưa đủ để kết luận bản v2 tốt hơn.
- Chưa đo "trần" (mức khớp tối đa có thể đạt trên dữ liệu thật), nên chưa biết phần nào do CTGAN và phần nào do các lớp này vốn khó phân biệt.
- Tập hold-out dùng khi tune được cắt từ chính file SMOTE nên điểm tune chỉ để xếp hạng cấu hình, không phải chất lượng tuyệt đối.
- Optuna chỉ chạy 8 lần thử (kết quả tune mang tính tham khảo).
- `cat_validity_min = 1,000` đo theo mã có trong chính file train v2. Nếu SMOTE đã tạo mã không có thật (xem mục 1) thì chỉ số này không chứng minh mã hợp lệ ngoài đời.
- Không kèm bản `_filtered` (lọc theo nhãn khớp), vì bản đó gần như chỉ còn lớp Exploits và không phải bộ lọc quyền riêng tư; chia lô theo điểm MIA nên làm trên file chưa lọc.

## 6. Câu hỏi còn mở với Team Leader

- `smote_10k_v2` có được tạo chỉ từ phần train (D_G), không đụng `holdout_set`?
- Các cột mã trong v2 (`L7_PROTO`, `ICMP_TYPE`, `PROTOCOL`, `MIN_TTL`) có chủ ý nội suy không?
