# Các lỗi của Synthetic Sample Filter (Component 3)

Code kiểm tra: commit `7ae80f9` ("second implementation"), file `components/synthetic_sample_filter.py`.
Ngày kiểm tra: 26/11/2026. Notebook tái hiện kết quả: [`notebooks/filter_feature_diagnostics.ipynb`](../notebooks/filter_feature_diagnostics.ipynb).

## Tóm tắt

Pipeline gọi `filter_samples(..., oof_threshold=0.6, run_enn=True)` với các tham số còn lại để mặc định.
Bộ lọc khi đó gồm 5 bước nối tiếp: invariant → dedup → OOF ≥ 0.6 → ENN → manifold gate → giới hạn theo deficit.

**Cách kiểm tra:** cho flow tấn công **thật** của tập val (7.945 flow, model chưa thấy lúc fit) đi qua đúng bộ lọc này.
Flow thật đóng vai "synthetic hoàn hảo". Bộ lọc tốt phải giữ lại gần hết.

| Trường hợp | Invariant | OOF ≥ 0.6 | ENN | Manifold | **Qua tất cả** |
|---|---|---|---|---|---|
| A. Flow thật, để nguyên | 4.7% | 53.7% | 62.4% | 93.3% | **2.59%** |
| B. Flow thật + `recompute_derived_features()` (như generator làm) | 12.0% | 43.1% | 32.2% | 0.3% | **0.00%** |

Kết luận: **bộ lọc loại 97–100% dữ liệu kể cả khi mẫu là dữ liệu thật.** Vì vậy CTGAN/TVAE chỉ giữ được vài mẫu
trên hàng chục nghìn (run 1: 331 / 244.434). Nguyên nhân chính nằm ở bộ lọc và bước tính lại feature dẫn xuất,
không phải ở generator.

| # | Lỗi | Mức độ | Vị trí |
|---|---|---|---|
| F1 | Luật `TCP/UDP -> ICMP = 0` sai với dataset | 🔴 Nghiêm trọng | `validate_netflow_invariants()`, `apply_reverse_transform_and_rules()` |
| F2 | Feature dẫn xuất tính lại lệch thang với dữ liệu fit bộ lọc | 🔴 Nghiêm trọng | `recompute_derived_features()` + `fit_oof_predictor()` / `fit_enn()` |
| F3 | Ngưỡng OOF 0.6 cố định, gần như chặn hết lớp hiếm | 🔴 Nghiêm trọng | `filter_samples()`, các lời gọi trong `orchestration/` |
| F4 | ENN loại phần lớn lớp hiếm | 🟠 Cao | `enn_filter()` |
| F5 | Luật "mọi cột ≥ 0" loại nhầm dòng có NaN | 🟠 Cao | `validate_netflow_invariants()` |
| F6 | Giới hạn deficit chọn theo OOF cao nhất, thiên về mẫu "dễ" | 🟡 Trung bình | `filter_samples()` bước 5 |
| F7 | Danh sách cột làm tròn và categorical không khớp với generator | 🟡 Trung bình | `filter_samples()`, `CATEGORICAL_FEATURES` |
| F8 | Tỷ lệ % trong log dùng sai mẫu số | 🟢 Thấp | `filter_samples()` phần in kết quả |
| F9 | ENN chạy vòng lặp Python từng dòng | 🟢 Thấp (tốc độ) | `enn_filter()` |

---

## F1. Luật `TCP/UDP -> ICMP_TYPE = 0` sai 🔴

**Code:**
```python
tcp_udp = df["PROTOCOL"].isin([6, 17])
for icmp_col in ["ICMP_TYPE", "ICMP_IPV4_TYPE"]:
    valid &= ((~tcp_udp) | (df[icmp_col] == 0)).values
```

**Thực tế dữ liệu:**
- Flow tấn công thật vi phạm: **88.06%**. Flow benign thật vi phạm: **81.9%**.
- Ví dụ: `PROTOCOL=6, ICMP_TYPE=42496, ICMP_IPV4_TYPE=166`.
- `ICMP_TYPE // 256 == ICMP_IPV4_TYPE` ở **100%** dòng, tức `ICMP_TYPE = ICMP_IPV4_TYPE * 256 + code`.
  Với flow TCP/UDP, exporter vẫn ghi giá trị vào hai trường này.

**Hậu quả:**
- Bước invariant loại ~88% mẫu synthetic có phân phối giống thật. Đây là lý do chính khiến cột Invariant ở bảng tóm tắt chỉ còn 4.7%.
- `apply_reverse_transform_and_rules()` (Rule B) ép hai cột này về 0. Pipeline hiện không gọi hàm này,
  nhưng nếu gọi thì synthetic sẽ khác real ở hai cột ICMP và bị OOF/C2ST phát hiện.

**Đề xuất:** bỏ luật này ở cả hai hàm. Nếu muốn ràng buộc thì dùng `ICMP_TYPE // 256 == ICMP_IPV4_TYPE`
(đúng 100% trên dữ liệu thật). Tốt hơn là chỉ sinh `ICMP_IPV4_TYPE` + code rồi tính lại `ICMP_TYPE`.

---

## F2. Feature dẫn xuất lệch thang giữa synthetic và dữ liệu fit bộ lọc 🔴

**Vấn đề:** generator gọi `recompute_derived_features()` cho mẫu synthetic trước khi lọc
(`ctgan_generator.py:259`, `tvae_generator.py:275`). Nhưng OOF, ENN và manifold gate được fit trên **dữ liệu thật
chưa tính lại**. Công thức tính lại không khớp với giá trị gốc:

| Cột | Khớp chính xác | Sai số ≤ 1% | Ghi chú |
|---|---|---|---|
| `TCP_FLAGS` | 100% | 100% | Đúng |
| `SRC_TO_DST_SECOND_BYTES` | 0% | 0% | Thật ≈ 0.17–0.98, tính lại ≈ 300–58.000 |
| `DST_TO_SRC_SECOND_BYTES` | 0% | 0.05% | Tương tự |
| `SRC_TO_DST_AVG_THROUGHPUT` | 0.01% | 51.7% | Gần đúng nếu chia cho `FLOW_DURATION` thay vì `DURATION_IN` |
| `DST_TO_SRC_AVG_THROUGHPUT` | 8.35% | 16.5% | Lệch nhiều |

**Hậu quả:** trong không gian signed-log + StandardScaler, mọi mẫu synthetic đều nằm xa dữ liệu thật ở các cột này.
Cổng manifold rơi từ 93.3% xuống **0.3%**, và tỉ lệ qua tất cả các cổng thành **0%** (trường hợp B).

**Đề xuất (chọn một):**
1. Chỉ giữ `TCP_FLAGS` trong `DERIVED_FEATURES`. Các cột còn lại để generator sinh như feature bình thường.
2. Tìm đúng công thức của `*_SECOND_BYTES` trong NetFlow v3 (hiện chưa rõ; tỉ lệ thật / `IN_BYTES` có median ≈ 0.00078).
3. Áp `recompute_derived_features()` cho cả dữ liệu thật trước khi fit bộ lọc **và** IDS, để hai bên cùng thang.

---

## F3. Ngưỡng OOF 0.6 cố định cho mọi lớp 🔴

**Vấn đề:** một ngưỡng chung cho mọi lớp, và Round 3 cũng chỉ tune một ngưỡng chung (0.4–0.8).
Các lớp hiếm bị lẫn với Exploits **ngay trong dữ liệu thật**, nên XGBoost OOF không bao giờ tự tin về chúng.

**Tỷ lệ flow THẬT (val) qua từng cổng:**

| Lớp | n | OOF ≥ 0.6 | ENN | Manifold |
|---|---|---|---|---|
| Analysis | 98 | **0.0%** | 24.5% | 93.9% |
| Backdoor | 311 | **3.2%** | **8.4%** | 93.2% |
| DoS | 430 | **7.9%** | 28.4% | 92.8% |
| Shellcode | 135 | 35.6% | 43.7% | 97.8% |
| Worms | 11 | 45.5% | 36.4% | 81.8% |
| Reconnaissance | 953 | 39.2% | 49.4% | 92.7% |
| Generic | 609 | 48.4% | 60.9% | 96.9% |
| Exploits | 3.239 | 65.3% | 71.7% | 92.8% |
| Fuzzers | 2.159 | 64.1% | 72.0% | 93.2% |

**Hậu quả:** chính các lớp cần synthetic nhất lại gần như không nhận được mẫu nào.
Run 1 giữ 331 mẫu: Generic 159, DoS 80, Reconnaissance 69, Shellcode 22, Backdoor **1**, Analysis **0**, Worms **0**.

**Đề xuất:** ngưỡng theo từng lớp, lấy từ phân phối confidence của flow thật cùng lớp
(ví dụ quantile p10–p20 trên dữ liệu val). Round 3 nên tune hệ số quantile thay vì một ngưỡng tuyệt đối.

---

## F4. ENN loại phần lớn lớp hiếm 🟠

**Code:** giữ mẫu nếu ít nhất 2/3 hàng xóm thật gần nhất cùng lớp.

**Thực tế:** chỉ 62.4% flow thật (val) qua được ENN. Backdoor 8.4%, Analysis 24.5%, DoS 28.4%.
Lý do giống F3: lớp hiếm nằm lẫn trong vùng của Exploits/Fuzzers.

**Đề xuất:** nới thành ≥ 1/3 hàng xóm, chỉ áp ENN cho lớp lớn, hoặc bỏ ENN cho những lớp mà flow thật cũng không qua được.
Manifold gate (~93% trên dữ liệu thật) đã làm phần việc "mẫu phải gần dữ liệu thật cùng lớp" tốt hơn.

---

## F5. Luật "mọi cột số ≥ 0" loại nhầm vì NaN 🟠

**Code:**
```python
valid &= (df[num_cols] >= 0).all(axis=1).values
```

**Thực tế:** dữ liệu thật **không có giá trị âm nào**, nhưng `SRC_TO_DST_SECOND_BYTES` có 4.108 NaN (7.39%).
`NaN >= 0` trả về `False`, nên các dòng này bị coi là vi phạm.

**Đề xuất:** `((df[num_cols] >= 0) | df[num_cols].isna()).all(axis=1)`, hoặc fillna trước khi kiểm tra.

---

## F6. Giới hạn theo deficit chọn mẫu có OOF cao nhất 🟡

**Code:** mỗi lớp lấy `head(n_syn)` sau khi sắp xếp giảm dần theo `OOF_Confidence`.

**Vấn đề:** luôn ưu tiên mẫu "dễ nhất", nằm sâu trong vùng của lớp. Mẫu gần biên quyết định, thứ IDS cần học, bị bỏ.
Synthetic giữ lại vì vậy ít thông tin mới và ít đa dạng.

**Đề xuất:** lấy mẫu ngẫu nhiên (hoặc phân tầng theo confidence) trong số mẫu đã qua các cổng.

---

## F7. Danh sách cột không khớp với generator 🟡

- Bộ lọc dùng `CATEGORICAL_FEATURES` (của SMOTE-NC) để làm tròn. CTGAN và TVAE dùng danh sách riêng
  (`CAT_CANDIDATES`, `TVAE_CODE_COLS`). Ví dụ `MIN_TTL`/`MAX_TTL` (4–5 giá trị) chỉ CTGAN coi là rời rạc.
- `filter_samples()` làm tròn theo `int_round_cols` (12 cột), còn `apply_reverse_transform_and_rules()`
  làm tròn theo `round_cols` (21 cột). Hai hàm trong cùng file dùng hai danh sách khác nhau.

**Đề xuất:** một file schema chung (ví dụ `components/feature_schema.py`) cho mọi component import.

---

## F8. Tỷ lệ % trong log dùng sai mẫu số 🟢

Các mask OOF, ENN và manifold được tính trên `df_rules` (sau invariant và dedup), nhưng % lại chia cho `len(synthetic_df)`
(pool ban đầu). Tỉ lệ in ra thấp hơn tỉ lệ thật của từng cổng, khó biết cổng nào là thủ phạm.

**Đề xuất:** in thêm số lượng đầu vào của từng bước, và chia % theo đầu vào của bước đó.

---

## F9. ENN chạy vòng lặp từng dòng 🟢

`enn_filter()` duyệt `for i in range(len(synthetic_df))`. Với pool ~250.000 mẫu thì chậm.

**Đề xuất:**
```python
agree = (self.real_labels_enn[indices] == synthetic_classes[:, None]).sum(axis=1)
keep_mask = agree >= 2
```

---

## Thứ tự sửa đề xuất

1. **F1**: bỏ luật ICMP. Sửa nhỏ, ảnh hưởng lớn nhất.
2. **F2**: xử lý `*_SECOND_BYTES` và throughput.
3. **F5**: xử lý NaN.
4. **F3 + F4**: ngưỡng OOF theo lớp, nới ENN.
5. **F6–F9**: các cải tiến còn lại.

Sau mỗi bước, chạy lại **mục 6** của notebook `filter_feature_diagnostics.ipynb`.
Mục tiêu: flow thật qua được **≥ 80–90% ở mọi lớp**, trước khi chạy lại cả pipeline (~5 giờ).

## Giới hạn

- Chỉ kiểm tra bằng dữ liệu thật. Pipeline không lưu candidate pool synthetic nên chưa đo trực tiếp trên synthetic của lần chạy mới.
- Chưa rõ công thức đúng của `*_SECOND_BYTES` trong NetFlow v3.
- F6–F9 là nhận xét khi đọc code, chưa đo ảnh hưởng.

---

## Thử nghiệm: bản sửa `synthetic_sample_filter_v2.py`

File [`components/synthetic_sample_filter_v2.py`](../components/synthetic_sample_filter_v2.py) (class `SyntheticSampleFilterV2`)
là bản sao của bộ lọc gốc, đã sửa F1–F6, F8, F9. **File gốc và pipeline chưa bị thay đổi.**

| Sửa | Thay đổi trong v2 |
|---|---|
| F1 | Bỏ luật `TCP/UDP -> ICMP = 0`, thay bằng `ICMP_TYPE // 256 == ICMP_IPV4_TYPE` |
| F2 | `recompute_real_derived=True`: tính lại feature dẫn xuất cho cả dữ liệu thật trước khi fit bộ lọc và trước khi dedup |
| F3 | Ngưỡng OOF theo lớp: `min(0.6, quantile 0.2 của OOF confidence thật của lớp đó)` |
| F4 | ENN: `enn_min_agree=1` (≥ 1/3 hàng xóm cùng lớp) |
| F5 | NaN không bị coi là giá trị âm |
| F6 | Giới hạn deficit: lấy ngẫu nhiên trong số mẫu đã qua (`cap_strategy="random"`) |
| F8 | % mỗi cổng tính theo đầu vào của cổng đó |
| F9 | ENN vector hoá |

### Cách test
Ba pool, tất cả đều đã qua `recompute_derived_features()` giống output của generator:
- **GOOD**: flow tấn công thật của tập val (7.945). Bộ lọc nên **giữ** nhiều.
- **BAD wrong label**: cùng các flow đó nhưng gán sang một lớp sai ngẫu nhiên. Bộ lọc nên **loại** gần hết.
- **BAD shuffled cols**: trong mỗi lớp, mỗi cột bị xáo độc lập (đúng phân phối từng cột, sai cấu trúc chung). Nên **loại** gần hết.

### Kết quả (% pool được giữ)

| Bộ lọc | GOOD ↑ | BAD wrong label ↓ | BAD shuffled ↓ |
|---|---|---|---|
| v1 (gốc) | **0.00** | 0.00 | 0.00 |
| **v2 đầy đủ** | **67.31** | **5.41** | **0.00** |
| v2 nhưng ENN 2/3 | 55.12 | 2.15 | 0.00 |
| v2 nhưng OOF 0.6 chung | 49.15 | 1.42 | 0.00 |
| v2 bỏ ENN | 74.65 | 12.45 | 0.00 |

GOOD theo từng lớp (% giữ):

| Lớp | v1 | v2 đầy đủ | v2 ENN 2/3 | v2 OOF chung | v2 bỏ ENN |
|---|---|---|---|---|---|
| Analysis | 0.0 | 66.3 | 28.6 | 0.0 | 83.7 |
| Backdoor | 0.0 | 25.4 | 7.4 | 2.6 | 72.0 |
| DoS | 0.0 | 48.6 | 27.0 | 5.6 | 75.6 |
| Exploits | 0.0 | 72.5 | 64.1 | 60.3 | 74.5 |
| Fuzzers | 0.0 | 72.9 | 59.9 | 57.9 | 75.2 |
| Generic | 0.0 | 67.8 | 57.0 | 47.0 | 75.5 |
| Reconnaissance | 0.0 | 60.2 | 45.8 | 35.3 | 72.1 |
| Shellcode | 0.0 | 60.0 | 41.5 | 31.1 | 80.0 |
| Worms | 0.0 | 54.5 | 36.4 | 36.4 | 81.8 |

Ngưỡng OOF theo lớp mà v2 dùng: Analysis 0.243, Backdoor 0.029, DoS 0.044, Exploits 0.349, Fuzzers 0.546,
Generic 0.116, Reconnaissance 0.106, Shellcode 0.031, Worms 0.164.

### Nhận xét
- v1 giữ **0%** flow thật sau khi tính lại feature dẫn xuất. v2 giữ **67%** mà vẫn chỉ cho qua 5% mẫu sai nhãn và 0% mẫu xáo cột.
- Mức trần của GOOD là khoảng 75%, do OOF quantile 0.2 (≈ 80%) × manifold (≈ 93%). Muốn cao hơn thì hạ `oof_quantile`.
- **Backdoor** vẫn thấp (25%) vì ENN: flow Backdoor thật nằm giữa vùng Exploits. Bỏ ENN thì Backdoor lên 72%,
  nhưng mẫu sai nhãn lọt qua tăng lên 12%. Đây là đánh đổi cần nhóm quyết định.
- Ngưỡng OOF của Backdoor/DoS/Shellcode rất thấp (0.03–0.04), nên với các lớp này cổng OOF gần như không lọc gì nữa.
  Phần lọc thực sự dựa vào ENN và manifold.
- Chưa test trên synthetic thật từ CTGAN/TVAE (pipeline không lưu pool). Bước tiếp theo: dùng v2 trong pipeline
  hoặc lưu pool rồi chạy qua v2.
