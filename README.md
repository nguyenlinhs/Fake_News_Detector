# Fake News Detection (TF-IDF + Passive-Aggressive Classifier)

Hệ thống phân loại tin tức nhị phân (**Real** vs. **Fake**) trên văn bản tiếng Anh sử dụng pipeline xử lý ngôn ngữ tự nhiên (NLP), biểu diễn đặc trưng **TF-IDF**, mô hình học trực tuyến **Passive-Aggressive Classifier (PAC)** và giao diện web **Flask** phục vụ suy luận thời gian thực.

---

## 1. Tổng quan phương pháp

Hệ thống xử lý bài toán phân loại văn bản $d \mapsto \hat{y} \in \{0, 1\}$ (`0`: Real News, `1`: Fake News) theo luồng xử lý thống nhất giữa huấn luyện và suy luận:

```mermaid
flowchart LR
    A["Raw Text (d)"] --> B["Regex & Lowercase"]
    B --> C["Tokenize & Stopwords"]
    C --> D["WordNet Lemmatizer"]
    D --> E["TfidfVectorizer (146,627 dims)"]
    E --> F["PassiveAggressiveClassifier"]
    F --> G["Label (0/1) + Sigmoid Confidence"]
```

### Tiền xử lý & Trích xuất đặc trưng
1. **Chuẩn hóa chuỗi**: Loại bỏ ký tự không phải chữ cái bằng `re.sub(r'[^a-zA-Z\s]', '', text)` và chuyển về chữ thường.
2. **Tách từ & Lọc nhiễu**: Tách token bằng `nltk.word_tokenize` và loại bỏ từ dừng tiếng Anh (`nltk.corpus.stopwords`).
3. **Chuẩn hóa hình thái (Lemmatization)**: Quy đổi từ về dạng từ điển gốc bằng `WordNetLemmatizer`.
4. **Vector hóa TF-IDF**: Dùng `TfidfVectorizer` (chuẩn hóa $L_2$ mặc định của `scikit-learn`) ánh xạ ngữ liệu thành vector thưa trong không gian $\mathbb{R}^{146{,}627}$.

### Mô hình & Suy luận
- **Passive-Aggressive Classifier (PAC)** *(Crammer et al., 2006)*: Thuật toán học trực tuyến dựa trên biên (margin-based) tối ưu hàm mất mát bản lề (hinge loss) $\ell_t = \max(0, 1 - y_t(\mathbf{w}_t^\top \mathbf{x}_t))$, giữ nguyên trọng số khi phân loại đạt biên an toàn và cập nhật tối thiểu $\|\mathbf{w} - \mathbf{w}_t\|_2^2$ khi vi phạm biên.
- **Độ tin cậy suy luận (`webapp-checkpoint.py`)**: Khoảng cách hình học tới siêu phẳng phân tách $z = \mathbf{w}^\top \mathbf{x} + b$ (`decision_function`) được ánh xạ qua hàm Logistic Sigmoid:

$$\text{Confidence (\%)} = \frac{1}{1 + e^{-|z|}} \times 100$$

- **Mô hình đối chứng**: Notebook có cài đặt thêm **Multinomial Naive Bayes** (`MultinomialNB`) để đối sánh baseline trên cùng ma trận TF-IDF.

---

## 2. Dữ liệu & Thiết lập thực nghiệm

| Thành phần | Thông số trong thực nghiệm (`Fake_News_Detector-checkpoint.ipynb`) |
| :--- | :--- |
| **Tệp dữ liệu** | `train.csv` (20,800 mẫu ban đầu; 5 cột: `id`, `title`, `author`, `text`, `label`) |
| **Đặc trưng đầu vào** | Chỉ giữ cột `text` (toàn văn bài báo); loại bỏ `id`, `title`, `author` |
| **Làm sạch dữ liệu** | Loại bỏ 39 dòng khuyết `text` $\rightarrow$ **20,761 mẫu hợp lệ** |
| **Phân chia tập dữ liệu** | Tỷ lệ 80/20 (`test_size=0.2`, `random_state=0`) $\rightarrow$ **16,608 train** / **4,153 test** |
| **Phân bố tập kiểm tra** | Lớp `0` (Real): 2,104 mẫu — Lớp `1` (Fake): 2,049 mẫu |
| **Không gian đặc trưng** | Ma trận thưa TF-IDF kích thước `(16608, 146627)` |

---

## 3. Kết quả thực nghiệm

Kết quả đánh giá `PassiveAggressiveClassifier` trên tập kiểm tra gồm **4,153 mẫu** (trích xuất từ output đã chạy trong notebook):

- **Accuracy**: **95.88%**

| Nhãn | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **0 (Real News)** | 0.96 | 0.96 | 0.96 | 2,104 |
| **1 (Fake News)** | 0.96 | 0.96 | 0.96 | 2,049 |
| **Macro / Weighted Avg** | **0.96** | **0.96** | **0.96** | **4,153** |

> **Ghi chú**: Các cell huấn luyện và so sánh `MultinomialNB` đã được tích hợp trong [Fake_News_Detector-checkpoint.ipynb](Fake_News_Detector-checkpoint.ipynb) (bao gồm confusion matrix và biểu đồ so sánh 4 chỉ số), nhưng chưa được thực thi trong bản checkpoint hiện tại.

---

## 4. Cấu trúc dự án

```text
Fake_News_Detector/
├── Fake_News_Detector-checkpoint.ipynb      # Notebook EDA, tiền xử lý, huấn luyện & đánh giá
├── Fake_News_Detector-checkpoint.ipynb.bak  # Bản sao lưu notebook
├── webapp-checkpoint.py                     # Flask app chính (port 8080, có tính Confidence %)
├── app.py                                   # Bản Flask khởi tạo ban đầu (tham chiếu ./templates)
├── index.html                               # Trang chủ giao diện web
├── prediction.html                          # Trang nhập văn bản và hiển thị kết quả dự đoán
├── static/                                  # Tài nguyên tĩnh (SVG minh họa, favicon)
├── train.csv                                # Dữ liệu huấn luyện gốc
├── model.pkl                                # Trọng số PassiveAggressiveClassifier đã serialize
├── vector.pkl                               # Đối tượng TfidfVectorizer đã fit
└── README.md
```

---

## 5. Cài đặt & Thực thi

### Yêu cầu môi trường
- Python 3.8 – 3.11 (notebook phát triển trên Python 3.11.2)
- Các thư viện chính: `flask`, `scikit-learn`, `nltk`, `pandas`, `numpy`, `matplotlib`, `seaborn`

### Hướng dẫn chạy

1. **Di chuyển vào thư mục dự án và cài đặt thư viện**:
   ```bash
   cd d:\Fake_News_Detector
   pip install flask pandas numpy scikit-learn seaborn matplotlib nltk
   ```

2. **Tải gói tài nguyên NLTK** *(tùy chọn, `webapp-checkpoint.py` cũng tự động tải khi khởi động)*:
   ```bash
   python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"
   ```

3. **Khởi chạy ứng dụng Web**:
   ```bash
   python webapp-checkpoint.py
   ```
   Truy cập trình duyệt tại `http://127.0.0.1:8080/` (`/` cho trang chủ, `/predict` cho trang kiểm tra tin tức).

4. **Huấn luyện lại mô hình (tùy chọn)**:
   ```bash
   jupyter notebook Fake_News_Detector-checkpoint.ipynb
   ```
   Chạy tuần tự các cell để tái tạo `model.pkl`, `vector.pkl` và xuất báo cáo đánh giá cho cả PAC và MultinomialNB.

---

## 6. Giới hạn kỹ thuật & Hướng mở rộng

- **Phạm vi ngôn ngữ & đặc trưng**: Bộ lọc `[^a-zA-Z\s]` và danh sách stopwords chỉ hỗ trợ văn bản tiếng Anh; mô hình hiện bỏ qua `title` và `author`.
- **Biểu diễn ngữ nghĩa**: TF-IDF dạng bag-of-words chưa nắm bắt được thứ tự từ và ngữ cảnh sâu; có thể thử nghiệm n-gram (`ngram_range=(1, 2)`) hoặc các mô hình Transformer (ví dụ BERT/RoBERTa).
- **Hiệu chuẩn xác suất**: Điểm tin cậy hiện tại dùng phép biến đổi Sigmoid trên `decision_function` (mang tính heuristic); nếu cần xác suất hậu nghiệm được hiệu chuẩn (calibrated probability), có thể bọc mô hình bằng `CalibratedClassifierCV`.

---

## Tài liệu tham khảo

1. Crammer, K., Dekel, O., Keshet, J., Shalev-Shwartz, S., & Singer, Y. (2006). *Online Passive-Aggressive Algorithms*. Journal of Machine Learning Research, 7, 551–585.
2. Scikit-learn Documentation: [TfidfVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html), [PassiveAggressiveClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.PassiveAggressiveClassifier.html), [MultinomialNB](https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.MultinomialNB.html).
