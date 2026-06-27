# Dự Đoán & Phát Hiện Tiếng Ngáy Ngủ Bằng Học Sâu (Deep Learning)

Dự án này sử dụng mô hình Mạng nơ-ron đa tầng (MLP - Multilayer Perceptron) và kỹ thuật trích xuất đặc trưng âm thanh MFCC (Mel-Frequency Cepstral Coefficients) để phân loại và phát hiện tiếng ngáy ngủ từ các file âm thanh `.wav`.

Mục tiêu của dự án là hỗ trợ chẩn đoán và theo dõi các vấn đề liên quan đến giấc ngủ (như chứng ngưng thở khi ngủ - Sleep Apnea) dựa trên phân tích âm thanh.

---

## 📌 Bộ Dữ Liệu (Dataset)
Dự án sử dụng bộ dữ liệu **Snoring Dataset** được tải từ Kaggle thông qua thư viện `kagglehub`:
* **Nguồn dataset:** [Snoring Dataset trên Kaggle](https://www.kaggle.com/datasets/tareqkhanemu/snoring)
* **Quy mô:** Gồm 1000 mẫu âm thanh định dạng `.wav` (mỗi file dài khoảng 1 giây):
  * **500 mẫu tiếng ngáy** (được lưu trong thư mục `1`)
  * **500 mẫu không phải tiếng ngáy** (âm thanh môi trường khác, tiếng thở, tiếng động vật..., được lưu trong thư mục `0`)

---

## 🛠️ Công Nghệ & Thư Viện Sử Dụng
Dự án được xây dựng bằng ngôn ngữ **Python 3** và chạy trên môi trường Jupyter Notebook / Google Colab với các thư viện chính:
* **Xử lý âm thanh:** `librosa`
* **Xây dựng mô hình:** `TensorFlow` & `Keras`
* **Xử lý số liệu:** `numpy`, `pandas`
* **Chia tập dữ liệu:** `scikit-learn`
* **Trực quan hóa đồ thị:** `matplotlib`
* **Tải dữ liệu:** `kagglehub`, `tqdm`

---

## 📐 Luồng Xử Lý (Workflow)

```mermaid
graph TD
    A[Tải dataset từ Kaggle] --> B[Trích xuất đặc trưng MFCC từ file WAV]
    B --> C[Tính trung bình MFCC theo trục thời gian]
    C --> D[Chuẩn bị ma trận đặc trưng X: 1000 x 40 và nhãn y]
    D --> E[Chia tập dữ liệu Train/Test: 80% / 20%]
    E --> F[One-hot encoding cho nhãn phân loại]
    F --> G[Xây dựng & Huấn luyện mô hình MLP]
    G --> H[Đánh giá và Trực quan hóa kết quả]
```

### 1. Trích xuất đặc trưng (Feature Extraction)
* Đọc các file âm thanh `.wav` bằng thư viện `librosa`.
* Trích xuất **40 đặc trưng MFCC** đại diện cho phổ tần số âm thanh của mỗi mẫu.
* Lấy giá trị trung bình (`mean`) theo trục thời gian để có được vector đặc trưng kích thước **40 chiều** cố định cho mỗi mẫu âm thanh.

### 2. Mô hình phân loại (MLP Model Architecture)
Mô hình mạng nơ-ron truyền thẳng (Feedforward Neural Network / Multilayer Perceptron) được thiết kế với cấu trúc:
1. **Input Layer:** Nhận vector đầu vào kích thước `(40,)`.
2. **Dense Layer 1:** 128 nơ-ron, hàm kích hoạt `ReLU`.
3. **Dropout Layer 1:** Tỷ lệ giữ lại `0.3` để tránh Overfitting.
4. **Dense Layer 2:** 64 nơ-ron, hàm kích hoạt `ReLU`.
5. **Dropout Layer 2:** Tỷ lệ giữ lại `0.3`.
6. **Output Layer:** 2 nơ-ron (tương ứng với 2 nhãn 0 và 1), hàm kích hoạt `Softmax` để tính xác suất phân loại.

---

## 📈 Kết Quả Huấn Luyện
Mô hình được huấn luyện với **100 epochs**, kích thước batch (batch size) là **32**, sử dụng bộ tối ưu hóa **Adam** và hàm mất mát **Categorical Crossentropy**.

* **Độ chính xác trên tập huấn luyện (Train Accuracy):** Đạt ~`99%`
* **Độ chính xác trên tập kiểm thử (Validation Accuracy):** Đạt ~`99%`

*(Đồ thị trực quan hóa hàm mất mát (Loss) và độ chính xác (Accuracy) được hiển thị cuối notebook)*

---

## 🚀 Hướng Dẫn Chạy Dự Án

### 1. Cài đặt các thư viện cần thiết:
```bash
pip install numpy librosa tensorflow scikit-learn matplotlib kagglehub tqdm
```

### 2. Cấu hình tài khoản Kaggle (nếu chạy trên máy cá nhân/Colab):
Để tải dữ liệu tự động, bạn cần upload file `kaggle.json` (chứa API Token từ tài khoản Kaggle của bạn) vào thư mục:
* **Linux/macOS/Colab:** `~/.kaggle/`
* **Windows:** `C:\Users\<Tên_User>\.kaggle\`

### 3. Chạy Notebook:
Mở file [phatHienTiengNgayNgu.ipynb](phatHienTiengNgayNgu.ipynb) bằng Jupyter Notebook, VS Code hoặc upload lên Google Colab và chạy tuần tự các cell code để tải dữ liệu, trích xuất đặc trưng, huấn luyện mô hình và xem kết quả.
