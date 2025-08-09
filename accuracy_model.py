from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


# Tải lại mô hình đã lưu
model = load_model('D:/CanhBaoNguGat/driver_sleep_detection_model.keras')

# Đường dẫn đến thư mục chứa dữ liệu test
test_dir = 'D:/CanhBaoNguGat/splitted_Data/test'

# Tạo ImageDataGenerator cho dữ liệu test
test_datagen = ImageDataGenerator(rescale=1./255)

# Dự đoán trên bộ dữ liệu test
test_batches = test_datagen.flow_from_directory(
    test_dir,
    target_size=(224, 224),
    batch_size=16,
    class_mode='binary',
    shuffle=False  # Không shuffle để có thể so sánh kết quả chính xác
)

# Đánh giá mô hình
loss, accuracy = model.evaluate(test_batches)
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy*100:.2f}%")

# Dự đoán trên bộ dữ liệu test
y_pred = model.predict(test_batches)

# In ra các kết quả dự đoán
print("Predictions: ", y_pred)

# Dự đoán trên dữ liệu test
y_true = test_batches.classes  # Nhãn thực tế của dữ liệu test
y_pred = model.predict(test_batches)  # Dự đoán của mô hình

# Chuyển đổi xác suất thành nhãn phân loại (0 hoặc 1)
y_pred_class = np.argmax(y_pred, axis=1)

# Tính toán ma trận nhầm lẫn
cm = confusion_matrix(y_true, y_pred_class)

# In ra ma trận nhầm lẫn
print("Confusion Matrix:")
print(cm)

# Vẽ ma trận nhầm lẫn
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='g', cmap='Blues', xticklabels=['Khong Buon Ngu', 'Buon Ngu'], yticklabels=['Khong Buon Ngu', 'Buon Ngu'])
plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.title('Confusion Matrix')
plt.show()
