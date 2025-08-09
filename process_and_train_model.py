import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, Flatten, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.utils import class_weight
from collections import Counter
import splitfolders

# Tăng tốc bằng mixed_precision
from tensorflow.keras.mixed_precision import set_global_policy
set_global_policy('mixed_float16')

# Chia dữ liệu
data_dir = r'D:\CanhBaoNguGat'
output_dir = r'D:\CanhBaoNguGat\Splitted_Data'
splitfolders.ratio(data_dir, output=output_dir, seed=1337, ratio=(.8, 0.15, 0.05))

train_dir = os.path.join(output_dir, "train")
val_dir = os.path.join(output_dir, "val")
test_dir = os.path.join(output_dir, "test")

# Tối ưu augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    fill_mode='nearest'
)
val_test_datagen = ImageDataGenerator(rescale=1./255)

# Đọc dữ liệu cho huấn luyện, validation, và kiểm tra
train_batches = train_datagen.flow_from_directory(
    train_dir,
    target_size=(128, 128),  # Giảm kích thước ảnh
    batch_size=16,
    class_mode='binary',  # Sửa thành 'binary' cho phân loại nhị phân
    shuffle=True
)
val_batches = val_test_datagen.flow_from_directory(
    val_dir,
    target_size=(128, 128),
    batch_size=16,
    class_mode='binary',  # Sửa thành 'binary' cho phân loại nhị phân
    shuffle=True
)
test_batches = val_test_datagen.flow_from_directory(
    test_dir,
    target_size=(128, 128),
    batch_size=16,
    class_mode='binary',  # Sửa thành 'binary' cho phân loại nhị phân
    shuffle=False
)

# Tính class_weight nếu dữ liệu mất cân bằng
train_class_labels = train_batches.classes
class_weights = class_weight.compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_class_labels),
    y=train_class_labels
)
class_weights = dict(enumerate(class_weights))

# Xây dựng mô hình
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(128, 128, 3),
)

# Fine-tune toàn bộ tầng cuối
for layer in base_model.layers:
    layer.trainable = False
for layer in base_model.layers[-10:]:
    layer.trainable = True

# Thêm các tầng Dense
x = base_model.output
x = Flatten()(x)
x = Dense(1024, kernel_regularizer=tf.keras.regularizers.l2(0.01))(x)
x = BatchNormalization()(x)
x = tf.keras.layers.ReLU()(x)
x = Dropout(0.5)(x)
x = Dense(512, kernel_regularizer=tf.keras.regularizers.l2(0.01))(x)
x = BatchNormalization()(x)
x = tf.keras.layers.ReLU()(x)
x = Dropout(0.5)(x)
predictions = Dense(1, activation='sigmoid', dtype='float32')(x)  # Chỉ có 1 lớp đầu ra với 'sigmoid'

model = Model(inputs=base_model.input, outputs=predictions)

# Biên dịch mô hình với binary_crossentropy cho phân loại nhị phân
model.compile(optimizer=Adam(learning_rate=0.001),
              loss='binary_crossentropy',  # Sử dụng 'binary_crossentropy'
              metrics=['accuracy'])

# Callbacks
early_stopping = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)

# Huấn luyện mô hình
history = model.fit(
    train_batches,
    epochs=3,
    validation_data=val_batches,
    class_weight=class_weights,
    callbacks=[early_stopping, reduce_lr]
)

# Đánh giá mô hình
train_loss, train_acc = model.evaluate(train_batches)
test_loss, test_acc = model.evaluate(test_batches)

print(f"Train Accuracy: {train_acc*100:.2f}%, Test Accuracy: {test_acc*100:.2f}%")

# Confusion Matrix
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

y_pred = model.predict(test_batches)
y_pred_labels = np.round(y_pred).astype(int)  # Làm tròn giá trị dự đoán thành 0 hoặc 1
y_actual = np.concatenate([test_batches[i][1] for i in range(len(test_batches))])

conf_matrix = confusion_matrix(y_actual, y_pred_labels)
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

print(classification_report(y_actual, y_pred_labels))

# Lưu mô hình
model_save_path = r'D:\CanhBaoNguGat\driver_sleep_detection_model.keras'
model.save(model_save_path)
print(f"Model saved to {model_save_path}")