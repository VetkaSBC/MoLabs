import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt
import numpy as np

# Загрузка данных
(train_images, train_labels), (test_images, test_labels) = mnist.load_data()

# Предобработка
train_images = train_images.reshape((60000, 28, 28, 1)).astype("float32") / 255
test_images = test_images.reshape((10000, 28, 28, 1)).astype("float32") / 255
train_labels = to_categorical(train_labels)
test_labels = to_categorical(test_labels)

# Создание модели
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])

model.summary()

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(train_images, train_labels, epochs=5, batch_size=64, validation_split=0.1)
test_loss, test_acc = model.evaluate(test_images, test_labels)
print("Test accuracy:", test_acc)

# Визуализация фильтров первого сверточного слоя
filters, biases = model.layers[0].get_weights()
filters = (filters - filters.min()) / (filters.max() - filters.min())  # нормализация

n_filters = 6
fig, axs = plt.subplots(1, n_filters, figsize=(15,5))
for i in range(n_filters):
    axs[i].imshow(filters[:, :, 0, i], cmap='gray')
    axs[i].axis('off')
plt.suptitle("Фильтры первого слоя")
plt.show()

# Создание подмодели, чтобы получить вывод после первого свёрточного слоя
from tensorflow.keras.models import Model

# Берем изображение из теста
img = test_images[0].reshape(1, 28, 28, 1)

# Вывод после первого свёрточного слоя
layer_outputs = [layer.output for layer in model.layers if 'conv' in layer.name]
activation_model = Model(inputs=model.input, outputs=layer_outputs)

# Получение feature maps
feature_maps = activation_model.predict(img)

# Визуализация карт признаков первого слоя
first_layer_activation = feature_maps[0]  # Первый conv слой
fig, axs = plt.subplots(4, 8, figsize=(12, 6))
fig.suptitle("Feature Maps первого слоя")
for i in range(32):
    ax = axs[i//8, i%8]
    ax.imshow(first_layer_activation[0, :, :, i], cmap='gray')
    ax.axis('off')
plt.tight_layout()
plt.show()