import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, InputLayer

# Загрузка данных
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Нормализация и добавление канала
x_train = x_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
x_test = x_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0

# VGG-подобная модель
model = Sequential([
    InputLayer(input_shape=(28, 28, 1), name='input'),

    # Block 1
    Conv2D(64, (3, 3), activation='relu', padding='same', name='block1_conv1'),
    Conv2D(64, (3, 3), activation='relu', padding='same', name='block1_conv2'),
    MaxPooling2D((2, 2), name='block1_pool'),

    # Block 2
    Conv2D(128, (3, 3), activation='relu', padding='same', name='block2_conv1'),
    Conv2D(128, (3, 3), activation='relu', padding='same', name='block2_conv2'),
    MaxPooling2D((2, 2), name='block2_pool'),

    # Block 3 (укороченный для MNIST)
    Conv2D(256, (3, 3), activation='relu', padding='same', name='block3_conv1'),
    Conv2D(256, (3, 3), activation='relu', padding='same', name='block3_conv2'),
    MaxPooling2D((2, 2), name='block3_pool'),

    Flatten(name='flatten'),
    Dense(256, activation='relu', name='fc1'),
    Dense(10, activation='softmax', name='output')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Вывод информации о фильтрах до обучения
print("=" * 50)
print("Информация о фильтрах в сверточных слоях:")
print("=" * 50)
for layer in model.layers:
    if isinstance(layer, Conv2D):
        filters, bias = layer.get_weights()
        print(
            f"{layer.name} | Размер фильтров: {filters.shape} | Мин: {filters.min():.4f} | Макс: {filters.max():.4f}")
print("=" * 50 + "\n")

# Обучение модели
history = model.fit(x_train, y_train, epochs=10, validation_data=(x_test, y_test))


# Визуализация фильтров
def visualize_filters(layer_name, n_filters=6, cols=3):
    layer = model.get_layer(layer_name)
    filters, bias = layer.get_weights()

    f_min, f_max = filters.min(), filters.max()
    filters = (filters - f_min) / (f_max - f_min)

    rows = int(np.ceil(n_filters / cols))
    fig = plt.figure(figsize=(cols * 3, rows * 3))
    fig.suptitle(f'Фильтры слоя {layer_name} ({filters.shape[3]} фильтров)', y=1.05)

    for i in range(n_filters):
        plt.subplot(rows, cols, i + 1)
        plt.imshow(filters[:, :, 0, i], cmap='viridis')
        plt.axis('off')
        plt.title(f'Фильтр {i + 1}')

    plt.tight_layout()
    plt.show()


for layer in model.layers:
    if isinstance(layer, Conv2D):
        visualize_filters(layer.name, n_filters=min(32, layer.get_weights()[0].shape[3]))


# Визуализация карт признаков
def visualize_feature_maps(model, img, layer_names):
    outputs = [model.get_layer(name).output for name in layer_names]
    activation_model = tf.keras.Model(inputs=model.input, outputs=outputs)
    activations = activation_model.predict(img)

    for layer_name, layer_activation in zip(layer_names, activations):
        n_features = layer_activation.shape[-1]
        size = layer_activation.shape[1]
        cols = 8
        rows = int(np.ceil(n_features / cols))

        plt.figure(figsize=(cols * 2, rows * 2))
        plt.suptitle(f'Карты признаков: {layer_name} ({n_features} каналов)', y=1.05)

        for i in range(min(32, n_features)):
            plt.subplot(rows, cols, i + 1)
            plt.imshow(layer_activation[0, :, :, i], cmap='viridis')
            plt.axis('off')

        plt.tight_layout()
        plt.show()


img = x_test[0:1]
visualize_feature_maps(model, img, ['block1_conv1', 'block2_conv1', 'block3_conv1'])