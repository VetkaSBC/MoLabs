import tensorflow as tf
import matplotlib.pyplot as plt


def build_cnn():
    # Загружаем набор данных MNIST
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    # Нормализуем данные
    x_train, x_test = x_train / 255.0, x_test / 255.0

    # Преобразуем данные в 4D тензор (batch_size, height, width, channels)
    x_train = x_train.reshape(-1, 28, 28, 1)
    x_test = x_test.reshape(-1, 28, 28, 1)

    # Строим модель свёрточной нейронной сети
    model = tf.keras.models.Sequential([
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(10, activation='softmax')  # 10 классов для MNIST
    ])

    # Компилируем модель
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    # Обучаем модель
    model.fit(x_train, y_train, epochs=5, verbose=2)

    # Оценка модели
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
    print(f"Test accuracy: {test_acc:.4f}")

    return model, x_test


def visualize_filters_and_feature_maps(model, x_test):
    # Извлекаем все свёрточные слои модели
    layers = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.Conv2D)]

    for i, layer in enumerate(layers):
        # Получаем фильтры слоя
        filters, biases = layer.get_weights()
        print(f"Layer {i + 1} filters shape: {filters.shape}")

        # Визуализируем фильтры
        plt.figure(figsize=(10, 10))
        for j in range(min(10, filters.shape[-1])):  # Покажем 10 фильтров
            plt.subplot(1, 10, j + 1)
            plt.imshow(filters[:, :, 0, j], cmap='gray')
            plt.axis('off')
        plt.show()

        # Создаем модель для извлечения признаков из слоя
        model_features = tf.keras.models.Model(inputs=model.input, outputs=layer.output)

        # Предсказание признаков для тестового изображения
        feature_maps = model_features.predict(x_test[:1])  # Предсказание для одного изображения

        # Визуализируем feature maps
        plt.figure(figsize=(10, 10))
        for j in range(min(10, feature_maps.shape[-1])):  # Покажем 10 feature maps
            plt.subplot(1, 10, j + 1)
            plt.imshow(feature_maps[0, :, :, j], cmap='gray')
            plt.axis('off')
        plt.show()


# Строим и обучаем модель
model, x_test = build_cnn()

# Визуализируем фильтры и feature maps
visualize_filters_and_feature_maps(model, x_test)