import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import models, layers
from tensorflow.keras.datasets import mnist

# Загрузка и предобработка данных
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train = x_train.reshape(-1, 28, 28, 1).astype("float32") / 255.0
x_test = x_test.reshape(-1, 28, 28, 1).astype("float32") / 255.0

# Построение сверточной нейронной сети с пулингом
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1), name='conv1'),
    layers.MaxPooling2D((2, 2), name='pool1'),
    layers.Conv2D(64, (3, 3), activation='relu', name='conv2'),
    layers.MaxPooling2D((2, 2), name='pool2'),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])

# Компиляция модели
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Обучение модели
model.fit(x_train, y_train, epochs=5, batch_size=64, validation_split=0.1)

# Оценка на тестовой выборке
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"Test accuracy: {test_acc:.4f}")

# Визуализация фильтров первого сверточного слоя
def visualize_filters(layer_name):
    layer = model.get_layer(name=layer_name)
    filters, biases = layer.get_weights()
    n_filters = min(filters.shape[3], 6)
    fig, axs = plt.subplots(1, n_filters, figsize=(20, 5))
    for i in range(n_filters):
        f = filters[:, :, 0, i]
        axs[i].imshow(f, cmap='gray')
        axs[i].axis('off')
        axs[i].set_title(f"Filter {i}")
    plt.suptitle(f"Filters in layer {layer_name}")
    plt.show()

visualize_filters("conv1")

# Визуализация feature maps (карт признаков)
def visualize_feature_maps(img_index=0):
    img = x_test[img_index].reshape(1, 28, 28, 1)
    layer_outputs = [layer.output for layer in model.layers if 'conv' in layer.name or 'pool' in layer.name]
    activation_model = models.Model(inputs=model.input, outputs=layer_outputs)
    activations = activation_model.predict(img)

    for i, activation in enumerate(activations):
        n_features = activation.shape[-1]
        size = activation.shape[1]
        display_grid = np.zeros((size, size * n_features))
        for j in range(n_features):
            display_grid[:, j * size:(j + 1) * size] = activation[0, :, :, j]
        scale = 20. / n_features
        plt.figure(figsize=(scale * n_features, scale))
        plt.title(f'Feature maps from layer {i + 1}')
        plt.grid(False)
        plt.imshow(display_grid, aspect='auto', cmap='viridis')
        plt.show()

visualize_feature_maps(img_index=0)