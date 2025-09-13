import numpy as np
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.utils import to_categorical

(x_train, y_train), (x_test, y_test) = mnist.load_data()

# нормализация и расширение размерности
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0
x_train = np.expand_dims(x_train, -1)  # (60000, 28, 28, 1)
x_test = np.expand_dims(x_test, -1)

y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

inputs = Input(shape=(28, 28, 1), name='input')

x = Conv2D(32, (3, 3), activation='relu', padding='same', name='block1_conv1')(inputs)
x = Conv2D(32, (3, 3), activation='relu', padding='same', name='block1_conv2')(x)
x = MaxPooling2D((2, 2), name='block1_pool')(x)

x = Conv2D(64, (3, 3), activation='relu', padding='same', name='block2_conv1')(x)
x = Conv2D(64, (3, 3), activation='relu', padding='same', name='block2_conv2')(x)
x = MaxPooling2D((2, 2), name='block2_pool')(x)

x = Flatten(name='flatten')(x)
x = Dense(128, activation='relu', name='fc1')(x)
outputs = Dense(10, activation='softmax', name='predictions')(x)

model = Model(inputs=inputs, outputs=outputs)
model.summary()

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(x_train, y_train, epochs=5, batch_size=128, validation_split=0.1)
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"Test accuracy: {test_acc:.4f}")

for layer in model.layers:
    if 'conv' not in layer.name:
        continue
    filters, bias = layer.get_weights()
    print(f"{layer.name}: filters shape = {filters.shape}")

    f_min, f_max = filters.min(), filters.max()
    filters = (filters - f_min) / (f_max - f_min)

    n_filters = min(filters.shape[3], 6)
    fig = plt.figure(figsize=(10, 5))
    fig.suptitle(f"Filters in {layer.name}", fontsize=16)

    for i in range(n_filters):
        f = filters[:, :, :, i]
        plt.subplot(1, n_filters, i + 1)
        plt.imshow(f[:, :, 0], cmap='gray')  # только 1 канал
        plt.axis('off')
    plt.show()

from tensorflow.keras.models import Model

# выберем одну картинку
img = x_test[0].reshape(1, 28, 28, 1)

# получим выходы со всех conv-слоев
conv_layers = [layer for layer in model.layers if 'conv' in layer.name]
layer_outputs = [layer.output for layer in conv_layers]

# промежуточная модель
activation_model = Model(inputs=model.input, outputs=layer_outputs)
feature_maps = activation_model.predict(img)

# визуализация
for fmap, layer in zip(feature_maps, conv_layers):
    print(f"{layer.name} feature map shape: {fmap.shape}")
    n_filters = min(fmap.shape[-1], 6)
    fig = plt.figure(figsize=(10, 5))
    fig.suptitle(f"Feature maps: {layer.name}", fontsize=16)
    for i in range(n_filters):
        plt.subplot(1, n_filters, i+1)
        plt.imshow(fmap[0, :, :, i], cmap='gray')
        plt.axis('off')
    plt.show()