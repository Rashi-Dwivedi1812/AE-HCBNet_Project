import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Input, Conv2D, MaxPooling2D,
                                     GlobalAveragePooling2D, Dense,
                                     Multiply, Reshape, LSTM, Bidirectional,
                                     Flatten)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.datasets import cifar10

from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.decomposition import PCA

# DATA LOADING & PREPROCESSING (CIFAR-10)
(x_train, y_train), (x_test, y_test) = cifar10.load_data()

x_train = x_train.astype("float32") / 255.0
x_test  = x_test.astype("float32") / 255.0

num_classes = 10
y_train_cat = to_categorical(y_train, num_classes)
y_test_cat  = to_categorical(y_test, num_classes)

# CHANNEL ATTENTION MODULE (SE-BLOCK)
def channel_attention(input_feature, ratio=8):
    channel = input_feature.shape[-1]

    shared_layer_one = Dense(channel//ratio, activation='relu')
    shared_layer_two = Dense(channel, activation='sigmoid')

    avg_pool = GlobalAveragePooling2D()(input_feature)
    avg_pool = shared_layer_one(avg_pool)
    avg_pool = shared_layer_two(avg_pool)

    avg_pool = Reshape((1,1,channel))(avg_pool)
    return Multiply()([input_feature, avg_pool])


# AE-HCBNet MODEL DEFINITION
input_layer = Input(shape=(32, 32, 3))

x = Conv2D(32, (3,3), activation='relu', padding='same')(input_layer)
x = MaxPooling2D((2,2))(x)

x = Conv2D(64, (3,3), activation='relu', padding='same')(x)
x = MaxPooling2D((2,2))(x)

x = channel_attention(x)

x = Flatten()(x)
x = Reshape((1, -1))(x)

x = Bidirectional(LSTM(64))(x)

output = Dense(num_classes, activation='softmax')(x)

model = Model(inputs=input_layer, outputs=output)
model.compile(optimizer=Adam(1e-4),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# MODEL TRAINING
history = model.fit(
    x_train, y_train_cat,
    epochs=20,
    batch_size=32,
    validation_split=0.15
)

# TRAINING & VALIDATION ACCURACY PLOT (FIGURE 2)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.grid()
plt.show()

# CONFUSION MATRIX PLOT (FIGURE 3)
y_pred = np.argmax(model.predict(x_test), axis=1)
y_true = y_test.flatten()

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=False, cmap="Blues")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")
plt.show()

# ROC CURVE PLOT (FIGURE 4)
y_prob = model.predict(x_test)

fpr, tpr, _ = roc_curve(y_test_cat.ravel(), y_prob.ravel())
roc_auc = auc(fpr, tpr)

plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0,1], [0,1], linestyle='--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid()
plt.show()

# PCA VISUALIZATION
features = model.layers[-2].output
feature_model = Model(inputs=model.input, outputs=features)

deep_features = feature_model.predict(x_train)

pca = PCA(n_components=128)
reduced_features = pca.fit_transform(deep_features)
