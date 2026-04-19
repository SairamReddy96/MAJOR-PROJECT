import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.applications import efficientnet_v2
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

# 1. Define class names
CLASS_NAMES = ["e-waste", "non-recyclable", "recyclable"]

# 2. Preprocessing function to add white background if image has alpha
def preprocess_with_white_bg(image, label):
    image = tf.image.resize(image, [224, 224])
    image = tf.cast(image, tf.float32)

    # Handle images with alpha channel
    if image.shape[-1] == 4:
        rgb, alpha = image[..., :3], image[..., 3:]
        white_bg = tf.ones_like(rgb) * 255.0
        print(rgb.shape, alpha.shape, white_bg.shape)   
        image = rgb * (alpha / 255.0) + white_bg * (1 - (alpha / 255.0))

    image = efficientnet_v2.preprocess_input(image)
    return image, label


def main():
    # 3. Load dataset
    train_ds = tf.keras.utils.image_dataset_from_directory(
        'train',
        class_names=CLASS_NAMES,
        image_size=(224, 224),
        batch_size=32,
        validation_split=0.2,
        subset="training",
        seed=42
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        'train',
        class_names=CLASS_NAMES,
        image_size=(224, 224),
        batch_size=32,
        validation_split=0.2,
        subset="validation",
        seed=42
    )

    # 4. Apply white background preprocessing
    train_ds = train_ds.map(preprocess_with_white_bg)
    val_ds = val_ds.map(preprocess_with_white_bg)

    # 5. Prefetch for performance
    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(autotune)
    val_ds = val_ds.prefetch(autotune)

    # 6. Data augmentation (enhanced)
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.2),
        layers.RandomZoom(0.2),
        layers.RandomContrast(0.2),
        layers.RandomBrightness(0.2),
    ])

    # 7. Load EfficientNetV2 base model
    base_model = efficientnet_v2.EfficientNetV2B0(
        input_shape=(224, 224, 3),
        include_top=False,
        weights='imagenet'
    )
    base_model.trainable = False  # Freeze base model initially

    # 8. Build model using EfficientNetV2 (add BatchNorm, more Dropout)
    inputs = layers.Input(shape=(224, 224, 3))
    x = data_augmentation(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(len(CLASS_NAMES), activation='softmax')(x)
    model = models.Model(inputs, outputs)

    # 9. Compile model (use learning rate schedule)
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4)
    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # 10. Early stopping and ReduceLROnPlateau
    early_stop = callbacks.EarlyStopping(
        monitor='val_loss',
        patience=3,
        restore_best_weights=True
    )
    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.2,
        patience=2,
        min_lr=1e-6
    )

    # 11. Train (increase epochs)
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=20,
        callbacks=[early_stop, reduce_lr]
    )

    # 12. Optional: unfreeze and fine-tune EfficientNetV2 (partial unfreeze)
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),  # low LR for fine-tuning
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    history_finetune = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=20,
        callbacks=[early_stop, reduce_lr]
    )

    # 13. Plot accuracy
    plt.plot(history.history['accuracy'] + history_finetune.history['accuracy'], label='Train Acc')
    plt.plot(history.history['val_accuracy'] + history_finetune.history['val_accuracy'], label='Val Acc')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    plt.show()

    # 14. Save the model
    model.save("waste_classifier_efficientnetv2.keras")

    # 15. Additional Metrics and Visualizations
    # Get predictions
    y_pred = []
    y_true = []
    for images, labels in val_ds:
        predictions = model.predict(images)
        y_pred.extend(np.argmax(predictions, axis=1))
        y_true.extend(labels.numpy())

    # Calculate confusion matrix
    cm = confusion_matrix(y_true, y_pred)

    # Plot confusion matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASS_NAMES,
                yticklabels=CLASS_NAMES)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.show()

    # Print classification report (includes precision, recall, F1-score)
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

    # Create bar graph for accuracy comparison
    plt.figure(figsize=(10, 6))
    metrics = ['Training Accuracy', 'Validation Accuracy']
    values = [history.history['accuracy'][-1], history.history['val_accuracy'][-1]]
    plt.bar(metrics, values, color=['blue', 'orange'])
    plt.title('Final Model Accuracy Comparison')
    plt.ylabel('Accuracy')
    plt.ylim(0, 1)
    for i, v in enumerate(values):
        plt.text(i, v + 0.02, f'{v:.2%}', ha='center')
    plt.show()

    # Plot training history with both metrics
    plt.figure(figsize=(12, 4))

    # Plot accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'] + history_finetune.history['accuracy'], label='Train Acc')
    plt.plot(history.history['val_accuracy'] + history_finetune.history['val_accuracy'], label='Val Acc')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)

    # Plot loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'] + history_finetune.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'] + history_finetune.history['val_loss'], label='Val Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()


