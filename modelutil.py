# modelutil.py

import os
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv3D, LSTM, Dense, Dropout, Bidirectional, MaxPool3D, Activation, Reshape, SpatialDropout3D, BatchNormalization, TimeDistributed, Flatten

def load_model():
    model = Sequential()

    # CNN Block
    model.add(Conv3D(128, 3, input_shape=(75,46,140,1), padding='same'))
    model.add(Activation('relu'))
    model.add(MaxPool3D((1,2,2)))

    model.add(Conv3D(256, 3, padding='same'))
    model.add(Activation('relu'))
    model.add(MaxPool3D((1,2,2)))

    model.add(Conv3D(75, 3, padding='same'))
    model.add(Activation('relu'))
    model.add(MaxPool3D((1,2,2)))

    # Reshape for LSTM
    model.add(TimeDistributed(Flatten()))

    # LSTM Block
    model.add(Bidirectional(LSTM(128, kernel_initializer='Orthogonal', return_sequences=True)))
    model.add(Dropout(.5))

    model.add(Bidirectional(LSTM(128, kernel_initializer='Orthogonal', return_sequences=True)))
    model.add(Dropout(.5))

    # Final Dense Layer
    model.add(Dense(41, kernel_initializer='he_normal', activation='softmax'))

    # --- NEW, CORRECTED LOADING METHOD ---
    # Instead of model.load_weights, we use tf.train.Checkpoint to restore
    # the legacy model format into our new Keras 3 model.
    ckpt = tf.train.Checkpoint(model=model)
    latest_checkpoint = tf.train.latest_checkpoint(os.path.join('models'))
    if latest_checkpoint:
        print(f"Restoring from checkpoint: {latest_checkpoint}")
        ckpt.restore(latest_checkpoint).expect_partial()
    else:
        raise FileNotFoundError("Could not find a checkpoint file in the 'models' directory.")

    return model