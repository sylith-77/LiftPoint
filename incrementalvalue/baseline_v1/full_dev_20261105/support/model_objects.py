"""GRU/MLP execution check. Requires TensorFlow; never reads final test data."""
import argparse
import json
import time
import tracemalloc
from pathlib import Path

import numpy as np
import tensorflow as tf
from metrics import evaluate


@tf.keras.utils.register_keras_serializable(package='IncrementalValue')
def factual_bce(y_true,y_pred):
    t=y_true[:,0];y=y_true[:,1]
    observed=(1.-t)*y_pred[:,0]+t*y_pred[:,1]
    return tf.keras.backend.binary_crossentropy(y,observed)


@tf.keras.utils.register_keras_serializable(package='IncrementalValue')
class LengthMask(tf.keras.layers.Layer):
    def call(self,inputs):
        x,l=inputs
        return tf.sequence_mask(tf.cast(l,tf.int32),maxlen=tf.shape(x)[1])
    def compute_output_shape(self,input_shape):return input_shape[0][:2]


def load_checkpoint(path):
    """Import this module before loading, or call this helper in a fresh process."""
    return tf.keras.models.load_model(path, custom_objects={
        'LengthMask':LengthMask, 'factual_bce':factual_bce,
        'IncrementalValue>LengthMask':LengthMask,
        'IncrementalValue>factual_bce':factual_bce})
