import tensorflow as tf
@tf.keras.utils.register_keras_serializable(package='IncrementalValueComparison')
def factual_bce(y_true,y_pred):
    t=y_true[:,0];y=y_true[:,1]
    observed=(1.-t)*y_pred[:,0]+t*y_pred[:,1]
    return tf.keras.backend.binary_crossentropy(y,observed)
def load_checkpoint(path):
    return tf.keras.models.load_model(path,custom_objects={'factual_bce':factual_bce,'IncrementalValueComparison>factual_bce':factual_bce})
