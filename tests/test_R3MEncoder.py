import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import tensorflow as tf
from R3MEncoder import R3MEncoder

# random tf image (180, 320, 3) uint8 w same shape as DROID frames
image = tf.random.uniform((180, 320, 3), minval=0, maxval=255, dtype=tf.int32)
image = tf.cast(image, tf.uint8)

encoder = R3MEncoder()
embedding = encoder.encode_image(image)

print(f"Input shape:     {image.shape}")
print(f"Embedding shape: {embedding.shape}")
print(f"Embedding dtype: {embedding.dtype}")
print(f"Sample values:   {embedding[:100]}")
