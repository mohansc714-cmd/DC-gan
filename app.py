from flask import Flask, render_template, jsonify
import tensorflow as tf
import numpy as np
import io
import base64
from PIL import Image

app = Flask(__name__)

# Load the generator model
# Note: We need to define or import the custom layers if any, but since we used Sequential, 
# it should be fine. However, training might be needed first.
# For the purpose of this demo, we'll try to load it. If it doesn't exist, we'll return an error.
generator = None
try:
    generator = tf.keras.models.load_model('generator_mnist.h5')
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}. Please run train.py first.")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/generate', methods=['POST'])
def generate():
    if generator is None:
        return jsonify({'error': 'Model not loaded. Please train the model first.'}), 500

    # Generate random noise
    noise = tf.random.normal([1, 100])
    # Generate image from noise
    generated_image = generator(noise, training=False)
    
    # Post-process image: [-1, 1] to [0, 255]
    image_np = generated_image[0, :, :, 0].numpy()
    image_np = (image_np * 127.5 + 127.5).astype(np.uint8)
    
    # Convert to PIL Image
    img = Image.fromarray(image_np, mode='L')
    
    # Save to buffer
    buffered = io.BytesIO()
    img.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode('utf-8')
    
    return jsonify({'image': img_str})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
