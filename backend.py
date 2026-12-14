# OutfitAI Backend - Flux via fal.ai
# Run: python backend.py
# Requires: pip install flask fal-client

import os
from flask import Flask, request, jsonify
from flask_cors import CORS
import fal_client

app = Flask(__name__)
CORS(app)

# Set your fal.ai API key here or as environment variable
# Get one at https://fal.ai/dashboard/keys
FAL_KEY = os.environ.get("FAL_KEY", "YOUR_FAL_API_KEY_HERE")

@app.route('/generate', methods=['POST'])
def generate():
    try:
        data = request.json
        image_data = data.get('image')          # base64 or data URL
        prompt = data.get('prompt')
        strength = data.get('strength', 0.75)   # how much to change (0.5-0.85 recommended)

        if not image_data or not prompt:
            return jsonify({"error": "Missing image or prompt"}), 400

        # Strip data URL prefix if present
        if image_data.startswith('data:'):
            image_data = image_data.split(',', 1)[1]

        # Call Flux image-to-image on fal.ai
        # Using flux/dev image-to-image (good balance for outfit changes)
        result = fal_client.subscribe(
            "fal-ai/flux/dev/image-to-image",
            arguments={
                "image_url": f"data:image/jpeg;base64,{image_data}",
                "prompt": prompt,
                "strength": strength,
                "num_inference_steps": 28,
                "guidance_scale": 3.5,
                "num_images": 1,
                "enable_safety_checker": False,  # Important for 18+ content
            },
            with_logs=False,
        )

        image_url = result["images"][0]["url"]
        return jsonify({"image_url": image_url, "prompt": prompt})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok", "model": "flux-dev-image-to-image"})

if __name__ == '__main__':
    print("Starting OutfitAI backend on http://localhost:5000")
    print("Set your FAL_KEY environment variable or edit the file")
    app.run(host='0.0.0.0', port=5000, debug=True)
