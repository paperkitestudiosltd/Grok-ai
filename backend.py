import os
from flask import Flask, request, jsonify
from flask_cors import CORS
import fal_client

app = Flask(__name__)
CORS(app)

FAL_KEY = os.environ.get("FAL_KEY")
if FAL_KEY:
    os.environ["FAL_KEY"] = FAL_KEY
    fal_client.api_key = FAL_KEY

@app.route('/generate', methods=['POST'])
def generate():
    try:
        data = request.json
        image_data = data.get('image')
        prompt = data.get('prompt')
        strength = data.get('strength', 0.75)

        if not image_data or not prompt:
            return jsonify({"error": "Missing image or prompt"}), 400

        if image_data.startswith('data:'):
            image_data = image_data.split(',', 1)[1]

        # More permissive SDXL model
        result = fal_client.subscribe(
            "fal-ai/fast-sdxl",
            arguments={
                "image_url": f"data:image/jpeg;base64,{image_data}",
                "prompt": prompt,
                "strength": strength,
                "num_inference_steps": 30,
                "guidance_scale": 7.5,
                "num_images": 1,
                "enable_safety_checker": False,
            },
            with_logs=False,
        )

        image_url = result["images"][0]["url"]
        return jsonify({"image_url": image_url, "prompt": prompt})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    key_status = "set" if os.environ.get("FAL_KEY") else "missing"
    return jsonify({"status": "ok", "fal_key": key_status, "model": "fast-sdxl"})

if __name__ == '__main__':
    print("Starting OutfitAI backend...")
    app.run(host='0.0.0.0', port=5000, debug=True)
