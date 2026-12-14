import os
import requests
from flask import Flask, request, jsonify
from flask_cors import CORS
import fal_client

app = Flask(__name__)
CORS(app)

# Keys
FAL_KEY = os.environ.get("FAL_KEY")
MAGE_KEY = os.environ.get("MAGE_API_KEY")

if FAL_KEY:
    os.environ["FAL_KEY"] = FAL_KEY
    fal_client.api_key = FAL_KEY

@app.route('/generate', methods=['POST'])
def generate():
    try:
        data = request.json
        image_data = data.get('image')
        prompt = data.get('prompt')
        is_adult = data.get('is_adult', False)  # new flag
        strength = data.get('strength', 0.75)

        if not image_data or not prompt:
            return jsonify({"error": "Missing image or prompt"}), 400

        if image_data.startswith('data:'):
            image_data = image_data.split(',', 1)[1]

        # Route to Mage for 18+
        if is_adult and MAGE_KEY:
            return generate_mage(image_data, prompt)

        # Default to fal.ai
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
        return jsonify({"image_url": image_url, "prompt": prompt, "provider": "fal"})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

def generate_mage(image_base64, prompt):
    """Call Mage API for adult content"""
    headers = {
        "Authorization": f"Bearer {MAGE_KEY}",
        "Content-Type": "application/json"
    }

    # Using a common Mage image model endpoint (adjust if needed)
    payload = {
        "prompt": prompt,
        "image": f"data:image/jpeg;base64,{image_base64}",
        "strength": 0.7,
        "num_images": 1
    }

    # Example endpoint - check Mage docs for exact model path
    response = requests.post(
        "https://api.mage.space/v1/sdxl/generate",  # or the model you prefer
        headers=headers,
        json=payload,
        timeout=120
    )

    if response.status_code != 200:
        return jsonify({"error": f"Mage error: {response.text}"}), 500

    data = response.json()
    # Adjust based on actual Mage response format
    image_url = data.get("images", [{}])[0].get("url") or data.get("output", [None])[0]

    if not image_url:
        return jsonify({"error": "No image returned from Mage", "raw": data}), 500

    return jsonify({"image_url": image_url, "prompt": prompt, "provider": "mage"})

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        "status": "ok",
        "fal_key": "set" if FAL_KEY else "missing",
        "mage_key": "set" if MAGE_KEY else "missing"
    })

if __name__ == '__main__':
    print("Starting OutfitAI backend...")
    app.run(host='0.0.0.0', port=5000, debug=True)
