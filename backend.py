import os
import time
import requests
from flask import Flask, request, jsonify
from flask_cors import CORS
import fal_client

app = Flask(__name__)
CORS(app)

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
        is_adult = data.get('is_adult', False)
        strength = data.get('strength', 0.75)

        if not image_data or not prompt:
            return jsonify({"error": "Missing image or prompt"}), 400

        if image_data.startswith('data:'):
            image_data = image_data.split(',', 1)[1]

        if is_adult and MAGE_KEY:
            return generate_mage(image_data, prompt)

        # fal.ai for regular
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
    headers = {
        "Authorization": f"Bearer {MAGE_KEY}",
        "Content-Type": "application/json"
    }

    # Start generation with stable_diffusion_xl
    payload = {
        "prompt": prompt,
        "image": f"data:image/jpeg;base64,{image_base64}",
        "strength": 0.7
    }

    start = requests.post(
        "https://api.mage.space/v1/stable_diffusion_xl/generate",
        headers=headers,
        json=payload,
        timeout=30
    )

    if start.status_code not in (200, 202):
        return jsonify({"error": f"Mage start error: {start.text}"}), 500

    start_data = start.json()
    request_id = start_data.get("request_id")
    status_url = start_data.get("status_url")

    if not request_id and not status_url:
        return jsonify({"error": "No request_id from Mage", "raw": start_data}), 500

    # Poll for result (max ~2 minutes)
    poll_url = status_url or f"https://api.mage.space/v1/requests/{request_id}"
    for _ in range(40):
        time.sleep(3)
        poll = requests.get(poll_url, headers=headers, timeout=15)
        if poll.status_code != 200:
            continue
        poll_data = poll.json()
        status = poll_data.get("status")
        if status == "completed" or status == "succeeded":
            result = poll_data.get("result", {})
            image_url = result.get("url") or (result.get("images") or [None])[0]
            if image_url:
                return jsonify({"image_url": image_url, "prompt": prompt, "provider": "mage"})
            return jsonify({"error": "Completed but no image URL", "raw": poll_data}), 500
        if status in ("failed", "error"):
            return jsonify({"error": f"Mage failed: {poll_data}"}), 500

    return jsonify({"error": "Mage timed out"}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify
