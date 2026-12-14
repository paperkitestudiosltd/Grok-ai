import os
import time
import requests
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

FAL_KEY = os.environ.get("FAL_KEY")
MAGE_KEY = os.environ.get("MAGE_API_KEY")

@app.route('/generate', methods=['POST'])
def generate():
    try:
        data = request.json or {}
        image_data = data.get('image')
        prompt = data.get('prompt')
        is_adult = data.get('is_adult', False)

        if not image_data or not prompt:
            return jsonify({"error": "Missing image or prompt"}), 400

        if image_data.startswith('data:'):
            image_data = image_data.split(',', 1)[1]

        if is_adult and MAGE_KEY:
            return generate_mage(image_data, prompt)

        if not FAL_KEY:
            return jsonify({"error": "No FAL_KEY set"}), 500

        import fal_client
        os.environ["FAL_KEY"] = FAL_KEY
        result = fal_client.subscribe(
            "fal-ai/fast-sdxl",
            arguments={
                "image_url": f"data:image/jpeg;base64,{image_data}",
                "prompt": prompt,
                "strength": 0.7,
                "num_inference_steps": 28,
                "enable_safety_checker": False,
            },
        )
        return jsonify({
            "image_url": result["images"][0]["url"],
            "prompt": prompt,
            "provider": "fal"
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

def generate_mage(image_base64, prompt):
    headers = {
        "Authorization": f"Bearer {MAGE_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
    "prompt": f"Photorealistic photo of the same woman wearing {prompt}. Exact same face, same facial features, same expression, same pose, same background. Only change the clothing. High quality, detailed.",
    "image": f"data:image/jpeg;base64,{image_base64}",
    "strength": 0.45
    }

    try:
        start = requests.post(
            "https://api.mage.space/v1/stable_diffusion_xl/generate",
            headers=headers,
            json=payload,
            timeout=30
        )
    except Exception as e:
        return jsonify({"error": f"Mage request failed: {str(e)}"}), 500

    if start.status_code not in (200, 202):
        return jsonify({"error": f"Mage error: {start.text}"}), 500

    data = start.json()
    status_url = data.get("status_url")
    request_id = data.get("request_id")

    if not status_url and request_id:
        status_url = f"https://api.mage.space/v1/requests/{request_id}"

    if not status_url:
        return jsonify({"error": "No status URL from Mage", "raw": data}), 500

    for _ in range(40):
        time.sleep(3)
        try:
            r = requests.get(status_url, headers=headers, timeout=15)
            if r.status_code != 200:
                continue
            p = r.json()
            status = p.get("status", "")
            if status in ("completed", "succeeded"):
                result = p.get("result") or {}
                url = result.get("url")
                if not url and isinstance(result.get("images"), list) and result["images"]:
                    url = result["images"][0]
                if url:
                    return jsonify({"image_url": url, "prompt": prompt, "provider": "mage"})
                return jsonify({"error": "No image in result", "raw": p}), 500
            if status in ("failed", "error"):
                return jsonify({"error": f"Generation failed: {p}"}), 500
        except Exception:
            continue

    return jsonify({"error": "Timed out waiting for Mage"}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        "status": "ok",
        "fal": "yes" if FAL_KEY else "no",
        "mage": "yes" if MAGE_KEY else "no"
    })
