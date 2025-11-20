from flask import Flask, request, jsonify
from flask_cors import CORS
from transformers import pipeline

# -------- Initialisation Flask --------
app = Flask(__name__)
CORS(app, origins=["http://localhost:9000"])  # Autoriser ton front UMO

# -------- Modèle NLP : Générateur de texte --------
generator = pipeline("text-generation", model="dbddv01/gpt2-french-small")

# -------- Route test simple --------
@app.route("/")
def home():
    return "✅ Backend Flask en ligne. Endpoint: /api/complete"

# -------- Complétion de texte --------
@app.route("/api/complete", methods=["POST"])
def complete_text():
    data = request.json
    prompt = data.get("prompt", "")
    max_length = int(data.get("max_length", 50))

    if not prompt:
        return jsonify({"error": "❌ Prompt vide"}), 400

    try:
        results = generator(prompt, max_length=max_length, num_return_sequences=1)
        completions = [r["generated_text"] for r in results]
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    return jsonify({"prompt": prompt, "completions": completions})

# -------- Lancer le serveur --------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
