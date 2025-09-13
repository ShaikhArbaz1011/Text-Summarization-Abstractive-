from transformers import PegasusTokenizer, PegasusForConditionalGeneration
from flask import Flask, render_template, request
import time

app = Flask(__name__)

# Load model & tokenizer once at startup
model_name = "google/pegasus-xsum"
tokenizer = PegasusTokenizer.from_pretrained(model_name)
model = PegasusForConditionalGeneration.from_pretrained(model_name)

def generate_summary(text, max_words):
    tokens = tokenizer(text, truncation=True, padding="longest", return_tensors="pt")
    summary_ids = model.generate(
        **tokens,
        max_length=max_words,
        min_length=max(50, max_words // 2),
        num_beams=4,
        length_penalty=2.0,
        early_stopping=True
    )
    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)

@app.route('/', methods=['GET'])
def home():
    return render_template('index.html')

@app.route('/summarize', methods=['POST'])
def summarize():
    summary = None
    error = None
    runtime_ms = None

    text = request.form.get('text')
    try:
        max_words = int(request.form.get('max_words', 150))
    except:
        max_words = 150

    if not text or not text.strip():
        error = "Please enter some text to summarize."
    else:
        try:
            start = time.time()
            summary = generate_summary(text, max_words)
            runtime_ms = int((time.time() - start) * 1000)
        except Exception as e:
            error = f"Error while summarizing: {str(e)}"

    return render_template(
        'index.html',
        summary=summary,
        error=error,
        runtime_ms=runtime_ms,
        model_name=model_name
    )

if __name__ == "__main__":
    app.run(debug=True)
