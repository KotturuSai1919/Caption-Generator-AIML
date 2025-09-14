from flask import Flask, request, render_template
import os
from model import EncoderCNN, DecoderRNN
from vocabulary import Vocabulary
from eval_utils import caption_image
import pandas as pd
import torch
import torchvision.transforms as transforms

app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load vocabulary
try:
    df = pd.read_csv("DATASET/captions.txt")
    captions = df['caption'].tolist()
    vocab = Vocabulary(freq_threshold=5)
    vocab.build_vocabulary(captions)
    print(f"Vocabulary size: {len(vocab)}")
except Exception as e:
    print(f"Error loading vocabulary: {e}")
    vocab = None

# Load models
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

encoder = EncoderCNN(embed_size=256).to(device)
decoder = DecoderRNN(embed_size=256, hidden_size=512, vocab_size=len(vocab), num_layers=1).to(device)

try:
    encoder.load_state_dict(torch.load("encoder.pth", map_location=device))
    decoder.load_state_dict(torch.load("decoder.pth", map_location=device))
    encoder.eval()
    decoder.eval()
    print("Models loaded successfully.")
except Exception as e:
    print(f"Error loading models: {e}")

# Image transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])


@app.route("/", methods=["GET", "POST"])
def index():
    caption = None
    image_path = None
    error = None

    if request.method == "POST":
        file = request.files.get("image")
        if file and file.filename != '':
            try:
                filename = file.filename
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)
                image_path = filepath
                caption = caption_image(filepath, encoder, decoder, vocab, transform, device)
            except Exception as e:
                error = f"Error processing image: {str(e)}"
        else:
            error = "No image selected"

    return render_template("index.html",
                           image_path=image_path,
                           caption=caption,
                           error=error)


if __name__ == "__main__":
    app.run(debug=True)