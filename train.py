import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import pandas as pd
import nltk
import time

from dataset import FlickrDataset
from vocabulary import Vocabulary
from model import EncoderCNN, DecoderRNN

nltk.download('punkt')

# ✅ Define collate_fn outside main to avoid pickling issues
def my_collate_fn(batch):
    return zip(*batch)

def main():
    # ✅ 1. Transform
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406),
                             (0.229, 0.224, 0.225))
    ])

    # ✅ 2. Load captions
    caption_file = "DATASET/captions.txt"
    df = pd.read_csv(caption_file)
    captions = df['caption'].tolist()

    # ✅ 3. Build vocabulary
    vocab = Vocabulary(freq_threshold=20)  # Higher threshold = smaller vocab
    vocab.build_vocabulary(captions)

    # ✅ 4. Create dataset
    dataset = FlickrDataset(
        root_dir="DATASET/Images",
        caption_file=caption_file,
        vocab=vocab,
        transform=transform
    )

    print(f"Total samples in dataset: {len(dataset)}")

    # ✅ 5. DataLoader
    loader = DataLoader(
        dataset=dataset,
        batch_size=64,  # Increase for faster training
        shuffle=True,
        collate_fn=my_collate_fn,
        num_workers=4,  # Use 0 if your system still fails
        pin_memory=True if torch.cuda.is_available() else False
    )

    # ✅ 6. Model setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = EncoderCNN(embed_size=256).to(device)
    decoder = DecoderRNN(embed_size=256, hidden_size=256, vocab_size=len(vocab), num_layers=1).to(device)

    criterion = nn.CrossEntropyLoss()
    params = list(decoder.parameters()) + list(encoder.fc.parameters())
    optimizer = torch.optim.Adam(params, lr=1e-3)

    # ✅ 7. Training
    num_epochs = 5
    start_time = time.time()

    for epoch in range(num_epochs):
        total_loss = 0
        for idx, (imgs, caps) in enumerate(loader):
            imgs = torch.stack(imgs).to(device)
            caps = torch.nn.utils.rnn.pad_sequence(caps, batch_first=True).to(device)

            features = encoder(imgs)
            outputs = decoder(features, caps[:, :-1])
            loss = criterion(outputs.reshape(-1, outputs.shape[2]), caps[:, 1:].reshape(-1))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            if idx % 100 == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}], Step [{idx}/{len(loader)}], Loss: {loss.item():.4f}")

        avg_loss = total_loss / len(loader)
        print(f"Epoch [{epoch+1}/{num_epochs}] completed. Avg Loss: {avg_loss:.4f}")

    elapsed = time.time() - start_time
    print(f"Training completed in {elapsed:.2f} seconds")

    # ✅ 8. Save models
    torch.save(encoder.state_dict(), "encoder.pth")
    torch.save(decoder.state_dict(), "decoder.pth")
    print("Models saved as encoder.pth and decoder.pth")

# ✅ Run with multiprocessing protection
if __name__ == '__main__':
    main()
