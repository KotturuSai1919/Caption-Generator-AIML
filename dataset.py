import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset

class FlickrDataset(Dataset):
    def __init__(self, root_dir, caption_file, vocab, transform=None):
        self.root_dir = root_dir
        self.vocab = vocab
        self.transform = transform

        # Read CSV with two columns: 'image', 'caption'
        df = pd.read_csv(caption_file)
        self.imgs = df['image'].tolist()
        self.captions = df['caption'].tolist()

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, index):
        caption = self.captions[index]
        img_id = self.imgs[index]
        img_path = os.path.join(self.root_dir, img_id)

        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        # Use correct tokens consistent with your vocabulary
        numericalized_caption = [self.vocab.stoi["<START>"]]
        numericalized_caption += self.vocab.numericalize(caption)
        numericalized_caption.append(self.vocab.stoi["<END>"])

        return image, torch.tensor(numericalized_caption)
