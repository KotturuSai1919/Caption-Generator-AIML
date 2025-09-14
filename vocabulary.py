from collections import Counter
from nltk.tokenize import TreebankWordTokenizer

class Vocabulary:
    def __init__(self, freq_threshold):
        self.freq_threshold = freq_threshold
        self.itos = {0: "<PAD>", 1: "<START>", 2: "<END>", 3: "<UNK>"}
        self.stoi = {v: k for k, v in self.itos.items()}
        self.tokenizer_engine = TreebankWordTokenizer()  # ✅ Define tokenizer as instance variable

    def __len__(self):
        return len(self.itos)

    def tokenizer(self, text):
        return self.tokenizer_engine.tokenize(text.lower())  # ✅ Use self.tokenizer_engine

    def build_vocabulary(self, sentence_list):
        frequencies = Counter()
        idx = 4
        for sentence in sentence_list:
            for word in self.tokenizer(sentence):
                frequencies[word] += 1
                if frequencies[word] == self.freq_threshold:
                    self.stoi[word] = idx
                    self.itos[idx] = word
                    idx += 1

    def numericalize(self, text):
        return [self.stoi.get(word, self.stoi["<UNK>"]) for word in self.tokenizer(text)]
