from PIL import Image
import torch

def caption_image(image_path, encoder, decoder, vocab, transform, device, max_len=20):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)
    feature = encoder(image)
    output = []
    input = torch.tensor([vocab.stoi["<START>"]]).unsqueeze(0).to(device)

    for _ in range(max_len):
        embedded = decoder.embed(input)
        if len(output) == 0:
            embedded = torch.cat((feature.unsqueeze(1), embedded), dim=1)
        out, _ = decoder.lstm(embedded)
        prediction = decoder.linear(out.squeeze(1))
        predicted = prediction.argmax(1)
        word = vocab.itos[predicted.item()]
        if word == "<END>":
            break
        output.append(word)
        input = predicted.unsqueeze(0)

    return ' '.join(output)
