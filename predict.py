from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

def load_model_and_tokenizer(model_path="my_model", tokenizer_path="my_tokenizer"):
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    return model, tokenizer

def predict_text(model, tokenizer, text):
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)

    # Model forward pass
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        preds = torch.argmax(logits, dim=-1).item()

    # Label mapping (0 = human, 1 = ai) → senin eğitimine göre değişebilir
    label_map = {0: "human", 1: "ai"}
    return label_map[preds]

def main():
    text = "u cant say ai to everything bruhh"  # Buraya istediğin text'i gir
    prediction = predict_text(text)
    print(f"Tahmin: {prediction}")

if __name__ == "__main__":
    main()
