from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import pandas as pd

def drop_duplicates():
    df = pd.read_csv("Dataset/ai_vs_human_content.csv")
    df = df.drop_duplicates()
    df.to_csv("Dataset/ai_vs_human_content_clean.csv", index=False)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis=-1)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds)
    precision = precision_score(labels, preds)
    recall = recall_score(labels, preds)
    return {"accuracy": acc, "f1": f1, "precision": precision, "recall": recall}
    
def load_myDataset():
    dataset = load_dataset("csv", data_files="Dataset/ai_vs_human_content.csv")
    dataset = dataset.remove_columns(["id","prompt","type","source","topic",
        "word_count","char_count","ai_model","language","complexity_score","is_multiline_code"])
    dataset = dataset.class_encode_column("labels")
    return dataset

def split_dataset(dataset, testSize=0.2):
    train_test_split = dataset["train"].train_test_split(test_size=testSize)
    return train_test_split

def set_tokenizer():
    model_name = "distilroberta-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return tokenizer

def tokenize(batch, tokenizer):
    tokens = tokenizer(batch["content"], padding="max_length", truncation=True)
    tokens["labels"] = batch["labels"]
    return tokens

def tokenize_dataset(dataset, tokenizer):
    dataset = dataset.map(lambda batch: tokenize(batch, tokenizer), batched=True)
    dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    print(dataset["train"][0])
    return dataset

def set_model():
    model_name = "distilroberta-base"
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    return model

def set_training_args():
    training_args = TrainingArguments(
        output_dir="./results",
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=3,
        weight_decay=0.01,
        logging_dir="./logs",
        logging_steps=50
        )
    return training_args

def set_trainer(training_args, model, dataset):
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        compute_metrics=compute_metrics
        )
    return trainer

def train_test_model(trainer):
    trainer.train()
    trainer.evaluate()
    return trainer

def save_model_tokenizer(trainer, tokenizer):
    trainer.save_model("./my_model")
    tokenizer.save_pretrained("./my_tokenizer")

def main():
    drop_duplicates()

    # Set up the components for training and testing the model
    tokenizer = set_tokenizer() 
    model = set_model()
    training_args = set_training_args()

    # Prepare the dataset
    dataset = load_myDataset()
    dataset = split_dataset(dataset) # Split dataset into train and test, 0.2 test size by default
    dataset = tokenize_dataset(dataset, tokenizer)
   
    # Set up the trainer and train/test the model
    trainer = set_trainer(training_args, model, dataset)
    train_test_model(trainer)

    # Save the trained model and tokenizer
    save_model_tokenizer(trainer, tokenizer)

if __name__ == "__main__":
    main()