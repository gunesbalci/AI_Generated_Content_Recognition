import pandas as pd

def format_merge_datasets():
    dataset1 = pd.read_csv("Dataset/ai_vs_human_content_clean.csv")
    dataset2 = pd.read_csv("Dataset/ai_vs_human_text_2026.csv")
    dataset3 = pd.read_csv("Dataset/balanced_ai_human_prompts.csv")
    dataset4 = pd.read_csv("Dataset/data_for_preprocessing.csv")

    dataset1 = dataset1.drop(columns=["id","prompt","type","source","topic",
        "word_count","char_count","ai_model","language","complexity_score","is_multiline_code"])
    dataset2 = dataset2.drop(columns=["text_id","source_model","domain","topic_hint","word_count",
        "avg_sentence_length","generation_method"])
    dataset4 = dataset4.drop(columns=["id"])

    dataset2 = dataset2[["text_content", "label"]]

    dataset1.columns = ["text", "labels"]
    dataset2.columns = ["text", "labels"]
    dataset3.columns = ["text", "labels"]
    dataset4.columns = ["text", "labels"]

    dataset1["labels"] = dataset1["labels"].map({"human": 0, "ai": 1})
    dataset2["labels"] = dataset2["labels"].map({"human": 0, "ai": 1})
    dataset4["labels"] = dataset4["labels"].map({"Human": 0, "AI": 1})

    dataset1["text"] = dataset1["text"].str.replace("(AI-generated)", "", regex=False)
    dataset1["text"] = dataset1["text"].str.replace("# AI-generated", "", regex=False)
    dataset1["text"] = dataset1["text"].str.replace(r"\s+", " ", regex=True).str.strip()

    df_merged = pd.concat([dataset2, dataset3, dataset4], ignore_index=True)
    df_merged = df_merged.drop_duplicates(subset=["text"])

    df_merged.to_csv("Dataset/final_dataset.csv", index=True)

def prep_daight():
    dataset = pd.read_csv("Dataset/train_v2_drcat_02.csv")

    dataset = dataset.drop(columns=["prompt_name","source","RDizzl3_seven"])
    dataset.columns = ["text", "labels"]
    dataset = dataset.drop_duplicates(subset=["text"])

    dataset.to_csv("Dataset/new_dataset.csv", index=True)

def prep_movieReview():
    dataset = pd.read_csv("Dataset/MovieReviews_Cleaned.csv")

    dataset = dataset.drop(columns=["movie_name"])
    dataset.columns = ["id", "text", "labels"]
    dataset["labels"] = dataset["labels"].map({"anticipation": 0, "sadness": 1,
        "disgust": 2, "fear": 3, "optimism": 4, "anger": 5, "joy": 6, "surprise": 7})

    dataset.to_csv("Dataset/movieReviewPreped.csv", index=False)

def main():
    #format_merge_datasets()
    #prep_daight()
    prep_movieReview()

if __name__ == "__main__":
    main()