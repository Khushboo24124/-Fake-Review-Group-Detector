import torch
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch.nn.functional as F

class NLPEngine:
    def __init__(self, model_name="distilbert-base-uncased-finetuned-sst-2-english", use_fallback=False):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_name = model_name
        self.use_fallback = use_fallback
        self.tokenizer = None
        self.model = None
        
        if not self.use_fallback:
            try:
                print(f"Loading transformer model '{model_name}' on {self.device}...")
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
                self.model.to(self.device)
                self.model.eval()
            except Exception as e:
                print(f"Failed to load transformer model ({e}). Falling back to rule-based lexicon sentiment engine.")
                self.use_fallback = True
                
        # Rule-based sentiment lexicons
        self.pos_words = {"amazing", "great", "excellent", "love", "good", "happy", "satisfied", "perfect", "premium", "best"}
        self.neg_words = {"terrible", "broke", "cheap", "garbage", "waste", "disappointed", "horrible", "bad", "worst", "dreadful", "damaged", "trash"}

    def get_sentiment_score_rule_based(self, text):
        """Simple rule-based sentiment calculation in [0, 1] range."""
        words = str(text).lower().split()
        pos_count = sum(1 for w in words if any(pw in w for pw in self.pos_words))
        neg_count = sum(1 for w in words if any(nw in w for nw in self.neg_words))
        
        if pos_count == 0 and neg_count == 0:
            return 0.5  # Neutral
        
        # Calculate sentiment score between 0.0 (negative) and 1.0 (positive)
        diff = pos_count - neg_count
        total = pos_count + neg_count
        score = 0.5 + (diff / (2 * total))
        return float(np.clip(score, 0.0, 1.0))

    def extract_features(self, reviews_df, batch_size=32):
        """
        Processes reviews to extract:
        1. Sentiment Score: POSITIVE score [0, 1]
        2. Contradiction Score: Rating vs Sentiment mismatch
        3. Text Embeddings: Latent representation of the review text (768 dimensions or fallback 10 dimensions)
        """
        sentiment_scores = []
        embeddings = []
        
        print(f"Processing {len(reviews_df)} reviews for NLP features...")
        
        if self.use_fallback:
            for text in reviews_df["review_text"]:
                score = self.get_sentiment_score_rule_based(text)
                sentiment_scores.append(score)
                # Create a simple pseudo-embedding based on word frequencies
                emb = np.zeros(16)
                words = str(text).lower().split()
                for i, w in enumerate(list(self.pos_words)[:8]):
                    if w in words: emb[i] = 1.0
                for i, w in enumerate(list(self.neg_words)[:8]):
                    if w in words: emb[i+8] = 1.0
                embeddings.append(emb)
        else:
            # Tokenize and run DistilBERT
            texts = reviews_df["review_text"].tolist()
            with torch.no_grad():
                for i in range(0, len(texts), batch_size):
                    batch_texts = texts[i:i+batch_size]
                    inputs = self.tokenizer(batch_texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                    
                    # Forward pass
                    outputs = self.model(**inputs, output_hidden_states=True)
                    logits = outputs.logits
                    
                    # Sentiment probability (Class 1 is positive in SST-2)
                    probs = F.softmax(logits, dim=-1)
                    batch_sentiments = probs[:, 1].cpu().numpy()
                    sentiment_scores.extend(batch_sentiments)
                    
                    # Latent representation: mean pool of last hidden state (shape: batch_size, 768)
                    hidden_states = outputs.hidden_states[-1]
                    mask = inputs["attention_mask"].unsqueeze(-1) # batch_size, seq_len, 1
                    masked_hidden = hidden_states * mask
                    sum_hidden = torch.sum(masked_hidden, dim=1)
                    sum_mask = torch.clamp(torch.sum(mask, dim=1), min=1e-9)
                    batch_embeddings = (sum_hidden / sum_mask).cpu().numpy()
                    
                    embeddings.extend(batch_embeddings)
                    
        sentiment_scores = np.array(sentiment_scores)
        embeddings = np.array(embeddings)
        
        # Calculate Contradiction Score
        # ratings scaled to [0, 1] range: 5 stars -> 1.0, 1 star -> 0.0
        ratings_normalized = (reviews_df["rating"].values - 1.0) / 4.0
        
        # Contradiction: rating is high but sentiment is negative
        # Or rating is low but sentiment is positive
        # Formula: |ratings_normalized - sentiment_score|
        contradiction_scores = np.abs(ratings_normalized - sentiment_scores)
        
        nlp_df = pd.DataFrame({
            "user_id": reviews_df["user_id"],
            "product_id": reviews_df["product_id"],
            "sentiment_score": sentiment_scores,
            "contradiction_score": contradiction_scores
        })
        
        return nlp_df, embeddings

if __name__ == "__main__":
    from data_generator import generate_synthetic_data
    users, products, ips, reviews, logins = generate_synthetic_data()
    # Let's test using the rule-based fallback for quick local run
    nlp = NLPEngine(use_fallback=True)
    df, embs = nlp.extract_features(reviews)
    print("NLP Features:")
    print(df.head())
    print("Embeddings shape:", embs.shape)
