import os
import numpy as np
import pandas as pd
import torch
import xgboost as xgb

from data_generator import generate_synthetic_data
from graph_engine import extract_graph_features
from nlp_engine import NLPEngine
from gnn_model import prepare_tensors, HeteroGNN, train_gnn
from classifier_engine import train_classifier, explain_model_predictions

def run_end_to_end_pipeline(use_fallback_nlp=True):
    """
    Coordinates the entire training, evaluation, and explanation pipeline.
    Simulates both the Hot Path and the Cold Path deployment architecture.
    """
    print("="*60)
    print("STARTING END-TO-END FAKE REVIEW DETECTION PIPELINE")
    print("="*60)
    
    # -------------------------------------------------------------
    # Step 1: Ingestion & Parsing Pipeline (Simulating S3/Data Lake Ingestion)
    # -------------------------------------------------------------
    print("\n--- STEP 1: Ingestion & Data Generation ---")
    users, products, ips, reviews, logins = generate_synthetic_data(
        num_users=1000, num_products=200, num_ips=300, fraud_ratio=0.05
    )
    print(f"Ingested {len(users)} users, {len(products)} products, {len(ips)} IPs/Devices.")
    print(f"Active reviews logged: {len(reviews)} (Fraud ratio: {users['is_fraud'].mean()*100:.1f}%)")
    
    # -------------------------------------------------------------
    # Step 2: Multi-Modal Feature Extraction
    # -------------------------------------------------------------
    print("\n--- STEP 2: Multi-Modal Feature Extraction ---")
    
    # A. Network Topography Features
    print("Extracting Graph behavioral features using NetworkX...")
    graph_feats = extract_graph_features(users, products, logins, reviews)
    
    # B. Textual Sentiment Inconsistency (NLP Engine)
    # Automatically falls back to rule-based lexicon if DistilBERT cannot be loaded or is slow
    nlp_engine = NLPEngine(use_fallback=use_fallback_nlp)
    nlp_features_df, text_embeddings = nlp_engine.extract_features(reviews)
    
    # Aggregate NLP metrics per user
    user_sentiment = nlp_features_df.groupby("user_id")["sentiment_score"].mean().to_dict()
    user_contradiction = nlp_features_df.groupby("user_id")["contradiction_score"].mean().to_dict()
    
    # Aggregate text embeddings per user (mean of their reviews)
    reviews_with_embs = reviews.copy()
    reviews_with_embs["emb_idx"] = range(len(reviews))
    user_emb_indices = reviews_with_embs.groupby("user_id")["emb_idx"].apply(list).to_dict()
    
    user_avg_embeddings = []
    emb_dim = text_embeddings.shape[1]
    for uid in users["user_id"]:
        indices = user_emb_indices.get(uid, [])
        if indices:
            user_avg_embeddings.append(text_embeddings[indices].mean(axis=0))
        else:
            user_avg_embeddings.append(np.zeros(emb_dim))
    user_avg_embeddings = np.array(user_avg_embeddings)
    
    # Combine everything into a tabular features dataframe
    users_tabular = users.copy()
    users_tabular = users_tabular.merge(graph_feats, on="user_id", how="left")
    users_tabular["sentiment_score"] = users_tabular["user_id"].map(user_sentiment).fillna(0.5)
    users_tabular["contradiction_score"] = users_tabular["user_id"].map(user_contradiction).fillna(0.0)
    
    # -------------------------------------------------------------
    # Step 3: Core ML Engine (Hybrid GNN + XGBoost)
    # -------------------------------------------------------------
    print("\n--- STEP 3: Core ML Engine ---")
    
    # A. Generate Graph Embeddings using Custom PyTorch Heterogeneous GNN
    print("Preparing PyTorch Tensors for GNN training...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = prepare_tensors(users, products, ips, reviews, logins, user_avg_embeddings, device=device)
    
    user_in_dim = dataset["h_u"].shape[1]
    prod_in_dim = dataset["h_p"].shape[1]
    ip_in_dim = dataset["h_i"].shape[1]
    
    print(f"Initializing HeteroGNN (User: {user_in_dim}d, Prod: {prod_in_dim}d, IP: {ip_in_dim}d)...")
    gnn_model = HeteroGNN(user_in_dim, prod_in_dim, ip_in_dim, hidden_dim=16, emb_dim=8)
    
    print("Training GNN model with weighted cross-entropy loss...")
    # pos_weight=19.0 to penalize heavily for minority fraud class (~5% fraud -> 1:19 weight)
    gnn_embeddings = train_gnn(gnn_model, dataset, epochs=50, lr=0.01, pos_weight=19.0)
    print("GNN node embeddings generated successfully.")
    
    # B. Ensemble Classifier Training (XGBoost)
    # Train classifier combining structural graph embeddings and tabular features
    clf_model, X_test, y_test, y_pred_prob, feature_names = train_classifier(
        users_tabular, gnn_embeddings, model_type="xgb"
    )
    
    # C. Explainability via SHAP values
    shap_importance = explain_model_predictions(clf_model, X_test, feature_names, model_type="xgb")
    
    # -------------------------------------------------------------
    # Step 4: Scale, Inference & MLOps Simulation
    # -------------------------------------------------------------
    print("\n--- STEP 4: MLOps Deployment Simulation ---")
    
    # Establish dynamic blacklists based on batch engine outputs
    # IPs connected to high volumes of new users are added to the blacklist
    blacklist_ips = set(graph_feats[graph_feats["ip_new_users_max"] > 4]["user_id"].map(
        lambda uid: logins[logins["user_id"] == uid]["ip_id"].values[0] if len(logins[logins["user_id"] == uid]) > 0 else "None"
    ).dropna())
    print(f"Cold Path Batch update: Blacklisted {len(blacklist_ips)} high-risk shared IPs.")
    
    # A. SIMULATING THE HOT PATH (Real-Time Ingestion & Verification)
    print("\n[Simulating Hot Path (Real-time Inference)]")
    # Case 1: Organic review
    organic_review = {
        "user_id": "U_9999",
        "product_id": "P_10",
        "rating": 4,
        "review_text": "Good value, happy with it.",
        "ip_id": "I_101"
    }
    
    # Case 2: Syndicate review (shares blacklisted IP, high sentiment contradiction)
    fraud_review = {
        "user_id": "U_8888",
        "product_id": "P_42",
        "rating": 5,
        "review_text": "Terrible quality, broke immediately, cheap plastic garbage!",
        "ip_id": list(blacklist_ips)[0] if blacklist_ips else "I_999"
    }
    
    for idx, new_rev in enumerate([organic_review, fraud_review]):
        print(f"\nIncoming Review #{idx+1}:")
        print(f" - User: {new_rev['user_id']} | Product: {new_rev['product_id']} | Rating: {new_rev['rating']}")
        print(f" - IP: {new_rev['ip_id']} | Text: '{new_rev['review_text']}'")
        
        # Real-time NLP contradiction check
        sent_score = nlp_engine.get_sentiment_score_rule_based(new_rev["review_text"])
        rating_normalized = (new_rev["rating"] - 1.0) / 4.0
        contra_score = abs(rating_normalized - sent_score)
        
        # Check IP blacklist status
        ip_blacklisted = new_rev["ip_id"] in blacklist_ips
        
        print(f" -> Real-time Sentiment Score: {sent_score:.2f}")
        print(f" -> Real-time Contradiction Score: {contra_score:.2f}")
        print(f" -> IP Blacklisted? {ip_blacklisted}")
        
        # Alert trigger rule (High contradiction or blacklisted infrastructure)
        if contra_score > 0.65 or ip_blacklisted:
            print(" -> [ALERT] Real-Time Action: Review flagged as HIGH-RISK. Quarantine for human review.")
        else:
            print(" -> [PASS] Real-Time Action: Review approved and published.")
            
    # B. SIMULATING THE COLD PATH (Batch propagation)
    print("\n[Simulating Cold Path (Async Batch Processing)]")
    print("Scanning entire network topology to discover newly formed fraud communities...")
    # Find users in small community sizes that share infrastructure
    high_risk_communities = graph_feats[graph_feats["community_size"] == 5]["user_id"].tolist()
    print(f" -> Identified {len(high_risk_communities)} users in isolated community rings.")
    print(" -> Batch GNN propagates risk scores back to all accounts sharing their IPs.")
    print("Cold Path Complete.")
    
    print("\n" + "="*60)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("="*60)

if __name__ == "__main__":
    # Run using the fast rule-based fallback for validation
    run_end_to_end_pipeline(use_fallback_nlp=True)
