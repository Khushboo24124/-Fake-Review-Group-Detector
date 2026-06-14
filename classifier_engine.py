import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score, precision_recall_curve, classification_report
import xgboost as xgb
import lightgbm as lgb
import shap

def train_classifier(user_features_df, gnn_embeddings, model_type="xgb", seed=42):
    """
    Concatenates GNN structural node embeddings with tabular/behavioral features
    and trains a classifier (XGBoost or LightGBM).
    Evaluates the model using Precision-Recall AUC (PR-AUC) due to severe class imbalance.
    """
    # 1. Prepare Feature Matrix
    # Remove user_id and label columns to get input tabular features
    cols_to_exclude = ["user_id", "is_fraud"]
    feature_cols = [c for c in user_features_df.columns if c not in cols_to_exclude]
    
    X_tab = user_features_df[feature_cols].values
    y = user_features_df["is_fraud"].values
    
    # Concatenate tabular features with GNN embeddings
    # gnn_embeddings shape: [num_users, emb_dim]
    X_comb = np.concatenate([X_tab, gnn_embeddings], axis=1)
    
    # Feature names for visualization and explainability
    gnn_feature_names = [f"gnn_emb_{i}" for i in range(gnn_embeddings.shape[1])]
    all_feature_names = feature_cols + gnn_feature_names
    
    # 2. Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_comb, y, test_size=0.2, random_state=seed, stratify=y
    )
    
    # Calculate class weight ratio for scale_pos_weight
    num_neg = np.sum(y_train == 0)
    num_pos = np.sum(y_train == 1)
    scale_pos_weight = num_neg / num_pos if num_pos > 0 else 1.0
    
    # 3. Train Classifier
    if model_type == "xgb":
        print("Training XGBoost Classifier...")
        # Convert to DMatrix for XGBoost
        dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=all_feature_names)
        dtest = xgb.DMatrix(X_test, label=y_test, feature_names=all_feature_names)
        
        params = {
            "max_depth": 5,
            "eta": 0.1,
            "objective": "binary:logistic",
            "eval_metric": "aucpr",
            "scale_pos_weight": scale_pos_weight,
            "seed": seed
        }
        
        # Train
        model = xgb.train(
            params, dtrain, num_boost_round=100,
            evals=[(dtrain, "train"), (dtest, "test")],
            verbose_eval=False
        )
        
        # Predict probabilities
        y_pred_prob = model.predict(dtest)
        
    elif model_type == "lgb":
        print("Training LightGBM Classifier...")
        train_data = lgb.Dataset(X_train, label=y_train, feature_name=all_feature_names)
        test_data = lgb.Dataset(X_test, label=y_test, feature_name=all_feature_names, reference=train_data)
        
        params = {
            "max_depth": 5,
            "learning_rate": 0.1,
            "objective": "binary",
            "metric": "auc_mu", # LightGBM equivalent metrics
            "is_unbalance": True,
            "random_state": seed,
            "verbosity": -1
        }
        
        model = lgb.train(
            params, train_data, num_boost_round=100,
            valid_sets=[train_data, test_data]
        )
        
        y_pred_prob = model.predict(X_test)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
        
    # 4. Evaluation
    pr_auc = average_precision_score(y_test, y_pred_prob)
    print("\n" + "="*50)
    print(f"Evaluation Metrics ({model_type.upper()}):")
    print(f"Precision-Recall AUC (PR-AUC): {pr_auc:.4f}")
    
    y_pred = (y_pred_prob > 0.5).astype(int)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print("="*50 + "\n")
    
    return model, X_test, y_test, y_pred_prob, all_feature_names


def explain_model_predictions(model, X_test, feature_names, model_type="xgb"):
    """
    Uses SHAP to explain model predictions, identifying the contributions
    of graph structural features versus NLP sentiment contradictions.
    """
    print("Calculating SHAP values for explainability...")
    
    # 1. Create SHAP explainer
    if model_type == "xgb":
        explainer = shap.TreeExplainer(model)
        # TreeExplainer output could be logs of odds ratio or probabilities
        shap_values = explainer.shap_values(X_test)
    else: # lgb
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)
        # In newer SHAP versions for LightGBM, shap_values might have shape (num_samples, num_features, 2) or (num_samples, num_features)
        if isinstance(shap_values, list):
            shap_values = shap_values[1] # positive class
            
    # If shap_values is a Explanation object (shap v0.40+)
    if hasattr(shap_values, "values"):
        shap_val_array = shap_values.values
    else:
        shap_val_array = shap_values
        
    # Calculate mean absolute SHAP value for each feature
    mean_abs_shap = np.mean(np.abs(shap_val_array), axis=0)
    
    # Map feature names to mean SHAP value
    feature_importance = pd.DataFrame({
        "Feature": feature_names,
        "Mean_Abs_SHAP": mean_abs_shap
    }).sort_values(by="Mean_Abs_SHAP", ascending=False)
    
    print("\nSHAP Feature Importance (Top Features triggering Fraud flags):")
    for idx, row in feature_importance.head(10).iterrows():
        print(f" - {row['Feature']}: {row['Mean_Abs_SHAP']:.4f}")
        
    return feature_importance

if __name__ == "__main__":
    # Test script
    from data_generator import generate_synthetic_data
    from graph_engine import extract_graph_features
    from nlp_engine import NLPEngine
    from gnn_model import prepare_tensors, HeteroGNN, train_gnn
    import torch
    
    print("Generating data and features...")
    users, products, ips, reviews, logins = generate_synthetic_data()
    
    # Graph Topography
    graph_feats = extract_graph_features(users, products, logins, reviews)
    
    # NLP features
    nlp = NLPEngine(use_fallback=True)
    nlp_df, text_embs = nlp.extract_features(reviews)
    
    # Average NLP scores per user
    user_sentiment = nlp_df.groupby("user_id")["sentiment_score"].mean().to_dict()
    user_contradiction = nlp_df.groupby("user_id")["contradiction_score"].mean().to_dict()
    
    # Average text embeddings per user
    reviews_with_embs = reviews.copy()
    reviews_with_embs["emb_idx"] = range(len(reviews))
    user_emb_indices = reviews_with_embs.groupby("user_id")["emb_idx"].apply(list).to_dict()
    
    user_avg_embs = []
    emb_dim = text_embs.shape[1]
    for uid in users["user_id"]:
        indices = user_emb_indices.get(uid, [])
        if indices:
            user_avg_embs.append(text_embs[indices].mean(axis=0))
        else:
            user_avg_embs.append(np.zeros(emb_dim))
    user_avg_embs = np.array(user_avg_embs)
    
    # Build complete user features DataFrame
    users_with_feats = users.copy()
    users_with_feats["neighbor_diversity"] = users_with_feats["user_id"].map(graph_feats.set_index("user_id")["neighbor_diversity"])
    users_with_feats["ip_degree_max"] = users_with_feats["user_id"].map(graph_feats.set_index("user_id")["ip_degree_max"])
    users_with_feats["ip_new_users_max"] = users_with_feats["user_id"].map(graph_feats.set_index("user_id")["ip_new_users_max"])
    users_with_feats["community_size"] = users_with_feats["user_id"].map(graph_feats.set_index("user_id")["community_size"])
    users_with_feats["sentiment_score"] = users_with_feats["user_id"].map(user_sentiment).fillna(0.5)
    users_with_feats["contradiction_score"] = users_with_feats["user_id"].map(user_contradiction).fillna(0.0)
    
    # GNN embeddings
    dataset = prepare_tensors(users, products, ips, reviews, logins, user_avg_embs)
    model = HeteroGNN(dataset["h_u"].shape[1], dataset["h_p"].shape[1], dataset["h_i"].shape[1], 16, 8)
    gnn_embs = train_gnn(model, dataset, epochs=10)
    
    # Train classifier and explain
    model_clf, X_t, y_t, y_p, feat_names = train_classifier(users_with_feats, gnn_embs, model_type="xgb")
    explain_model_predictions(model_clf, X_t, feat_names, model_type="xgb")
