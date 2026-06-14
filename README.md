# Coordinated "Fake Review" Group Detector

This repository implements a production-grade machine learning system to detect coordinated fake review syndicates (click farms) targeting product ranking algorithms. The system captures structural context (network topography), temporal dynamics (bursty behaviors), and textual content (sentiment-rating contradiction checks).

---

## 1. System Architecture

The project is structured around a **Multi-Relational (Heterogeneous) Graph** data model and executes via a **Hybrid Ensemble Model** consisting of a Custom PyTorch-based Heterogeneous Graph Neural Network and an XGBoost Classifier.

```
                  ┌──────────────────────┐ ┌─────────────────────┐
                  │ Graph Topology &     │ │ NLP Text Metrics    │
                  │ Structural Features  │ │ & User Behavior Data│
                  └──────────┬───────────┘ └──────────┬──────────┘
                             │                        │
                             ▼                        ▼
                      [ Node Embeddings ]      [ Tabular Vectors ]
                             │                        │
                             └──────────────┬─────────┘
                                            │ (Concatenate)
                                            ▼
                             [ XGBoost Classifier ]
                                            │
                                            ▼
                               [ Final Binary Probability ]
                                   (Fraud vs. Genuine)
```

### Component Breakdown
1. **Data Ingestion & Simulator (`data_generator.py`)**: Simulates a review network representing organic users and coordinated click farm syndicates sharing IP infrastructure and target products.
2. **Graph Mining Engine (`graph_engine.py`)**: Extract topography-level risk signals:
   - **Neighbor Diversity**: Shannon entropy of product categories reviewed by a user (fraud rings display low category diversity).
   - **Degree Centrality**: Identifies infrastructure nodes connected to many newly created accounts.
   - **Louvain Community Detection**: Groups users sharing network infrastructure to detect fraud rings.
3. **NLP Engine (`nlp_engine.py`)**: Utilizes DistilBERT (or a rule-based lexicon fallback) to analyze review text:
   - **Text Embeddings**: Extracts semantic representations.
   - **Contradiction Check**: Measures rating vs. text sentiment inconsistency (e.g., leaving a 5-star rating with highly negative review text to boost product rankings).
4. **Core ML GNN (`gnn_model.py`)**: A custom PyTorch-based Relational GNN that learns user representation vectors from heterogeneous relationships (`WROTE_REVIEW` and `LOGGED_IN_FROM`). Includes a **weighted cross-entropy loss function** to balance the severe class imbalance (95% clean vs. 5% fraud).
5. **Hybrid Ensemble Classifier (`classifier_engine.py`)**: Concatenates GNN structural embeddings with tabular features, training a robust XGBoost classifier optimized for **Precision-Recall AUC (PR-AUC)**.
6. **Explainability (`explainability.py`)**: Uses **SHAP values** to explain how individual features (sentiment contradictions, network degree, or GNN embeddings) triggered fraud predictions.
7. **Scale & MLOps Pipeline (`pipeline.py`)**: Integrates all components and simulates:
   - **The Hot Path (Real-time)**: Dynamic checks for new incoming reviews (calculates text contradiction and IP blacklist matches instantly).
   - **The Cold Path (Batch)**: Scheduled overnight GNN training, Louvain clustering, and risk propagation.

---

## 2. File Structure

- [data_generator.py](file:///C:/Users/khush_ohmjkfo/.gemini/antigravity/scratch/fake_review_detector/data_generator.py): Generates mock review graph dataset.
- [graph_engine.py](file:///C:/Users/khush_ohmjkfo/.gemini/antigravity/scratch/fake_review_detector/graph_engine.py): Extracts network topography features using NetworkX.
- [nlp_engine.py](file:///C:/Users/khush_ohmjkfo/.gemini/antigravity/scratch/fake_review_detector/nlp_engine.py): Sentiment analysis and rating-sentiment contradiction scores.
- [gnn_model.py](file:///C:/Users/khush_ohmjkfo/.gemini/antigravity/scratch/fake_review_detector/gnn_model.py): Custom PyTorch GNN implementation.
- [classifier_engine.py](file:///C:/Users/khush_ohmjkfo/.gemini/antigravity/scratch/fake_review_detector/classifier_engine.py): XGBoost classifier & SHAP explanations.
- [pipeline.py](file:///C:/Users/khush_ohmjkfo/.gemini/antigravity/scratch/fake_review_detector/pipeline.py): Orchestrates training and Hot/Cold paths.
- [test_pipeline.py](file:///C:/Users/khush_ohmjkfo/.gemini/antigravity/scratch/fake_review_detector/test_pipeline.py): Unittests and integration tests.

---

## 3. How to Run the Pipeline

Run the end-to-end pipeline execution:
```bash
python pipeline.py
```

Run the unit and integration tests:
```bash
python test_pipeline.py
```

---

## 4. Evaluation and Performance

Because fraud datasets are highly imbalanced, standard Accuracy is a misleading metric. Instead, the model evaluates on **Precision-Recall Area Under the Curve (PR-AUC)**.
During optimization, a class-weighted cross-entropy loss function is applied:
$$\mathcal{L} = -\sum_{i \in \text{batches}} \left( w \cdot y_i \log(\hat{y}_i) + (1 - y_i) \log(1 - \hat{y}_i) \right)$$
Where $w$ represents the weight multiplier for the minority fraud class.

SHAP values are calculated to provide full explainability for human auditors.
