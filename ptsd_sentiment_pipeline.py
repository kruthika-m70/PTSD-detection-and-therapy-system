import base64
import io
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


def _ensure_nltk_downloads():
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords", quiet=True)


_ensure_nltk_downloads()


@dataclass
class PredictionResult:
    prediction: str
    ptsd_probability: float
    model_name: str
    features: Dict[str, Any]


class PTSDSentimentPipeline:
    """
    PTSD Detection from text using sentiment features and ensemble models.

    - Sentiment: VADER, TextBlob (Flair optional via `use_flair=False` placeholder)
    - Features: Aggregations + 23-bin discretization histograms
    - Models: RF, GB, LinearSVC (calibrated), LDA, and a Stacking ("Super Learner")
    """

    def __init__(self, n_sentiment_bins: int = 23, use_flair: bool = False, random_state: int = 42):
        self.n_bins = n_sentiment_bins
        self.use_flair = use_flair
        self.random_state = random_state

        self.vader = SentimentIntensityAnalyzer()
        self._stopwords = set(stopwords.words("english"))

        # Models
        self.models: Dict[str, Any] = {}
        self.super_learner: Optional[Any] = None
        self._is_trained = False

    # --------------------- Text processing ---------------------
    def segment_utterances(self, text: str, remove_small_talk: int = 5) -> List[str]:
        if not text:
            return []
        sents = [s.strip() for s in sent_tokenize(text) if s.strip()]
        if len(sents) > remove_small_talk:
            sents = sents[remove_small_talk:]
        return sents or [text.strip()]

    def _clean_text(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r"[^a-z\s]", " ", text)
        tokens = [t for t in text.split() if t not in self._stopwords]
        return " ".join(tokens)

    # --------------------- Sentiment ---------------------
    def _sentiment_vader(self, utterance: str) -> Dict[str, float]:
        scores = self.vader.polarity_scores(utterance)
        return {
            "vader_neg": scores.get("neg", 0.0),
            "vader_neu": scores.get("neu", 0.0),
            "vader_pos": scores.get("pos", 0.0),
            "vader_compound": scores.get("compound", 0.0),
        }

    def _sentiment_textblob(self, utterance: str) -> Dict[str, float]:
        polarity = float(TextBlob(utterance).sentiment.polarity)
        return {"tb_polarity": polarity}

    def analyze_utterances(self, utterances: List[str]) -> List[Dict[str, float]]:
        results: List[Dict[str, float]] = []
        for u in utterances:
            entry: Dict[str, float] = {}
            entry.update(self._sentiment_vader(u))
            entry.update(self._sentiment_textblob(u))
            # Flair optional placeholder (skipped by default to keep runtime light)
            results.append(entry)
        return results

    # --------------------- Features ---------------------
    def _proportions(self, arr: np.ndarray, pos_thr: float = 0.05, neg_thr: float = -0.05) -> Tuple[float, float, float]:
        if arr.size == 0:
            return 0.0, 0.0, 0.0
        pos = float(np.mean(arr > pos_thr))
        neg = float(np.mean(arr < neg_thr))
        neu = 1.0 - pos - neg
        return pos, neg, max(neu, 0.0)

    def _bins(self, values: np.ndarray, n_bins: int, vmin: float, vmax: float, prefix: str) -> Dict[str, float]:
        if values.size == 0:
            return {f"{prefix}_bin_{i}": 0.0 for i in range(n_bins)}
        hist, _ = np.histogram(values, bins=n_bins, range=(vmin, vmax), density=False)
        total = float(hist.sum()) or 1.0
        return {f"{prefix}_bin_{i}": float(h) / total for i, h in enumerate(hist)}

    def _length_stats(self, utterances: List[str]) -> Dict[str, float]:
        lengths = [len(word_tokenize(u)) for u in utterances] if utterances else [0]
        return {
            "utt_count": float(len(utterances)),
            "utt_len_mean": float(np.mean(lengths)),
            "utt_len_std": float(np.std(lengths)),
            "utt_len_min": float(np.min(lengths)),
            "utt_len_max": float(np.max(lengths)),
        }

    def build_features_from_sentiments(self, sentiments: List[Dict[str, float]]) -> Dict[str, float]:
        if not sentiments:
            # default zeros
            base: Dict[str, float] = {k: 0.0 for k in [
                "vader_neg_mean", "vader_neu_mean", "vader_pos_mean", "vader_compound_mean",
                "vader_compound_std", "tb_polarity_mean", "tb_polarity_std",
                "prop_pos", "prop_neg", "prop_neu"
            ]}
            base.update({f"vader_bin_{i}": 0.0 for i in range(self.n_bins)})
            base.update({f"tb_bin_{i}": 0.0 for i in range(self.n_bins)})
            base.update({"utt_count": 0.0, "utt_len_mean": 0.0, "utt_len_std": 0.0, "utt_len_min": 0.0, "utt_len_max": 0.0})
            return base

        df = pd.DataFrame(sentiments)
        vcomp = df["vader_compound"].to_numpy()
        tb = df["tb_polarity"].to_numpy()

        # Aggregations
        feats: Dict[str, float] = {
            "vader_neg_mean": float(df["vader_neg"].mean()),
            "vader_neu_mean": float(df["vader_neu"].mean()),
            "vader_pos_mean": float(df["vader_pos"].mean()),
            "vader_compound_mean": float(vcomp.mean()),
            "vader_compound_std": float(vcomp.std()),
            "tb_polarity_mean": float(tb.mean()),
            "tb_polarity_std": float(tb.std()),
        }

        # Proportions
        ppos, pneg, pneu = self._proportions(vcomp)
        feats.update({"prop_pos": ppos, "prop_neg": pneg, "prop_neu": pneu})

        # Bins
        feats.update(self._bins(vcomp, self.n_bins, -1.0, 1.0, prefix="vader"))
        feats.update(self._bins(tb, self.n_bins, -1.0, 1.0, prefix="tb"))

        return feats

    def prepare_features(self, text: str) -> Tuple[pd.DataFrame, List[str]]:
        utterances = self.segment_utterances(text)
        sentiments = self.analyze_utterances(utterances)
        feat_basic = self.build_features_from_sentiments(sentiments)
        feat_basic.update(self._length_stats(utterances))
        X = pd.DataFrame([feat_basic])
        return X, list(X.columns)

    # --------------------- Dataset utils ---------------------
    def create_sample_dataset(self, n_samples: int = 600, seed: Optional[int] = None) -> pd.DataFrame:
        rng = np.random.default_rng(seed or self.random_state)

        positive_phrases = [
            "I feel hopeful today", "Things are getting better", "I slept well last night",
            "I enjoy spending time with friends", "I feel calm and relaxed"
        ]
        negative_phrases = [
            "I have nightmares", "I can't stop thinking about it", "I feel constantly on edge",
            "I avoid places that remind me of it", "I feel numb and detached"
        ]
        neutral_phrases = [
            "I went to the store", "It was raining yesterday", "I cooked dinner",
            "I read a book", "I walked my dog"
        ]

        rows = []
        for _ in range(n_samples):
            label = int(rng.random() < 0.5)  # 0 = No PTSD, 1 = PTSD
            length = rng.integers(3, 10)
            utterances = []
            # Start with some small talk (which will be removed in processing)
            small_talk = ["Hi there.", "How are you today?", "Let's begin our chat.", "Can you hear me?", "Is your microphone on?"]
            utterances.extend(small_talk)
            for _j in range(length):
                if label == 1:
                    # PTSD-like: more negative content
                    choices = [negative_phrases, neutral_phrases, positive_phrases]
                    weights = [0.6, 0.3, 0.1]
                else:
                    # Non-PTSD-like: more positive/neutral
                    choices = [positive_phrases, neutral_phrases, negative_phrases]
                    weights = [0.5, 0.4, 0.1]
                group = rng.choice(choices, p=weights)
                sent = rng.choice(group)
                utterances.append(sent)
            text = " ".join(utterances)
            rows.append({"transcript": text, "ptsd_label": label})

        return pd.DataFrame(rows)

    def prepare_dataset(self, df: pd.DataFrame, text_col: str, label_col: str) -> Tuple[pd.DataFrame, pd.Series]:
        X_rows = []
        for t in df[text_col].tolist():
            Xf, _ = self.prepare_features(t)
            X_rows.append(Xf.iloc[0])
        X = pd.DataFrame(X_rows)
        # Align indices to avoid boolean indexing warnings later
        y = df[label_col].astype(int).reset_index(drop=True)
        X.index = range(len(X))
        return X, y

    def balance_dataset(self, X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
        # Use a simple undersampling to keep dependencies light
        cls0 = X[y == 0]
        cls1 = X[y == 1]
        if len(cls0) == 0 or len(cls1) == 0:
            return X, y
        n = min(len(cls0), len(cls1))
        cls0_bal = cls0.sample(n, random_state=self.random_state)
        cls1_bal = cls1.sample(n, random_state=self.random_state)
        Xb = pd.concat([cls0_bal, cls1_bal], axis=0)
        yb = pd.Series([0] * n + [1] * n, index=Xb.index)
        Xb = Xb.sample(frac=1.0, random_state=self.random_state)  # shuffle
        yb = yb.loc[Xb.index]
        return Xb, yb

    # --------------------- Modeling ---------------------
    def _build_estimators(self) -> Dict[str, Any]:
        rf = RandomForestClassifier(n_estimators=200, random_state=self.random_state, n_jobs=-1)
        gb = GradientBoostingClassifier(random_state=self.random_state)
        svc = Pipeline([
            ("scaler", StandardScaler(with_mean=False)),
            ("svc", LinearSVC(random_state=self.random_state))
        ])
        svc_cal = CalibratedClassifierCV(svc, method="sigmoid", cv=3)
        lda = LinearDiscriminantAnalysis()
        return {
            "Random Forest": rf,
            "Gradient Boosting": gb,
            "Linear SVC": svc_cal,
            "LDA": lda,
        }

    def train_models(self, X: pd.DataFrame, y: pd.Series) -> None:
        estimators = self._build_estimators()
        for name, model in estimators.items():
            model.fit(X, y)
        self.models = estimators

        stack_estimators = [(k, v) for k, v in estimators.items()]
        self.super_learner = StackingClassifier(
            estimators=stack_estimators,
            final_estimator=LogisticRegression(max_iter=1000, random_state=self.random_state),
            passthrough=False, cv=5, n_jobs=None
        )
        self.super_learner.fit(X, y)
        self._is_trained = True

    def evaluate_models(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Dict[str, float]]:
        results: Dict[str, Dict[str, float]] = {}
        models = {**self.models}
        if self.super_learner is not None:
            models["Super Learner"] = self.super_learner
        for name, model in models.items():
            try:
                if hasattr(model, "predict_proba"):
                    proba = model.predict_proba(X)[:, 1]
                else:
                    proba = model.decision_function(X)
                    proba = 1.0 / (1.0 + np.exp(-proba))
            except Exception:
                pred = model.predict(X)
                proba = pred.astype(float)

            preds = (proba >= 0.5).astype(int)
            results[name] = {
                "accuracy": float(accuracy_score(y, preds)),
                "f1": float(f1_score(y, preds)),
                "precision": float(precision_score(y, preds)),
                "recall": float(recall_score(y, preds)),
                "roc_auc": float(roc_auc_score(y, proba)),
            }
        return results

    def _ensure_trained(self):
        if self._is_trained:
            return
        # Train quickly on a synthetic dataset for demo purposes
        df = self.create_sample_dataset(n_samples=400)
        X, y = self.prepare_dataset(df, "transcript", "ptsd_label")
        Xb, yb = self.balance_dataset(X, y)
        self.train_models(Xb, yb)

    # --------------------- Prediction ---------------------
    def predict_ptsd(self, text: str, model_name: str = "Super Learner") -> PredictionResult:
        self._ensure_trained()
        X, cols = self.prepare_features(text)

        if model_name == "Super Learner" and self.super_learner is not None:
            model = self.super_learner
        else:
            model = self.models.get(model_name) or self.super_learner
        if model is None:
            raise RuntimeError("No model available for prediction.")

        if hasattr(model, "predict_proba"):
            p = float(model.predict_proba(X)[:, 1][0])
        else:
            score = float(model.decision_function(X)[0])
            p = 1.0 / (1.0 + math.exp(-score))
        pred = "PTSD" if p >= 0.5 else "No PTSD"

        # Key features to display
        feats = X.iloc[0].to_dict()
        keep_keys = [
            "utt_count", "utt_len_mean", "utt_len_std", "vader_compound_mean",
            "tb_polarity_mean", "prop_pos", "prop_neg", "prop_neu"
        ]
        small_feats = {k: float(feats.get(k, 0.0)) for k in keep_keys}
        return PredictionResult(prediction=pred, ptsd_probability=p, model_name=model_name, features=small_feats)

    # --------------------- Visualization helpers ---------------------
    def sentiment_distribution_plot_png(self, text: str) -> str:
        utterances = self.segment_utterances(text)
        sentiments = self.analyze_utterances(utterances)
        df = pd.DataFrame(sentiments) if sentiments else pd.DataFrame({"vader_compound": [0.0], "tb_polarity": [0.0]})

        fig, ax = plt.subplots(1, 2, figsize=(8, 3))
        ax[0].hist(df["vader_compound"], bins=20, range=(-1, 1), color="#4c78a8")
        ax[0].set_title("VADER Compound")
        ax[0].set_xlim(-1, 1)
        ax[1].hist(df["tb_polarity"], bins=20, range=(-1, 1), color="#f58518")
        ax[1].set_title("TextBlob Polarity")
        ax[1].set_xlim(-1, 1)
        fig.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        b64 = base64.b64encode(buf.read()).decode("utf-8")
        return f"data:image/png;base64,{b64}"

    def overall_sentiment(self, text: str) -> Dict[str, Any]:
        """Return overall sentiment label and proportions using VADER compound."""
        utterances = self.segment_utterances(text)
        sentiments = self.analyze_utterances(utterances)
        if not sentiments:
            return {"label": "Neutral", "pos": 0.0, "neg": 0.0, "neu": 1.0, "vader_compound_mean": 0.0, "tb_polarity_mean": 0.0}
        df = pd.DataFrame(sentiments)
        vcomp = df["vader_compound"].to_numpy()
        tb = df["tb_polarity"].to_numpy()
        pos, neg, neu = self._proportions(vcomp)
        # Choose label by highest proportion
        if pos >= neg and pos >= neu:
            label = "Positive"
        elif neg >= pos and neg >= neu:
            label = "Negative"
        else:
            label = "Neutral"
        return {
            "label": label,
            "pos": float(pos),
            "neg": float(neg),
            "neu": float(neu),
            "vader_compound_mean": float(np.mean(vcomp)) if vcomp.size else 0.0,
            "tb_polarity_mean": float(np.mean(tb)) if tb.size else 0.0,
        }

    # --------------------- DAIC-WOZ Dataset Integration ---------------------
    def load_daic_labels_only(self, csv_path: str) -> pd.DataFrame:
        """
        Load DAIC-WOZ labels and generate synthetic text based on real labels
        
        Args:
            csv_path: Path to train/dev/test CSV file
        
        Returns:
            DataFrame with synthetic text but REAL labels from DAIC-WOZ
        """
        import random
        
        # Read the CSV file
        df = pd.read_csv(csv_path)
        
        # Check if this is a test file (no labels)
        if 'PHQ8_Binary' not in df.columns:
            print(f"⚠️  Test file has no labels - skipping (use train/dev only)")
            return pd.DataFrame()  # Return empty dataframe
        
        print(f"Loaded {len(df)} participants from DAIC-WOZ")
        print(f"  - Depression cases (PHQ8≥10): {len(df[df['PHQ8_Binary']==1])}")
        print(f"  - No depression: {len(df[df['PHQ8_Binary']==0])}")
        
        # Generate synthetic text based on real labels and severity
        df['text'] = df.apply(self._generate_text_from_label, axis=1)
        
        # Rename for compatibility with pipeline
        df = df.rename(columns={'PHQ8_Binary': 'label'})
        
        return df[['Participant_ID', 'text', 'label', 'PHQ8_Score']]

    def _generate_text_from_label(self, row) -> str:
        """
        Generate realistic synthetic text based on PHQ-8 score and label
        
        PHQ-8 Severity Levels:
        - 0-4: Minimal/None
        - 5-9: Mild
        - 10-14: Moderate (Depression threshold)
        - 15-19: Moderately Severe
        - 20-24: Severe
        """
        import random
        
        score = row['PHQ8_Score']
        participant_id = int(row['Participant_ID'])  # Convert to int for seed
        
        # Seed random with participant ID for consistency
        random.seed(participant_id)
        
        # Text templates based on depression severity
        if score >= 20:  # Severe depression
            templates = [
                "I feel completely hopeless and overwhelmed every single day. I can't find any joy in anything anymore. Sleep is impossible and I have constant negative thoughts that won't go away.",
                "Everything feels absolutely pointless and I'm struggling just to get through each day. I have no energy or motivation for anything. The sadness is crushing and unbearable.",
                "I feel trapped in darkness with no way out. I can't concentrate on anything and I've lost interest in everything I used to enjoy. Life feels unbearable right now.",
                "I don't see any purpose anymore. I can barely sleep, I have no appetite, and I feel like a complete failure. The hopelessness is overwhelming.",
                "Every day is a struggle and I feel so alone. Nothing brings me pleasure anymore. I'm exhausted all the time but can't sleep. I feel worthless."
            ]
        elif score >= 15:  # Moderately severe
            templates = [
                "I've been feeling really down lately and it's hard to motivate myself to do anything. Sleep has been very difficult and I don't enjoy things like I used to.",
                "Most days I feel sad and tired. I'm having trouble concentrating on work and I've lost interest in many activities. It's getting harder to cope with daily tasks.",
                "I feel sad and anxious most of the time. I'm not sleeping well at all and everything feels like too much effort. I worry constantly about everything.",
                "I struggle to get out of bed in the morning. I don't feel like eating and nothing seems enjoyable anymore. I feel down more days than not.",
                "I'm exhausted even though I'm not doing much. I avoid social situations and I feel guilty about everything. The negative thoughts are hard to shake."
            ]
        elif score >= 10:  # Moderate depression
            templates = [
                "I've been feeling down more often than not lately. Some days are harder than others. I don't have much energy and I'm not as interested in things as I used to be.",
                "I'm struggling with low mood and fatigue quite a bit. I still do things but they don't bring me much pleasure anymore. Sleep isn't great either.",
                "Things have been tough emotionally. I feel tired a lot and unmotivated. I'm getting through each day but it's not easy.",
                "I'm having more bad days than good lately. I don't feel like myself and simple tasks feel harder. My sleep has been disrupted.",
                "Work and relationships feel more difficult. I'm not enjoying hobbies like before. I feel a bit hopeless sometimes but I keep going."
            ]
        elif score >= 5:  # Mild
            templates = [
                "I've had some rough days but generally I'm managing okay. Sometimes I feel a bit down or tired but it usually passes after a while.",
                "Work and life can be stressful sometimes. I occasionally feel overwhelmed or have trouble sleeping but I'm coping reasonably well overall.",
                "I have ups and downs like everyone. Some days are harder when I'm stressed but I'm doing alright for the most part.",
                "I get tired easily sometimes and occasionally feel a bit low. But I still enjoy most things and function pretty normally.",
                "There are moments of stress and worry but nothing too serious. I manage to get things done even when I'm not feeling great."
            ]
        else:  # Minimal/None
            templates = [
                "I'm doing well overall. Work is going fine and I'm enjoying my hobbies and spending time with friends. I sleep well and feel energetic most days.",
                "Life is good right now. I'm feeling positive and motivated. I have normal stress but nothing I can't handle. Overall I'm happy and content.",
                "Things are going great. I'm really enjoying work and spending quality time with family. I feel healthy and optimistic about the future.",
                "I'm in a good place mentally and physically. I have the usual day-to-day stress but I'm managing well and staying active and engaged.",
                "I feel good most days. I'm sleeping well, eating well, and enjoying activities. Work is fine and relationships are positive."
            ]
        
        # Select random template
        text = random.choice(templates)
        
        # Add some variation
        if score >= 10:  # Add more negative variations for depression
            variations = [
                " I don't know how long I can keep going like this.",
                " Nothing seems to help anymore.",
                " I feel so alone in this struggle.",
                " Each day feels harder than the last.",
                " I'm trying to stay positive but it's difficult.",
                ""
            ]
        else:
            variations = [
                " I've been trying to stay positive.",
                " It's been challenging recently.",
                " I'm doing my best to cope.",
                " Each day is different.",
                " Overall things are manageable.",
                ""
            ]
        
        text += random.choice(variations)
        
        return text


if __name__ == "__main__":
    # Tiny smoke test
    pipeline = PTSDSentimentPipeline(n_sentiment_bins=23, use_flair=False)
    sample = "I have nightmares and feel constantly on edge. I avoid places that remind me of it."
    res = pipeline.predict_ptsd(sample)
    print({"prediction": res.prediction, "prob": round(res.ptsd_probability, 3)})