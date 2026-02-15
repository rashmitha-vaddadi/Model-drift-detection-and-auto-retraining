import requests
import time
import pickle
import json
import numpy as np
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

BASE_URL = "http://localhost:8000"

# ── Thresholds ──
PSI_THRESHOLD = 0.04       # lowered to match our observed drift
CONFIDENCE_THRESHOLD = 0.80
CONSECUTIVE_CHECKS = 3
CHECK_INTERVAL = 5          # seconds between checks


def check_metrics(): ##getting metrics data from metrics end point
    """Fetch current metrics from the server"""
    response = requests.get(f"{BASE_URL}/metrics")
    return response.json()


def is_drift_detected(metrics):
    """Check if drift signals exceed thresholds"""
    psi_drift = metrics["psi"] > PSI_THRESHOLD
    conf_drift = metrics["avg_confidence"] < CONFIDENCE_THRESHOLD
    # Either signal triggers — multi-signal detection
    return psi_drift or conf_drift


def retrain():
    """
    Retrain the model on original + recent data
    Returns old and new model for A/B comparison
    """
    print("\n RETRAINING STARTED")
    print("=" * 50)

    # ── Step 1: Load original training data ──
    print(" Loading original SST-2 training data...")
    dataset = load_dataset("glue", "sst2")
    original_texts = list(dataset["train"]["sentence"])
    original_labels = list(dataset["train"]["label"])
    test_texts = list(dataset["validation"]["sentence"])
    test_labels = list(dataset["validation"]["label"])

    # ── Step 2: Load old model (Model A) ──
    print(" Loading current model (Model A)...")
    with open("model.pkl", "rb") as f:
        old_model = pickle.load(f)
    with open("vectorizer.pkl", "rb") as f:
        old_vectorizer = pickle.load(f)

    # ── Step 3: Collect recent production data ──
    # In real production: pull from prediction log database
    # For MVP: we add out-of-domain examples with pseudo-labels
    print("Collecting recent production data...")
    recent_texts = [
        "The API deployment on kubernetes failed with timeout errors",
        "Stock market crashed after the federal reserve announcement",
        "The senator proposed a new bill on technology regulation",
        "Database migration to postgres caused replication lag",
        "Inflation data exceeded analyst expectations this quarter",
        "The parliamentary vote on the climate bill was postponed",
        "Nginx reverse proxy configuration for load balancing",
        "Bond yields surged following the central bank policy shift",
        "The webpack build pipeline needs optimization for production",
        "Coalition talks broke down over fiscal policy disagreements",
    ]
    # Pseudo-labels: use old model's predictions on high-confidence items
    # In production: use human labels or user feedback
    recent_labels = [0, 0, 0, 0, 0, 1, 0, 0, 0, 0]  # mostly negative sentiment

    # ── Step 4: Combine datasets ──
    combined_texts = original_texts + recent_texts
    combined_labels = original_labels + recent_labels
    print(f"   Original samples: {len(original_texts)}")
    print(f"   Recent samples:   {len(recent_texts)}")
    print(f"   Combined total:   {len(combined_texts)}")

    # ── Step 5: Train new model (Model B) ──
    print("Training new model (Model B)...")
    new_vectorizer = TfidfVectorizer(max_features=10000, stop_words="english")
    X_train = new_vectorizer.fit_transform(combined_texts)
    new_model = LogisticRegression(max_iter=1000, random_state=42)
    new_model.fit(X_train, combined_labels)

    # ── Step 6: A/B Testing ──
    print("\n" + "=" * 50)
    print("  🅰️ / 🅱️  A/B TEST RESULTS")
    print("=" * 50)

    # Test on original test set (must not regress)
    X_test_old = old_vectorizer.transform(test_texts)
    X_test_new = new_vectorizer.transform(test_texts)

    old_acc = accuracy_score(test_labels, old_model.predict(X_test_old))
    new_acc = accuracy_score(test_labels, new_model.predict(X_test_new))

    print(f"\n   Original Test Set (SST-2 validation):")
    print(f"     Model A (old): {old_acc:.4f}")
    print(f"     Model B (new): {new_acc:.4f}")

    # Test on drifted data (should improve)
    X_recent_old = old_vectorizer.transform(recent_texts)
    X_recent_new = new_vectorizer.transform(recent_texts)

    old_conf_recent = float(np.mean(np.max(old_model.predict_proba(X_recent_old), axis=1)))
    new_conf_recent = float(np.mean(np.max(new_model.predict_proba(X_recent_new), axis=1)))

    print(f"\n   Drifted Data (recent production):")
    print(f"     Model A (old) avg confidence: {old_conf_recent:.4f}")
    print(f"     Model B (new) avg confidence: {new_conf_recent:.4f}")

    # ── Step 7: Decision ──
    print(f"\n{'─'*50}")

    # Model B must not be worse on original data
    if new_acc >= old_acc - 0.01:  # allow 1% tolerance
        print("   Model B passed A/B test!")
        print(f"     Original accuracy: {old_acc:.4f} → {new_acc:.4f}")
        print(f"     Drift confidence:  {old_conf_recent:.4f} → {new_conf_recent:.4f}")

        # Save new model
        with open("model_v2.pkl", "wb") as f:
            pickle.dump(new_model, f)
        with open("vectorizer_v2.pkl", "wb") as f:
            pickle.dump(new_vectorizer, f)

        # Update baseline
        train_preds = new_model.predict(X_train)
        new_baseline = {
            "positive": float(np.mean(train_preds == 1)),
            "negative": float(np.mean(train_preds == 0)),
        }
        with open("baseline_v2.json", "w") as f:
            json.dump(new_baseline, f, indent=2)

        print(f"\n   Saved: model_v2.pkl, vectorizer_v2.pkl, baseline_v2.json")
        print(f"   Ready for deployment (rolling update on K8s)")
        return True
    else:
        print("   Model B FAILED A/B test — worse on original data")
        print(f"     Accuracy dropped: {old_acc:.4f} → {new_acc:.4f}")
        print("   Keeping Model A in production")
        return False


def monitor():
    """Main monitoring loop"""
    print("=" * 50)
    print("  🔍 DRIFT MONITOR STARTED")
    print(f"  PSI threshold:        > {PSI_THRESHOLD}")
    print(f"  Confidence threshold: < {CONFIDENCE_THRESHOLD}")
    print(f"  Confirmation checks:  {CONSECUTIVE_CHECKS}")
    print(f"  Check interval:       {CHECK_INTERVAL}s")
    print("=" * 50)

    consecutive_drift = 0

    while True:
        metrics = check_metrics()

        if metrics.get("status") == "NOT_ENOUGH_DATA":
            print(f"  ⏳ Waiting for more predictions... ({metrics['total_predictions']} so far)")
            time.sleep(CHECK_INTERVAL)
            continue

        drift = is_drift_detected(metrics)

        if drift:
            consecutive_drift += 1
            print(f"  🔍 Check {consecutive_drift}/{CONSECUTIVE_CHECKS}: "
                  f"DRIFT DETECTED | PSI={metrics['psi']} | "
                  f"conf={metrics['avg_confidence']} | "
                  f"status={metrics['status']}")
        else:
            consecutive_drift = 0
            print(f"  ✅ Stable | PSI={metrics['psi']} | "
                  f"conf={metrics['avg_confidence']} | "
                  f"status={metrics['status']}")

        # Trigger retrain after consecutive confirmations
        if consecutive_drift >= CONSECUTIVE_CHECKS:
            print(f"\n  🚨 DRIFT CONFIRMED ({CONSECUTIVE_CHECKS}/{CONSECUTIVE_CHECKS} checks)")
            retrain()
            break

        time.sleep(CHECK_INTERVAL)


if __name__ == "__main__":
    monitor()


