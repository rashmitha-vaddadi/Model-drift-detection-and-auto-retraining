import numpy as np
from collections import defaultdict

class DriftDetector:
    def __init__(self, baseline):
        self.baseline = baseline  # {"positive": 0.58, "negative": 0.42}
        self.predictions = []     # stores every prediction

    def log_prediction(self, label, confidence, text_length):
        self.predictions.append({
            "label": label,
            "confidence": confidence,
            "text_length": text_length,
        })

    def compute_psi(self, expected, actual):
        """
        PSI = Σ (actual - expected) * ln(actual / expected)

        < 0.10 = stable
        0.10 - 0.20 = watch
        > 0.20 = retrain
        """
        psi = 0 ##note : here psi is not calculated per prediction , it is calculated on aggregated predictions over a window time
        for e, a in zip(expected, actual):
            # Avoid log(0) by clipping small values
            e = max(e, 0.001)
            a = max(a, 0.001)
            psi += (a - e) * np.log(a / e)
        return round(float(psi), 4)

    def get_metrics(self):
        if len(self.predictions) < 5:
            return {
                "status": "NOT_ENOUGH_DATA",
                "total_predictions": len(self.predictions),
                "message": "Need at least 5 predictions to compute metrics"
            }

        # ── Class Distribution ──
        labels = [p["label"] for p in self.predictions]
        total = len(labels)
        actual_dist = {
            "positive": labels.count("positive") / total,
            "negative": labels.count("negative") / total,
        }

        # ── PSI : uses above formula
        expected = [self.baseline["positive"], self.baseline["negative"]]
        actual = [actual_dist["positive"], actual_dist["negative"]]
        psi = self.compute_psi(expected, actual)

        # ── Confidence ──
        confidences = [p["confidence"] for p in self.predictions]
        avg_confidence = round(float(np.mean(confidences)), 4)

        # ── Text Length (feature drift) ## this will catch if the input length nd patten changes , like from short senetces to big paragraphs
        text_lengths = [p["text_length"] for p in self.predictions]
        avg_text_length = round(float(np.mean(text_lengths)), 2)

        # ── Drift Status ──
        if psi >= 0.20:
            status = "RETRAIN"
        elif psi >= 0.10:
            status = "WATCH"
        else:
            status = "STABLE"

        return {
            "total_predictions": total,
            "baseline_distribution": self.baseline,
            "current_distribution": actual_dist,
            "psi": psi,
            "avg_confidence": avg_confidence,
            "avg_text_length": avg_text_length,
            "status": status,
        }