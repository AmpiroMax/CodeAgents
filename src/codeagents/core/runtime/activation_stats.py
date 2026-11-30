"""Bounded summaries of complete FFN rows from a single inference request."""


class ActivationRowStats:
    def __init__(self, width):
        import numpy as np

        self.total = np.zeros(width, dtype=np.float64)
        self.strong_count = np.zeros(width, dtype=np.int64)
        self.rows = 0

    def observe(self, buffer):
        import numpy as np

        values = np.ctypeslib.as_array(buffer)
        magnitude = np.abs(values.astype(np.float64))
        if magnitude.shape != self.total.shape or not np.isfinite(magnitude).all():
            return None
        self.rows += 1
        self.total += magnitude
        self.strong_count += magnitude > np.sqrt(np.mean(magnitude ** 2))
        means = self.total / self.rows
        shares = self.strong_count / self.rows

        def ranked(metric, descending):
            order = np.argsort(-metric if descending else metric, kind="stable")[:8]
            return [
                {"index": int(i), "value": float(values[i]), "mean_abs": float(means[i]),
                 "strong_fraction": float(shares[i])}
                for i in order
            ]

        counts, edges = np.histogram(magnitude, bins=12, range=(0, float(magnitude.max()) or 1))
        return {
            "width": int(magnitude.size), "rows": self.rows,
            "strongest": ranked(means, True), "weakest": ranked(means, False),
            "frequent": ranked(shares, True), "rare": ranked(shares, False),
            "histogram": {"edges": edges.tolist(), "counts": counts.tolist()},
        }
