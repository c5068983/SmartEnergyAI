from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from models.cnn import predict_cnn as cnn
from models.regression import predict_regression as rf


BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data/splits/forecast_windows"
REPORT_DIR = BASE_DIR / "reports/comparison"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLES = 100
REPEATS = 3
WARMUP = 10


# Load validation inputs
with np.load(DATA_DIR / "validation_windows.npz") as data:

    X = data["X"].astype(np.float32)


# Select the same inputs for every model
indices = np.linspace(
    0,
    len(X) - 1,
    SAMPLES,
    dtype=int
)

histories = X[indices]


def benchmark(name, device, predict_function):

    print(f"\nBenchmarking {name} on {device}...")

    # Warm up the model and exclude initial loading time
    for history in histories[:WARMUP]:

        predict_function(history)

    if device == "MPS":
        torch.mps.synchronize()

    timings = []

    for _ in range(REPEATS):

        for history in histories:

            if device == "MPS":
                torch.mps.synchronize()

            start = perf_counter()

            predictions = predict_function(history)

            if device == "MPS":
                torch.mps.synchronize()

            elapsed = (
                perf_counter() - start
            ) * 1000

            # Verify prediction output
            assert len(predictions) == 48
            assert np.isfinite(predictions).all()

            timings.append(elapsed)

    timings = np.asarray(timings)

    return {

        "model": name,

        "device": device,

        "requests": len(timings),

        "mean_latency_ms": timings.mean(),

        "median_latency_ms": np.median(timings),

        "p95_latency_ms": np.percentile(
            timings, 95
        ),

        "min_latency_ms": timings.min(),

        "max_latency_ms": timings.max(),

        "estimated_requests_per_second": (
            1000 / timings.mean()
        )

    }


print("SMARTENERGYAI INFERENCE BENCHMARK")
print("=" * 70)

print("Unique samples:", SAMPLES)
print("Repeats:", REPEATS)
print("Requests per configuration:", SAMPLES * REPEATS)


results = []


# Random Forest CPU
rf.load_model.cache_clear()
rf.load_model()

results.append(

    benchmark(
        "Random Forest",
        "CPU",
        rf.predict_consumption
    )

)


# CNN CPU
cnn.DEVICE = torch.device("cpu")

cnn.load_model.cache_clear()
cnn.load_model()

results.append(

    benchmark(
        "CNN",
        "CPU",
        cnn.predict_consumption
    )

)


# CNN Apple GPU
if torch.backends.mps.is_available():

    cnn.DEVICE = torch.device("mps")

    cnn.load_model.cache_clear()
    cnn.load_model()

    results.append(

        benchmark(
            "CNN",
            "MPS",
            cnn.predict_consumption
        )

    )


# Create final results
results_df = pd.DataFrame(results)


print("\nINFERENCE BENCHMARK RESULTS")
print("=" * 70)

print(results_df.to_string(index=False))


# Export results
results_df.to_csv(

    REPORT_DIR / "inference_benchmark.csv",

    index=False
)

results_df.to_json(

    REPORT_DIR / "inference_benchmark.json",

    orient="records",

    indent=4
)


# Visualisation labels
labels = (

    results_df["model"]

    + " ("

    + results_df["device"]

    + ")"

)


# Figure 1: Average inference latency
plt.figure(figsize=(9, 5))

bars = plt.bar(

    labels,

    results_df["mean_latency_ms"],

    color="#2563eb",

    width=0.55

)

plt.bar_label(
    bars,
    fmt="%.3f ms",
    padding=5
)

plt.ylabel("Average latency (ms)")
plt.title("Model Inference Speed Comparison")

plt.grid(axis="y", alpha=0.2)
plt.margins(y=0.20)
plt.tight_layout()

plt.savefig(

    REPORT_DIR / "inference_latency.png",

    dpi=300
)

plt.close()


# Figure 2: 95th percentile latency
plt.figure(figsize=(9, 5))

bars = plt.bar(

    labels,

    results_df["p95_latency_ms"],

    color="#0d9488",

    width=0.55

)

plt.bar_label(
    bars,
    fmt="%.3f ms",
    padding=5
)

plt.ylabel("95th percentile latency (ms)")
plt.title("Model Inference Latency Consistency")

plt.grid(axis="y", alpha=0.2)
plt.margins(y=0.20)
plt.tight_layout()

plt.savefig(

    REPORT_DIR / "inference_p95.png",

    dpi=300
)

plt.close()


print("\nReports saved to:", REPORT_DIR)

print("\nInference benchmarking completed.")