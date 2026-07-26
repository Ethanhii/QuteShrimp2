"""Compare QRC and classical reservoirs on four water-condition alerts.

The alert scores below encode configurable operating bands. They are not
probabilities of shrimp damage. Each water condition is classified independently.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import expm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler


FEATURES = [
    "water_temp_c",
    "dissolved_oxygen_mg_l",
    "salinity_ppt",
    "ph",
]

ALERT_SPECS = {
    "water_temperature": "water_temperature_condition_score",
    "dissolved_oxygen": "dissolved_oxygen_condition_score",
    "salinity": "salinity_condition_score",
    "ph": "ph_condition_score",
}

# Decision thresholds selected from the threshold-parameter test. These apply
# to model probabilities only; the rule-derived target labels remain > 0.5.
PREDICTION_THRESHOLDS = {
    "QRC": {
        "water_temperature": 0.80,
        "dissolved_oxygen": 0.80,
        "salinity": 0.80,
        "ph": 0.80,
    },
    "ClassicalReservoir": {
        "water_temperature": 0.76,
        "dissolved_oxygen": 0.62,
        "salinity": 0.80,
        "ph": 0.46,
    },
}

N_QUBITS = 8
N_INPUT_QUBITS = 4
N_TROTTER = 3
TROTTER_DT = 0.5
H_FIELD = 1.0
LEAK_GAMMA = 0.05
RESERVOIR_SEED = 42
RANDOM_STATE = 42
EMBED_DIM = 44


def band_score(values: pd.Series, bands: list[tuple[float, float]]) -> np.ndarray:
    """Map values to a configured stepwise alert score."""
    x = values.to_numpy(dtype=float)
    result = np.full(len(x), bands[0][1], dtype=float)
    for lower_bound, probability in bands:
        result[x >= lower_bound] = probability
    return result


def water_temperature_score(values: pd.Series) -> np.ndarray:
    """Flag low or high water-temperature operating conditions."""
    x = values.to_numpy(dtype=float)
    result = np.full(len(x), 0.10)
    result[(x <= 25.5) | (x >= 31.5)] = 0.65
    result[(x <= 24.0) | (x >= 33.0)] = 0.90
    return result


def dissolved_oxygen_score(values: pd.Series) -> np.ndarray:
    """Assign higher alert scores as dissolved oxygen falls."""
    x = values.to_numpy(dtype=float)
    result = np.full(len(x), 0.10)
    result[x <= 6.0] = 0.35
    result[x <= 5.5] = 0.60
    result[x <= 5.0] = 0.75
    result[x <= 4.0] = 0.90
    return result


def salinity_score(values: pd.Series) -> np.ndarray:
    """Flag salinity outside the configured demonstration operating band."""
    x = values.to_numpy(dtype=float)
    result = np.full(len(x), 0.10)
    result[(x < 17.0) | (x > 24.0)] = 0.60
    result[(x < 12.0) | (x > 30.0)] = 0.90
    return result


def ph_score(values: pd.Series) -> np.ndarray:
    """Flag pH outside the configured demonstration operating band."""
    x = values.to_numpy(dtype=float)
    result = np.full(len(x), 0.10)
    result[(x < 7.8) | (x > 8.3)] = 0.60
    result[(x < 7.5) | (x > 8.6)] = 0.90
    return result


def add_separate_alert_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Add four independent condition scores and binary alert labels."""
    out = df.copy()
    out["water_temperature_condition_score"] = water_temperature_score(
        out["water_temp_c"]
    )
    out["dissolved_oxygen_condition_score"] = dissolved_oxygen_score(
        out["dissolved_oxygen_mg_l"]
    )
    out["salinity_condition_score"] = salinity_score(out["salinity_ppt"])
    out["ph_condition_score"] = ph_score(out["ph"])

    for factor, score_column in ALERT_SPECS.items():
        out[f"{factor}_alert_label"] = (out[score_column] > 0.5).astype(int)
    return out


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"], date_format="%Y-%m-%d")
    required = ["pond_id", "date", *FEATURES]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if df[required].isna().any().any():
        raise ValueError("Required columns contain missing values.")
    if "data_origin" not in df.columns:
        raise ValueError("Missing data_origin column; provenance must be explicit.")
    return add_separate_alert_labels(df)


def split_ponds(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Use the same 75/25 pond holdout for every independent factor."""
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=0.25, random_state=RANDOM_STATE
    )
    train_index, test_index = next(
        splitter.split(df[FEATURES], groups=df["pond_id"])
    )
    train_ponds = sorted(df.iloc[train_index]["pond_id"].unique())
    test_ponds = sorted(df.iloc[test_index]["pond_id"].unique())
    return train_ponds, test_ponds


def kron_chain(operators: list[np.ndarray]) -> np.ndarray:
    result = operators[0]
    for operator in operators[1:]:
        result = np.kron(result, operator)
    return result


def build_quantum_reservoir():
    rng = np.random.default_rng(RESERVOIR_SEED)
    couplings = rng.uniform(-1.0, 1.0, N_QUBITS - 1)
    identity = np.eye(2, dtype=complex)
    pauli_x = np.array([[0, 1], [1, 0]], dtype=complex)
    pauli_z = np.array([[1, 0], [0, -1]], dtype=complex)
    dimension = 2**N_QUBITS

    h_zz = np.zeros((dimension, dimension), dtype=complex)
    for index, coupling in enumerate(couplings):
        operators = [identity] * N_QUBITS
        operators[index], operators[index + 1] = pauli_z, pauli_z
        h_zz -= coupling * kron_chain(operators)

    h_x = np.zeros((dimension, dimension), dtype=complex)
    for index in range(N_QUBITS):
        operators = [identity] * N_QUBITS
        operators[index] = pauli_x
        h_x -= H_FIELD * kron_chain(operators)

    step = expm(-1j * h_x * TROTTER_DT) @ expm(-1j * h_zz * TROTTER_DT)
    unitary = np.linalg.matrix_power(step, N_TROTTER)

    basis = np.arange(dimension)
    bits = np.column_stack(
        [(basis >> (N_QUBITS - 1 - q)) & 1 for q in range(N_QUBITS)]
    ).astype(float)
    z_eigen = 1.0 - 2.0 * bits
    flip_masks = [basis ^ (1 << (N_QUBITS - 1 - q)) for q in range(N_QUBITS)]
    zz_products = np.array(
        [
            z_eigen[:, i] * z_eigen[:, j]
            for i in range(N_QUBITS)
            for j in range(i + 1, N_QUBITS)
        ]
    )
    return unitary, (z_eigen, flip_masks, zz_products)


def apply_ry(psi: np.ndarray, qubit: int, theta: float) -> np.ndarray:
    cosine, sine = np.cos(theta / 2.0), np.sin(theta / 2.0)
    state = psi.reshape([2] * N_QUBITS)
    slice_zero = [slice(None)] * N_QUBITS
    slice_one = [slice(None)] * N_QUBITS
    slice_zero[qubit], slice_one[qubit] = 0, 1
    slice_zero, slice_one = tuple(slice_zero), tuple(slice_one)
    old_zero = state[slice_zero].copy()
    old_one = state[slice_one].copy()
    state[slice_zero] = cosine * old_zero - sine * old_one
    state[slice_one] = sine * old_zero + cosine * old_one
    return state.reshape(-1)


def qrc_embeddings(
    df: pd.DataFrame,
    ponds: list[str],
    scaler: StandardScaler,
    unitary: np.ndarray,
    observables,
) -> tuple[np.ndarray, pd.DataFrame]:
    z_eigen, flip_masks, zz_products = observables
    ground = np.zeros(2**N_QUBITS, dtype=complex)
    ground[0] = 1.0
    keep, leak = np.sqrt(1.0 - LEAK_GAMMA), np.sqrt(LEAK_GAMMA)
    embeddings: list[np.ndarray] = []
    rows: list[pd.DataFrame] = []

    for pond in sorted(ponds):
        pond_df = df[df["pond_id"] == pond].sort_values("date").copy()
        scaled = scaler.transform(pond_df[FEATURES])
        angles = np.clip((scaled + 3.0) / 6.0, 0.0, 1.0) * np.pi
        psi = ground.copy()
        for angle_row in angles:
            for qubit in range(N_INPUT_QUBITS):
                psi = apply_ry(psi, qubit, angle_row[qubit])
            psi = unitary @ psi
            psi = keep * psi + leak * ground
            psi /= np.linalg.norm(psi)
            probabilities = np.abs(psi) ** 2
            z_expected = probabilities @ z_eigen
            x_expected = np.array(
                [np.real(np.vdot(psi, psi[mask])) for mask in flip_masks]
            )
            zz_expected = zz_products @ probabilities
            embeddings.append(np.concatenate([z_expected, x_expected, zz_expected]))
        rows.append(pond_df)

    return np.asarray(embeddings), pd.concat(rows, ignore_index=True)


def classical_embeddings(
    ordered_df: pd.DataFrame, scaler: StandardScaler
) -> np.ndarray:
    rng = np.random.default_rng(RESERVOIR_SEED + 1)
    weights = rng.standard_normal((EMBED_DIM, len(FEATURES)))
    bias = rng.standard_normal(EMBED_DIM)
    scaled = scaler.transform(ordered_df[FEATURES])
    angles = np.clip((scaled + 3.0) / 6.0, 0.0, 1.0) * np.pi
    return np.tanh(angles @ weights.T + bias)


def evaluate_readout(
    model_name: str,
    factor: str,
    train_embeddings: np.ndarray,
    test_embeddings: np.ndarray,
    train_rows: pd.DataFrame,
    test_rows: pd.DataFrame,
) -> tuple[dict, np.ndarray, np.ndarray]:
    label_column = f"{factor}_alert_label"
    y_train = train_rows[label_column].to_numpy()
    y_test = test_rows[label_column].to_numpy()
    if np.unique(y_train).size < 2:
        raise ValueError(f"{factor}: training ponds contain only one class")

    classifier = LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
    )
    started = time.perf_counter()
    classifier.fit(train_embeddings, y_train)
    elapsed = time.perf_counter() - started
    probabilities = classifier.predict_proba(test_embeddings)[:, 1]
    threshold = PREDICTION_THRESHOLDS[model_name][factor]
    predictions = (probabilities > threshold).astype(int)
    result = {
        "model": model_name,
        "factor": factor,
        "threshold": threshold,
        "accuracy": accuracy_score(y_test, predictions),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "auc": roc_auc_score(y_test, probabilities)
        if np.unique(y_test).size == 2
        else np.nan,
        "test_positive_rate": y_test.mean(),
        "train_time_sec": elapsed,
    }
    return result, probabilities, predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(__file__).resolve().parent / "pond_features.csv",
        help="Path to pond_features.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    df = load_data(args.input)
    train_ponds, test_ponds = split_ponds(df)
    scaler = StandardScaler().fit(
        df[df["pond_id"].isin(train_ponds)][FEATURES]
    )

    print(f"Rows: {len(df)} | train ponds: {train_ponds} | test ponds: {test_ponds}")
    print("Building fixed quantum reservoir and sequential embeddings...")
    unitary, observables = build_quantum_reservoir()
    q_train, train_rows = qrc_embeddings(
        df, train_ponds, scaler, unitary, observables
    )
    q_test, test_rows = qrc_embeddings(df, test_ponds, scaler, unitary, observables)
    c_train = classical_embeddings(train_rows, scaler)
    c_test = classical_embeddings(test_rows, scaler)

    results: list[dict] = []
    predictions = test_rows[["pond_id", "date", *FEATURES, "data_origin"]].copy()
    for factor in ALERT_SPECS:
        predictions[f"{factor}_true_label"] = test_rows[
            f"{factor}_alert_label"
        ].to_numpy()
        for model_name, emb_train, emb_test in (
            ("QRC", q_train, q_test),
            ("ClassicalReservoir", c_train, c_test),
        ):
            result, probability, prediction = evaluate_readout(
                model_name,
                factor,
                emb_train,
                emb_test,
                train_rows,
                test_rows,
            )
            results.append(result)
            prefix = "qrc" if model_name == "QRC" else "classical"
            predictions[f"{factor}_{prefix}_prob"] = probability
            predictions[f"{factor}_{prefix}_label"] = prediction

    results_df = pd.DataFrame(results)
    float_columns = [
        "threshold",
        "accuracy",
        "f1",
        "auc",
        "test_positive_rate",
        "train_time_sec",
    ]
    results_df[float_columns] = results_df[float_columns].round(4)

    labelled_path = args.output_dir / "pond_features_with_condition_alerts.csv"
    benchmark_path = args.output_dir / "condition_benchmark_results.csv"
    prediction_path = args.output_dir / "condition_predictions.csv"
    df.to_csv(labelled_path, index=False, date_format="%Y-%m-%d")
    results_df.to_csv(benchmark_path, index=False)
    predictions.to_csv(prediction_path, index=False, date_format="%Y-%m-%d")

    print("\nSeparate-condition pond-holdout results")
    print(results_df.to_string(index=False))
    print(f"\nSaved labelled data: {labelled_path}")
    print(f"Saved benchmark:     {benchmark_path}")
    print(f"Saved predictions:   {prediction_path}")
    print("\nCAUTION: inputs are simulated proxies and labels are rule-derived alerts.")


if __name__ == "__main__":
    main()
