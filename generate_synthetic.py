"""
Generate synthetic motor run-to-failure data for testing the pipeline.

Creates realistic-looking torque and temperature curves that degrade over time,
simulating motor wear leading to failure. Each motor is assigned a type.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import argparse

MOTOR_TYPES = ["AC_induction", "BLDC", "stepper"]


def generate_motor(
    motor_type: str = "AC_induction",
    duration_hours: float = 8.0,
    sampling_rate_hz: int = 1000,
    seed: int = None,
) -> pd.DataFrame:
    """
    Generate one synthetic motor run-to-failure.

    The motor starts healthy and progressively degrades:
    - Torque: base torque + increasing noise/spikes as bearings wear
    - Temperature: gradual rise with accelerating trend near failure

    Different motor_types get different base characteristics.
    """
    if seed is not None:
        rng = np.random.RandomState(seed)
    else:
        rng = np.random.RandomState()

    n_samples = int(duration_hours * 3600 * sampling_rate_hz)
    t = np.arange(n_samples, dtype=np.float64) / sampling_rate_hz  # seconds

    # Normalized time [0, 1]
    t_norm = t / t[-1]

    # Type-specific base characteristics
    type_params = {
        "AC_induction": {"base_torque": 50.0, "base_temp": 40.0, "noise_gain": 8.0},
        "BLDC":         {"base_torque": 30.0, "base_temp": 35.0, "noise_gain": 5.0},
        "stepper":      {"base_torque": 15.0, "base_temp": 45.0, "noise_gain": 12.0},
    }
    params = type_params.get(motor_type, type_params["AC_induction"])

    # ── Torque ──
    base_torque = params["base_torque"] + rng.uniform(-5, 5)
    torque_trend = base_torque + 10.0 * t_norm ** 2
    noise_scale = 1.0 + params["noise_gain"] * t_norm ** 3
    torque_noise = rng.normal(0, 1, n_samples) * noise_scale
    spike_mask = (t_norm > 0.7) & (rng.random(n_samples) < 0.0001)
    spikes = spike_mask.astype(float) * rng.uniform(10, 30, n_samples)
    torque = torque_trend + torque_noise + spikes

    # ── Temperature ──
    base_temp = params["base_temp"] + rng.uniform(-3, 3)
    temp_trend = base_temp + 20.0 * t_norm + 30.0 * (np.exp(3.0 * t_norm) - 1) / (np.exp(3.0) - 1)
    temp_noise = rng.normal(0, 0.3, n_samples) * (1 + 2 * t_norm)
    temperature = temp_trend + temp_noise

    return pd.DataFrame({
        "torque": torque.astype(np.float32),
        "temperature": temperature.astype(np.float32),
        "motor_type": motor_type,
    })


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic motor data")
    parser.add_argument("--n-motors", type=int, default=50, help="Number of motors")
    parser.add_argument("--out-dir", default="data/raw", help="Output directory")
    parser.add_argument("--min-hours", type=float, default=4.0)
    parser.add_argument("--max-hours", type=float, default=12.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rng = np.random.RandomState(args.seed)

    for i in range(args.n_motors):
        duration = rng.uniform(args.min_hours, args.max_hours)
        motor_seed = rng.randint(0, 2**31)
        motor_type = MOTOR_TYPES[i % len(MOTOR_TYPES)]

        df = generate_motor(
            motor_type=motor_type, duration_hours=duration, seed=motor_seed
        )
        fname = out / f"motor_{i+1:03d}.csv"
        df.to_csv(fname, index=False)

        hours = len(df) / 1000 / 3600
        print(f"  {fname.name}: {len(df):>12,} samples ({hours:.1f} hours) type={motor_type}")

    print(f"\nGenerated {args.n_motors} motors in {out}/")


if __name__ == "__main__":
    main()
