"""Seeded synthetic data: 5,000 historical offer outcomes and 25 live reservations."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agents import config  # noqa: E402

SEED = 42
TIERS = ["Silver", "Gold", "Platinum", "Diamond"]
RATES = ["BAR", "BB_INCL", "EXEC_CLUB"]
WEATHER = ["sunny", "cloudy", "rain", "heavy_rain"]
TARGETS = ["ocean_suite_upgrade", "couples_spa_package", "chef_tasting_dinner", "late_checkout_4pm"]
DISCOUNTS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25]
TRAINING_CSV = config.DATA_DIR / "training_data.csv"
RESERVATIONS_JSON = config.DATA_DIR / "reservations.json"


def training_data(n: int = 5000) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    df = pd.DataFrame({
        "loyalty_tier": rng.choice(TIERS, n, p=[0.45, 0.30, 0.17, 0.08]),
        "rate_code": rng.choice(RATES, n, p=[0.6, 0.28, 0.12]),
        "weather": rng.choice(WEATHER, n, p=[0.4, 0.25, 0.2, 0.15]),
        "occupancy_pct": rng.uniform(35, 98, n).round(1),
        "lead_time_hours": rng.choice([2, 6, 12, 24, 48, 72], n),
        "party_size": rng.integers(1, 5, n),
        "nights": rng.integers(1, 8, n),
        "past_spend": rng.gamma(2.0, 220.0, n).round(2),
        "discount_pct": rng.choice(DISCOUNTS, n),
    })
    wet = df.weather.isin(["rain", "heavy_rain"]).to_numpy()
    tier = df.loyalty_tier.map({t: i for i, t in enumerate(TIERS)}).to_numpy()
    spend = np.clip(df.past_spend.to_numpy() / 1000, 0, 1.5)
    # Guests respond sharply once a discount reaches 20%. This threshold is a modelling assumption
    # of the demo data, not a market finding.
    price_effect = np.where(df.discount_pct >= 0.199, 1.7, 0.0) + 0.6 * df.discount_pct.to_numpy()
    effects = {
        "ocean_suite_upgrade": -2.1 + 0.5 * wet + 0.22 * tier + 0.5 * spend - 0.006 * (df.occupancy_pct - 65),
        "couples_spa_package": -2.0 + 1.0 * wet + 0.5 * (df.party_size == 2) + 0.35 * spend,
        "chef_tasting_dinner": -1.7 + 0.2 * tier + 0.7 * spend + 0.2 * (df.party_size == 2),
        "late_checkout_4pm": -1.4 + 0.12 * df.nights + 0.3 * (df.weather == "sunny"),
    }
    for target, logit in effects.items():
        probability = 1 / (1 + np.exp(-(np.asarray(logit) + price_effect)))
        df[target] = (rng.random(n) < probability).astype(int)
    return df


def reservations(n: int = 25) -> list[dict]:
    rng = np.random.default_rng(SEED + 1)
    names = ["Maya Chen", "Daniel Okafor", "Priya Nair", "Lucas Berg", "Sofia Marin", "Omar Haddad",
             "Hana Sato", "Ethan Cole", "Zoe Laurent", "Ravi Mehta", "Nora Quinn", "Mateo Silva",
             "Aisha Bello", "Jonas Weber", "Elena Rossi", "Kofi Mensah", "Ingrid Holm", "Arjun Rao",
             "Chloe Dubois", "Samir Khan", "Lena Novak", "Diego Reyes", "Mei Lin", "Tomas Vega", "Grace Hall"]
    rows = []
    for i in range(n):
        phase = "pre_arrival" if i % 2 == 0 else "in_stay"
        weather = str(rng.choice(WEATHER))
        rows.append({
            "reservation_id": f"RES-{1001 + i}", "guest_name": names[i % len(names)],
            "loyalty_tier": str(rng.choice(TIERS)), "rate_code": str(rng.choice(RATES)),
            "room_type": str(rng.choice(["Standard King", "Standard Twin", "Garden View"])),
            "phase": phase, "lead_time_hours": int(rng.choice([24, 48])) if phase == "pre_arrival" else 2,
            "nights": int(rng.integers(1, 7)), "party_size": int(rng.integers(1, 4)),
            "past_spend": round(float(rng.gamma(2.0, 220.0)), 2),
            "local_time": f"{int(rng.integers(9, 20)):02d}:{int(rng.choice([0, 15, 30, 45])):02d}",
            "weather": weather, "previous_weather": weather,
            "occupancy_pct": round(float(rng.uniform(45, 95)), 1),
            "events": [str(rng.choice(["None", "Jazz night", "Wedding weekend", "Food festival"]))],
            "channel": str(rng.choice(["SMS", "WhatsApp"])),
            "proactive_messages_sent": int(rng.choice([0, 0, 0, 1])), "opted_out": False, "folio": [],
        })
    # Scripted guests behind the demo flows
    rows[0].update(guest_name="Maya Chen", loyalty_tier="Silver", rate_code="BAR", room_type="Standard King",
                   phase="pre_arrival", lead_time_hours=24, local_time="14:00", party_size=2, nights=3,
                   previous_weather="sunny", weather="heavy_rain", occupancy_pct=72.0, past_spend=420.0,
                   channel="SMS", proactive_messages_sent=0)
    rows[1].update(guest_name="Daniel Okafor", loyalty_tier="Platinum", rate_code="BB_INCL",
                   room_type="Garden View", phase="in_stay", lead_time_hours=2, local_time="22:15",
                   party_size=2, nights=4, previous_weather="cloudy", weather="cloudy", occupancy_pct=81.0,
                   past_spend=1150.0, channel="WhatsApp", proactive_messages_sent=0)
    rows[2].update(phase="pre_arrival", weather="heavy_rain", previous_weather="sunny", party_size=2,
                   proactive_messages_sent=0)
    rows[2].update(proactive_messages_sent=2, local_time="11:00")   # fatigue-cap example
    # Second example of each end-to-end flow
    rows[3].update(guest_name="Priya Nair", loyalty_tier="Gold", rate_code="BAR", room_type="Standard Twin",
                   phase="pre_arrival", lead_time_hours=48, local_time="10:30", party_size=2, nights=2,
                   previous_weather="cloudy", weather="rain", occupancy_pct=68.0, past_spend=610.0,
                   channel="WhatsApp", proactive_messages_sent=0)
    rows[4].update(guest_name="Lucas Berg", loyalty_tier="Diamond", rate_code="EXEC_CLUB", room_type="Garden View",
                   phase="in_stay", lead_time_hours=2, local_time="21:30", party_size=2, nights=5,
                   previous_weather="sunny", weather="sunny", occupancy_pct=77.0, past_spend=1480.0,
                   channel="SMS", proactive_messages_sent=0)
    rows[5].update(guest_name="Sofia Marin", loyalty_tier="Silver", rate_code="BAR", room_type="Standard King",
                   phase="pre_arrival", lead_time_hours=24, local_time="11:00", party_size=2, nights=2,
                   previous_weather="sunny", weather="heavy_rain", occupancy_pct=70.0, past_spend=300.0,
                   channel="SMS", proactive_messages_sent=0)
    return rows


def main() -> None:
    log = config.get_logger("data")
    df = training_data()
    df.to_csv(TRAINING_CSV, index=False)
    RESERVATIONS_JSON.write_text(json.dumps(reservations(), indent=2), encoding="utf-8")
    log.info("wrote %d training rows and 25 reservations to %s", len(df), config.DATA_DIR)


if __name__ == "__main__":
    main()
