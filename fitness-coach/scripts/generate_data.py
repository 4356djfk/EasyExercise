"""生成合成训练数据集并保存"""
import os
import sys
import pickle
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "classifier", "data"))
from rule_engine import RuleEngine
from exercise_loader import ExerciseLoader


def generate_user_profiles(n: int = 200) -> list[dict]:
    profiles = []
    injury_combinations = [
        [], ["lower_back"], ["knee"], ["shoulder"], ["neck"],
        ["lower_back", "knee"], ["knee", "shoulder"], ["wrist"],
        ["ankle"], ["hip"], ["lower_back", "neck"], ["knee", "ankle"],
    ]
    for i in range(n):
        profiles.append({
            "age": 18 + (i % 50),
            "bmi": 18.5 + (i % 20) * 0.8,
            "injuries": injury_combinations[i % len(injury_combinations)],
            "experience_years": i % 6,
            "cardiovascular_issue": (i % 10 == 0),
        })
    return profiles


def main():
    loader = ExerciseLoader(data_dir="data")
    exercises = loader.load_all()
    users = generate_user_profiles(200)
    engine = RuleEngine()

    samples = engine.generate_dataset(users, exercises)
    print(f"Generated {len(samples)} samples")

    labels = [s["label"] for s in samples]
    for label, count in Counter(labels).items():
        label_name = ["SAFE", "CAUTION", "HIGH"][label]
        print(f"  {label_name}: {count} ({100*count/len(labels):.1f}%)")

    out_dir = "data/processed"
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "samples.pkl"), "wb") as f:
        pickle.dump(samples, f)
    print(f"Saved to {out_dir}/samples.pkl")


if __name__ == "__main__":
    main()
