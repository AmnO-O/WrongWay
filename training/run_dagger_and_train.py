"""Run DAgger Pipeline:
1. Collect interactive games exclusively against web_bot_hard.
2. Train QuoridorNet ResNet for 40 epochs.
3. Distill updated weights into Pure Python MLP.
4. Auto-update submissions/neural_master.py!
"""

import sys
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training.dagger import run_dagger_collection
from training.train import train

if __name__ == "__main__":
    # Step 1: Collect DAgger data from 20 games exclusively against web_bot_hard
    run_dagger_collection(
        num_games=20,
        model_path="training/quoridor_net_dagger.pt",
        base_dataset_path="training/dagger_dataset.npz",
        output_dataset_path="training/dagger_dataset.npz"
    )

    # Step 2: Train for 40 Epochs on the expanded dataset
    print("\n" + "=" * 70)
    print("[*] STARTING 40-EPOCH TRAINING ON EXPANDED DAGGER DATASET")
    print("=" * 70)
    train(
        dataset_path="training/dagger_dataset.npz",
        epochs=40,
        batch_size=64,
        lr=5e-4,
        save_path="training/quoridor_net_dagger.pt"
    )

    # Step 3: Re-distill weights into Pure Python
    print("\n" + "=" * 70)
    print("[*] RE-DISTILLING WEIGHTS INTO PURE PYTHON MLP")
    print("=" * 70)
    subprocess.run([sys.executable, str(ROOT / "training" / "train_pure_python_distill.py")], check=True)

    # Step 4: Update neural_master with newly distilled weights
    print("\n" + "=" * 70)
    print("[*] UPDATING submissions/neural_master.py WITH NEW WEIGHTS")
    print("=" * 70)
    subprocess.run([sys.executable, str(ROOT / "training" / "generate_neural_master.py")], check=True)

    print("\n[+] FULL DAGGER + TRAINING + DISTILLATION PIPELINE FINISHED SUCCESSFULLY!")
