import numpy as np

from pathlib import Path
from resemblyzer import preprocess_wav, VoiceEncoder


REAL_VOICES_DIR = Path("recordings/wav/real")
SPOOF_VOICES_DIR = Path("recordings/wav/cloned")
THRESHOLD = 0.75


def get_embeddings(folder_path, encoder):
    embeddings = []
    files = list(folder_path.glob("*.wav"))

    print(f"Preprocessing: {folder_path} ({len(files)} files)")

    for wav_path in files:
        wav = preprocess_wav(wav_path)
        embed = encoder.embed_utterance(wav)
        embeddings.append(embed)

    return np.array(embeddings)


def calculate_similarity_matrix(embeds_a, embeds_b):
    return np.inner(embeds_a, embeds_b)


def run_analysis():
    encoder = VoiceEncoder()

    real_embeds = get_embeddings(REAL_VOICES_DIR, encoder)
    spoof_embeds = get_embeddings(SPOOF_VOICES_DIR, encoder)

    if len(real_embeds) == 0 or len(spoof_embeds) == 0:
        print("Error: No .wav files in location.")
        return

    matrix_real_vs_real = calculate_similarity_matrix(real_embeds, real_embeds)
    real_vs_real_scores = matrix_real_vs_real[np.triu_indices(len(real_embeds), k=1)]

    matrix_real_vs_spoof = calculate_similarity_matrix(real_embeds, spoof_embeds)
    real_vs_spoof_scores = matrix_real_vs_spoof.flatten()

    matrix_spoof_vs_spoof = calculate_similarity_matrix(spoof_embeds, spoof_embeds)
    spoof_vs_spoof_scores = matrix_spoof_vs_spoof[np.triu_indices(len(spoof_embeds), k=1)]

    print("\n" + "-" * 40)
    print("Results")
    print("-" * 40)

    stats_data = [
        ("Real vs Real", real_vs_real_scores),
        ("Real vs Spoof", real_vs_spoof_scores),
        ("Spoof vs Spoof", spoof_vs_spoof_scores)
    ]

    for label, scores in stats_data:
        print(f"\nGroup: {label}")
        print(f"\tMean:\t\t{np.mean(scores):.4f}")
        print(f"\tMedian:\t\t{np.median(scores):.4f}")
        print(f"\tMin:\t\t{np.min(scores):.4f}")
        print(f"\tMax:\t\t{np.max(scores):.4f}")
        print(f"\tDeviation:\t{np.std(scores):.4f}")

    successful_attacks = np.sum(real_vs_spoof_scores > THRESHOLD)
    attack_success_rate = (successful_attacks / len(real_vs_spoof_scores)) * 100

    print("\n" + "-" * 40)
    print(f"Threshold: {THRESHOLD}")
    print(f"Successful attacks: {successful_attacks} z {len(real_vs_spoof_scores)}")
    print(f"Attack Success Rate: {attack_success_rate:.2f}%")
    print("-" * 40)


if __name__ == "__main__":
    run_analysis()