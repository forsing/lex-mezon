"""
9_lex_mezon

Qiskit/Aer kvantni (mezon) model nad 1D lex nizom.

Ulaz:
  /data/loto7lex_4626_k44.csv  (jedna kolona: lex)

Pristup:
  - lex je bijekcija kombinacije u 1..C(39,7); radimo direktno nad lex nizom
  - 25 qubita = 5 blokova x 5 qubita (bez sirenja na 35q)
  - mezon kolo: W-mu-pi-mu-W zatvoreni ciklus kroz 5 blokova
  - pion-centar blok daje centralno fazno vezivanje ka ostalim blokovima
  - loss: multi-kernel MMD nad lex distribucijom + kvantilni penalty + bit-MSE
  - exponential recency, conditional seed iz zadnjeg lex-a
  - finalni izbor po lex-klaster score-u, filter placeholder + vec izvuceno
  - predikcija sledeceg lex + derank u 7-kombinaciju

Output:
  9_lex_mezon.txt
  9_lex_mezon.png
"""

import csv
import math
import os
import random
import time
from datetime import timedelta

import matplotlib.pyplot as plt
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator


T0 = time.time()
SEED = 39
CSV_PATH = "/Users/4c/Desktop/GHQ/data/loto7lex_4626_k44.csv"
HERE = os.path.dirname(os.path.abspath(__file__))
TXT_OUT = os.path.join(HERE, "9_lex_mezon.txt")
PNG_OUT = os.path.join(HERE, "9_lex_mezon.png")

N_NUMBERS = 39
K_PICK = 7
TOTAL_COMB = math.comb(N_NUMBERS, K_PICK)
PLACEHOLDER = (1, 2, 3, 4, 5, 6, 7)

N_QUBITS = 25
BLOCKS = 5
Q_PER_BLOCK = 5
PION_BLOCK = 2
LAYERS = 4

TRAIN_ITERS = 100
TRAIN_SHOTS = 4096
FINAL_SHOTS = 150000
TOP_K = 12
TARGET_SAMPLE_N = 896
GEN_SAMPLE_N = 896
MMD_SIGMAS = (0.07, 0.16, 0.32)
PION_PHASE = 0.47
CLUSTER_WINDOW = 50000


def fmt_time(seconds):
    return str(timedelta(seconds=int(round(seconds))))


def load_lex_csv(path):
    vals = []
    skipped = 0
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            cell = row[-1].strip()
            try:
                value = int(cell)
            except ValueError:
                skipped += 1
                continue
            if 1 <= value <= TOTAL_COMB:
                vals.append(value)
            else:
                skipped += 1
    if len(vals) < 200:
        raise ValueError("Premalo validnih lex vrednosti.")
    return np.array(vals, dtype=np.int64), skipped


def lex_derank(rank):
    r = int(rank) - 1
    combo = []
    start = 1
    for i in range(K_PICK):
        remaining = K_PICK - i - 1
        for x in range(start, N_NUMBERS + 1):
            cnt = math.comb(N_NUMBERS - x, remaining)
            if r < cnt:
                combo.append(x)
                start = x + 1
                break
            r -= cnt
    return tuple(combo)


def int_to_bitstring(value, n_bits=N_QUBITS):
    return format(int(value), f"0{n_bits}b")


def lex_region(lex_value):
    pct = 100.0 * int(lex_value) / TOTAL_COMB
    decile = min(10, max(1, int(math.ceil(pct / 10.0))))
    return f"D{decile} ({pct:.2f}%)"


def recency_weights(n, tau=900.0):
    ages = np.arange(n - 1, -1, -1, dtype=np.float64)
    weights = np.exp(-ages / tau)
    weights /= weights.sum()
    return weights


def weighted_target_bits(lex_indices, weights):
    out = np.zeros(N_QUBITS, dtype=np.float64)
    for idx, w in zip(lex_indices, weights):
        bits = int_to_bitstring(int(idx) - 1)
        out += w * np.fromiter((1.0 if b == "1" else 0.0 for b in bits), dtype=np.float64)
    return out


def weighted_target_sample(lex_indices, weights, sample_n=TARGET_SAMPLE_N):
    rng = np.random.default_rng(SEED)
    pick = rng.choice(len(lex_indices), size=sample_n, replace=True, p=weights)
    sample = lex_indices[pick].astype(np.float64) / TOTAL_COMB
    return sample.reshape(-1, 1)


def gaussian_mmd(x, y, sigma):
    x = x.reshape(-1, 1)
    y = y.reshape(-1, 1)
    xx = (x - x.T) ** 2
    yy = (y - y.T) ** 2
    xy = (x - y.T) ** 2
    denom = 2.0 * sigma * sigma
    kxx = np.exp(-xx / denom).mean()
    kyy = np.exp(-yy / denom).mean()
    kxy = np.exp(-xy / denom).mean()
    return float(kxx + kyy - 2.0 * kxy)


def multi_mmd(x, y):
    return float(np.mean([gaussian_mmd(x, y, s) for s in MMD_SIGMAS]))


def quantile_penalty(x, y):
    qs = np.array([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95], dtype=np.float64)
    qx = np.quantile(x.reshape(-1), qs)
    qy = np.quantile(y.reshape(-1), qs)
    return float(np.mean((qx - qy) ** 2))


def counts_to_valid_lex_sample(counts, sample_n=GEN_SAMPLE_N):
    vals = []
    for bitstr, count in sorted(counts.items(), key=lambda kv: kv[1], reverse=True):
        clean = bitstr.replace(" ", "")
        if len(clean) != N_QUBITS:
            continue
        lex_val = int(clean, 2) + 1
        if 1 <= lex_val <= TOTAL_COMB:
            vals.extend([lex_val / TOTAL_COMB] * min(int(count), sample_n - len(vals)))
        if len(vals) >= sample_n:
            break
    if not vals:
        vals = [0.5]
    while len(vals) < sample_n:
        vals.append(vals[-1])
    return np.array(vals[:sample_n], dtype=np.float64).reshape(-1, 1)


def counts_to_bit_probs(counts):
    total = max(1, sum(counts.values()))
    probs = np.zeros(N_QUBITS, dtype=np.float64)
    for bitstr, count in counts.items():
        clean = bitstr.replace(" ", "")
        if len(clean) != N_QUBITS:
            continue
        probs += count * np.fromiter((1.0 if b == "1" else 0.0 for b in clean), dtype=np.float64)
    return probs / total


def params_per_layer():
    single = 2 * N_QUBITS
    intra_block_cry = BLOCKS * (Q_PER_BLOCK - 1)
    mezon_path = 2 * (BLOCKS - 1)
    pion_center_couplings = 2 * (BLOCKS - 1)
    phase_ring = Q_PER_BLOCK
    return single + intra_block_cry + mezon_path + pion_center_couplings + phase_ring


def build_mezon_qcbm(theta, seed_lex):
    qc = QuantumCircuit(N_QUBITS, N_QUBITS)
    seed_bits = int_to_bitstring(int(seed_lex) - 1)
    for q, bit in enumerate(reversed(seed_bits)):
        if bit == "1":
            qc.x(q)

    p = 0
    reps = [block * Q_PER_BLOCK for block in range(BLOCKS)]
    pion_start = PION_BLOCK * Q_PER_BLOCK
    pion_qubits = list(range(pion_start, pion_start + Q_PER_BLOCK))
    pion_center = pion_start + 2

    for layer in range(LAYERS):
        sign = 1.0 if layer % 2 == 0 else -1.0

        for q in range(N_QUBITS):
            phase_shift = sign * PION_PHASE if q in pion_qubits else 0.0
            qc.ry(float(theta[p] + phase_shift), q)
            p += 1
            qc.rz(float(theta[p]), q)
            p += 1

        for block in range(BLOCKS):
            start = block * Q_PER_BLOCK
            for j in range(Q_PER_BLOCK - 1):
                qc.cry(float(theta[p]), start + j, start + j + 1)
                p += 1

        # W-mu-pi-mu-W: zatvoreni mezonski put kroz predstavnike blokova.
        for a, b in zip(reps[:-1], reps[1:]):
            qc.cry(float(theta[p]), a, b)
            p += 1
        for a, b in zip(reps[:0:-1], reps[-2::-1]):
            qc.crz(float(theta[p]), a, b)
            p += 1

        for block in range(BLOCKS):
            if block == PION_BLOCK:
                continue
            matter_center = block * Q_PER_BLOCK + 2
            qc.cry(float(theta[p]), pion_center, matter_center)
            p += 1
            qc.crz(float(theta[p]), matter_center, pion_center)
            p += 1

        for j in range(Q_PER_BLOCK):
            qc.crz(float(theta[p]), pion_qubits[j], pion_qubits[(j + 1) % Q_PER_BLOCK])
            p += 1

        for block in range(BLOCKS - 1):
            qc.cz(block * Q_PER_BLOCK + Q_PER_BLOCK - 1, (block + 1) * Q_PER_BLOCK)

    qc.measure(range(N_QUBITS), range(N_QUBITS))
    return qc


def run_counts(theta, simulator, shots, seed_lex, seed_offset=0):
    qc = build_mezon_qcbm(theta, seed_lex)
    tqc = transpile(qc, simulator, optimization_level=1, seed_transpiler=SEED + seed_offset)
    result = simulator.run(tqc, shots=shots, seed_simulator=SEED + seed_offset).result()
    return result.get_counts()


def loss_parts(counts, target_sample, target_bits):
    generated_sample = counts_to_valid_lex_sample(counts)
    mmd = multi_mmd(generated_sample, target_sample)
    qpen = quantile_penalty(generated_sample, target_sample)
    bit_mse = float(np.mean((counts_to_bit_probs(counts) - target_bits) ** 2))
    total = float(mmd + 0.25 * qpen + 0.12 * bit_mse)
    return total, float(mmd), float(qpen), bit_mse


def init_theta_from_target(target_bits):
    rng = np.random.default_rng(SEED)
    ppl = params_per_layer()
    theta = np.zeros(LAYERS * ppl, dtype=np.float64)
    base_ry = 2.0 * np.arcsin(np.sqrt(np.clip(target_bits, 1e-6, 1.0 - 1e-6)))

    p = 0
    for layer in range(LAYERS):
        sign = 1.0 if layer % 2 == 0 else -1.0
        layer_scale = 1.0 / math.sqrt(layer + 1.0)
        for q in range(N_QUBITS):
            pion_bias = sign * PION_PHASE if q // Q_PER_BLOCK == PION_BLOCK else 0.0
            theta[p] = base_ry[q] * layer_scale + pion_bias + rng.normal(0.0, 0.035)
            p += 1
            theta[p] = rng.normal(0.0, 0.10)
            p += 1
        for _ in range(BLOCKS * (Q_PER_BLOCK - 1)):
            theta[p] = rng.normal(0.0, 0.20)
            p += 1
        for _ in range(2 * (BLOCKS - 1)):
            theta[p] = rng.normal(0.0, 0.24)
            p += 1
        for _ in range(2 * (BLOCKS - 1)):
            theta[p] = rng.normal(0.0, 0.26)
            p += 1
        for _ in range(Q_PER_BLOCK):
            theta[p] = rng.normal(0.0, 0.18)
            p += 1
    return np.mod(theta, 2.0 * np.pi)


def spsa_train(theta0, target_sample, target_bits, simulator, seed_lex):
    rng = np.random.default_rng(SEED)
    theta = theta0.copy()
    best_theta = theta.copy()
    best_loss = float("inf")
    losses, mmd_losses, q_losses, bit_losses = [], [], [], []

    for it in range(1, TRAIN_ITERS + 1):
        a = 0.105 / (it**0.36)
        c = 0.085 / (it**0.12)
        delta = rng.choice([-1.0, 1.0], size=theta.shape)

        counts_plus = run_counts(theta + c * delta, simulator, TRAIN_SHOTS, seed_lex, 2 * it)
        counts_minus = run_counts(theta - c * delta, simulator, TRAIN_SHOTS, seed_lex, 2 * it + 1)
        loss_plus, _, _, _ = loss_parts(counts_plus, target_sample, target_bits)
        loss_minus, _, _, _ = loss_parts(counts_minus, target_sample, target_bits)

        ghat = (loss_plus - loss_minus) / (2.0 * c) * delta
        theta = np.mod(theta - a * np.clip(ghat, -0.35, 0.35), 2.0 * np.pi)

        counts_eval = counts_plus if loss_plus <= loss_minus else counts_minus
        loss_now, mmd_now, q_now, bit_now = loss_parts(counts_eval, target_sample, target_bits)
        if loss_now < best_loss:
            best_loss = loss_now
            best_theta = theta.copy()

        losses.append(float(loss_now))
        mmd_losses.append(float(mmd_now))
        q_losses.append(float(q_now))
        bit_losses.append(float(bit_now))
        print(
            f"  SPSA iter {it:03d}/{TRAIN_ITERS}  "
            f"loss={loss_now:.8f}  mmd={mmd_now:.8f}  q={q_now:.8f}  bit={bit_now:.8f}"
        )

    return best_theta, losses, mmd_losses, q_losses, bit_losses


def cluster_support(valid_pairs, lex_val):
    lo = int(lex_val) - CLUSTER_WINDOW
    hi = int(lex_val) + CLUSTER_WINDOW
    return int(sum(count for value, count in valid_pairs if lo <= value <= hi))


def valid_sample_rows(counts, historical_set):
    valid_pairs = []
    skipped_out = 0
    skipped_placeholder = 0
    skipped_seen = 0

    for bitstr, count in counts.items():
        clean = bitstr.replace(" ", "")
        if len(clean) != N_QUBITS:
            continue
        lex_val = int(clean, 2) + 1
        if not (1 <= lex_val <= TOTAL_COMB):
            skipped_out += int(count)
            continue
        combo = lex_derank(lex_val)
        if combo == PLACEHOLDER:
            skipped_placeholder += int(count)
            continue
        if lex_val in historical_set:
            skipped_seen += int(count)
            continue
        valid_pairs.append((int(lex_val), int(count)))

    rows = []
    seen_combos = set()
    for lex_val, count in valid_pairs:
        combo = lex_derank(lex_val)
        if combo in seen_combos:
            continue
        seen_combos.add(combo)
        support = cluster_support(valid_pairs, lex_val)
        score = (count / FINAL_SHOTS) * (1.0 + support / FINAL_SHOTS)
        rows.append(
            {
                "count": int(count),
                "cluster": int(support),
                "score": float(score),
                "prob": float(count) / FINAL_SHOTS,
                "lex": int(lex_val),
                "region": lex_region(int(lex_val)),
                "combo": combo,
            }
        )

    rows.sort(key=lambda row: (-float(row["score"]), -int(row["cluster"]), -int(row["count"])))
    return rows[:TOP_K], skipped_out, skipped_placeholder, skipped_seen


def make_png(losses, mmd_losses, q_losses, rows, target_bits):
    fig = plt.figure(figsize=(15, 9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.25])

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(range(1, len(losses) + 1), losses, marker="o", linewidth=1.2, label="loss")
    ax1.plot(range(1, len(mmd_losses) + 1), mmd_losses, linewidth=1.2, label="multi-MMD")
    ax1.plot(range(1, len(q_losses) + 1), q_losses, linewidth=1.0, label="quantile")
    ax1.set_title("9_lex_mezon SPSA loss")
    ax1.set_xlabel("iter")
    ax1.set_ylabel("loss")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.bar(range(N_QUBITS), target_bits, color="#0f766e")
    ax2.axvspan(PION_BLOCK * Q_PER_BLOCK - 0.5, (PION_BLOCK + 1) * Q_PER_BLOCK - 0.5, color="#fde68a", alpha=0.30)
    ax2.set_title("Target bit amplitude + pion blok")
    ax2.set_xlabel("bit pozicija")
    ax2.set_ylim(0, 1)
    ax2.grid(axis="y", alpha=0.25)

    ax3 = fig.add_subplot(gs[1, :])
    ax3.axis("off")
    table_rows = [
        [
            i + 1,
            row["count"],
            row["cluster"],
            f"{row['score']:.8f}",
            row["lex"],
            row["region"],
            str(row["combo"]),
        ]
        for i, row in enumerate(rows)
    ]
    table = ax3.table(
        cellText=table_rows,
        colLabels=["rang", "count", "cluster", "score", "lex", "region", "kombinacija"],
        cellLoc="center",
        loc="center",
        colWidths=[0.05, 0.07, 0.08, 0.11, 0.13, 0.11, 0.36],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1.0, 1.35)
    for (r, _c), cell in table.get_celld().items():
        cell.set_edgecolor("#444444")
        cell.set_linewidth(0.5)
        if r == 0:
            cell.set_facecolor("#134e4a")
            cell.set_text_props(color="white", weight="bold")
        elif r == 1:
            cell.set_facecolor("#ccfbf1")
            cell.set_text_props(weight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#f3f4f6")

    fig.suptitle("9_lex_mezon - Qiskit QCBM W-mu-pi-mu-W nad 1D lex", fontweight="bold")
    fig.tight_layout()
    fig.savefig(PNG_OUT, dpi=200, bbox_inches="tight")
    plt.show()


def main():
    random.seed(SEED)
    np.random.seed(SEED)

    print()
    print("=" * 72)
    print("9_lex_mezon - finalni Qiskit QCBM W-mu-pi-mu-W nad 1D lex nizom")
    print("=" * 72)
    print()

    lex_indices, skipped = load_lex_csv(CSV_PATH)
    historical_set = set(int(x) for x in lex_indices)
    weights = recency_weights(len(lex_indices))
    target_bits = weighted_target_bits(lex_indices, weights)
    target_sample = weighted_target_sample(lex_indices, weights)
    seed_lex = int(lex_indices[-1])

    print(f"CSV:                 {CSV_PATH}")
    print(f"Validnih lex tacaka: {len(lex_indices)}")
    print(f"Preskoceno redova:   {skipped}")
    print(f"C(39,7):             {TOTAL_COMB:,}")
    print(f"Zadnji lex seed:     {seed_lex:,}")
    print(f"Qubita:              {N_QUBITS} = {BLOCKS} blokova x {Q_PER_BLOCK} qubita")
    print(f"Pion blok:           blok {PION_BLOCK + 1} / qubits {PION_BLOCK * Q_PER_BLOCK}-{(PION_BLOCK + 1) * Q_PER_BLOCK - 1}")
    print(f"Layers:              {LAYERS}")
    print(f"Parametara:          {LAYERS * params_per_layer()}")
    print(f"Simulator:           AerSimulator qasm, shots train={TRAIN_SHOTS}, final={FINAL_SHOTS}")
    print()

    simulator = AerSimulator(method="automatic")
    theta0 = init_theta_from_target(target_bits)

    t_train = time.time()
    theta, losses, mmd_losses, q_losses, bit_losses = spsa_train(
        theta0, target_sample, target_bits, simulator, seed_lex
    )
    train_seconds = time.time() - t_train

    print()
    print("Finalno semplovanje istreniranog 9_lex_mezon kola...")
    final_counts = run_counts(theta, simulator, FINAL_SHOTS, seed_lex, 10_000)
    rows, skipped_out, skipped_placeholder, skipped_seen = valid_sample_rows(final_counts, historical_set)

    if not rows:
        raise RuntimeError("Nema validnih novih sampled lex kandidata posle filtera.")

    main_row = rows[0]
    total_seconds = time.time() - T0

    lines = []
    lines.append("9_lex_mezon - finalni Qiskit QCBM W-mu-pi-mu-W nad 1D lex nizom")
    lines.append("=" * 72)
    lines.append("")
    lines.append("KORAK 1: lex niz (bijekcija kombinacija u 1..C(39,7))")
    lines.append("")
    lines.append(f"  CSV:                  {CSV_PATH}")
    lines.append(f"  Validnih lex tacaka:   {len(lex_indices)}")
    lines.append(f"  Preskoceno redova:     {skipped}")
    lines.append(f"  C(39,7):              {TOTAL_COMB:,}")
    lines.append(f"  Zadnji lex seed:       {seed_lex:,}")
    lines.append("")
    lines.append("KORAK 2: Kvantni mezon model nad lex nizom")
    lines.append("")
    lines.append("  Model:                QCBM / parametrizovano kvantno kolo")
    lines.append("  Loss:                 multi-MMD + 0.25*quantile + 0.12*bit-MSE")
    lines.append("  Recency:              exponential weights nad celom krivom")
    lines.append(f"  Qubita:               {N_QUBITS} = {BLOCKS} blokova x {Q_PER_BLOCK}")
    lines.append(f"  Layers:               {LAYERS}")
    lines.append(f"  Parametara:           {len(theta)}")
    lines.append("  Conditional seed:     zadnji lex-indeks enkodovan X-gateovima")
    lines.append("  Mezon path:           W-mu-pi-mu-W zatvoren CRY/CRZ ciklus")
    lines.append("  Pion center:          srednji blok kao centralna fazna veza")
    lines.append("  Intra-block:          CRY lanac unutar svakog 5q bloka")
    lines.append("  Kandidati:            score po lex-klasteru, filter placeholder + vec izvuceno")
    lines.append(f"  SPSA iteracija:        {TRAIN_ITERS}")
    lines.append(f"  train shots:           {TRAIN_SHOTS}")
    lines.append(f"  final shots:           {FINAL_SHOTS}")
    lines.append(f"  initial loss:          {losses[0]:.8f}")
    lines.append(f"  final loss:            {losses[-1]:.8f}")
    lines.append(f"  best loss:             {min(losses):.8f}")
    lines.append(f"  final multi-MMD:       {mmd_losses[-1]:.8f}")
    lines.append(f"  final quantile loss:   {q_losses[-1]:.8f}")
    lines.append(f"  final bit MSE:         {bit_losses[-1]:.8f}")
    lines.append("")
    lines.append("Filter finalnih kandidata:")
    lines.append(f"  out-of-range shots:    {skipped_out}")
    lines.append(f"  placeholder shots:     {skipped_placeholder}")
    lines.append(f"  vec izvuceni shots:    {skipped_seen}")
    lines.append("")
    lines.append("PREDIKCIJA: NEXT / 9_lex_mezon")
    lines.append("=" * 72)
    lines.append("")
    lines.append("Glavna kvantna prognoza:")
    lines.append(f"  sampled count:         {main_row['count']}")
    lines.append(f"  cluster count:         {main_row['cluster']}")
    lines.append(f"  cluster score:         {main_row['score']:.8f}")
    lines.append(f"  sampled prob:          {main_row['prob']:.8f}")
    lines.append(f"  pred. lex:             {main_row['lex']:,}")
    lines.append(f"  lex-region:            {main_row['region']}")
    lines.append(f"  pred. kombinacija:     {main_row['combo']}")
    lines.append("  vec izvucena ranije:   NE (filtrirano)")
    lines.append("")
    lines.append("Top kvantni kandidati (cele kombinacije / lex-klasteri):")
    lines.append(
        f"  {'rang':<5}{'count':>8}{'cluster':>10}{'score':>13}"
        f"{'lex':>14}  {'region':<12} {'kombinacija':<30}"
    )
    for i, row in enumerate(rows, start=1):
        lines.append(
            f"  {i:<5}{row['count']:>8}{row['cluster']:>10}{row['score']:>13.8f}"
            f"{row['lex']:>14,}  {str(row['region']):<12} {str(row['combo']):<30}"
        )
    lines.append("")
    lines.append(f"Vreme treninga:       {fmt_time(train_seconds)} ({train_seconds:.1f} s)")
    lines.append(f"Ukupno vreme:         {fmt_time(total_seconds)} ({total_seconds:.1f} s)")
    lines.append(f"PNG:                  {PNG_OUT}")
    lines.append("")

    text = "\n".join(lines)
    print()
    print(text)
    with open(TXT_OUT, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"TXT saved -> {TXT_OUT}")

    make_png(losses, mmd_losses, q_losses, rows, target_bits)
    print(f"PNG saved -> {PNG_OUT}")
    print()


if __name__ == "__main__":
    main()



"""
========================================================================
9_lex_mezon - Qiskit QCBM W-mu-pi-mu-W nad 1D lex nizom
========================================================================

CSV:                 /data/loto7lex_4626_k44.csv
Validnih lex tacaka: 4626
Preskoceno redova:   1
C(39,7):             15,380,937
Zadnji lex seed:     2,770,100
Qubita:              25 = 5 blokova x 5 qubita
Pion blok:           blok 3 / qubits 10-14
Layers:              4
Parametara:          364
Simulator:           AerSimulator qasm, shots train=4096, final=150000

  SPSA iter 001/100  loss=0.06975441  mmd=0.05472421  q=0.00731704  bit=0.11000782
  SPSA iter 002/100  loss=0.04884636  mmd=0.03542062  q=0.00722676  bit=0.09682537
  SPSA iter 003/100  loss=0.06447484  mmd=0.05092951  q=0.00687771  bit=0.09854917
  SPSA iter 004/100  loss=0.08853617  mmd=0.07254024  q=0.01541975  bit=0.10117495
  SPSA iter 005/100  loss=0.02960408  mmd=0.01622276  q=0.00279337  bit=0.10569149
  SPSA iter 006/100  loss=0.05704010  mmd=0.04334048  q=0.00370470  bit=0.10644533
  SPSA iter 007/100  loss=0.09706206  mmd=0.07893263  q=0.01358438  bit=0.12277773
  SPSA iter 008/100  loss=0.09035218  mmd=0.07390230  q=0.01222243  bit=0.11161887
  SPSA iter 009/100  loss=0.13388437  mmd=0.11314245  q=0.02617293  bit=0.11832243
  SPSA iter 010/100  loss=0.06897644  mmd=0.05186451  q=0.01255362  bit=0.11644597
  SPSA iter 011/100  loss=0.07340079  mmd=0.05718255  q=0.01261148  bit=0.10887809
  SPSA iter 012/100  loss=0.08264183  mmd=0.06588591  q=0.01611666  bit=0.10605637
  SPSA iter 013/100  loss=0.07650252  mmd=0.05956602  q=0.01259849  bit=0.11489069
  SPSA iter 014/100  loss=0.08342370  mmd=0.06696151  q=0.01224803  bit=0.11166813
  SPSA iter 015/100  loss=0.06917025  mmd=0.05379405  q=0.01244563  bit=0.10220661
  SPSA iter 016/100  loss=0.11612785  mmd=0.09706332  q=0.02428487  bit=0.10827758
  SPSA iter 017/100  loss=0.07079655  mmd=0.05488452  q=0.01232129  bit=0.10693087
  SPSA iter 018/100  loss=0.06578264  mmd=0.05100313  q=0.01196211  bit=0.09824147
  SPSA iter 019/100  loss=0.06206660  mmd=0.04822940  q=0.01164778  bit=0.09104373
  SPSA iter 020/100  loss=0.07654929  mmd=0.06159846  q=0.01150048  bit=0.10063092
  SPSA iter 021/100  loss=0.07066398  mmd=0.05590704  q=0.00754989  bit=0.10724559
  SPSA iter 022/100  loss=0.06421177  mmd=0.05050262  q=0.00849964  bit=0.09653529
  SPSA iter 023/100  loss=0.07263819  mmd=0.05810812  q=0.01008960  bit=0.10006392
  SPSA iter 024/100  loss=0.04303966  mmd=0.03168230  q=0.00335263  bit=0.08765997
  SPSA iter 025/100  loss=0.04960210  mmd=0.03508909  q=0.00673284  bit=0.10691503
  SPSA iter 026/100  loss=0.06648746  mmd=0.05120447  q=0.01192424  bit=0.10251611
  SPSA iter 027/100  loss=0.05462362  mmd=0.04017880  q=0.00799831  bit=0.10371030
  SPSA iter 028/100  loss=0.05410588  mmd=0.04031597  q=0.00903139  bit=0.09610054
  SPSA iter 029/100  loss=0.06506438  mmd=0.04870280  q=0.01408410  bit=0.10700456
  SPSA iter 030/100  loss=0.06012694  mmd=0.04551010  q=0.01175588  bit=0.09731562
  SPSA iter 031/100  loss=0.05308843  mmd=0.03854399  q=0.00763677  bit=0.10529373
  SPSA iter 032/100  loss=0.05926086  mmd=0.04533058  q=0.00857614  bit=0.09821867
  SPSA iter 033/100  loss=0.05610524  mmd=0.04167823  q=0.00856054  bit=0.10239063
  SPSA iter 034/100  loss=0.05833789  mmd=0.04445186  q=0.00915434  bit=0.09664540
  SPSA iter 035/100  loss=0.06691325  mmd=0.05307036  q=0.01323530  bit=0.08778388
  SPSA iter 036/100  loss=0.07083163  mmd=0.05602236  q=0.01214102  bit=0.09811683
  SPSA iter 037/100  loss=0.06379919  mmd=0.04989754  q=0.00875778  bit=0.09760169
  SPSA iter 038/100  loss=0.07421652  mmd=0.05902827  q=0.00974290  bit=0.10627105
  SPSA iter 039/100  loss=0.06171456  mmd=0.04707910  q=0.00723392  bit=0.10689150
  SPSA iter 040/100  loss=0.06613046  mmd=0.05073727  q=0.01033310  bit=0.10674931
  SPSA iter 041/100  loss=0.06117979  mmd=0.04581036  q=0.00873436  bit=0.10988200
  SPSA iter 042/100  loss=0.05984572  mmd=0.04589710  q=0.01174901  bit=0.09176141
  SPSA iter 043/100  loss=0.09246784  mmd=0.07731089  q=0.02042319  bit=0.08375965
  SPSA iter 044/100  loss=0.20349137  mmd=0.18267784  q=0.03967672  bit=0.09078628
  SPSA iter 045/100  loss=0.18037682  mmd=0.16048837  q=0.03182560  bit=0.09943380
  SPSA iter 046/100  loss=0.21810514  mmd=0.19801542  q=0.03820522  bit=0.08782015
  SPSA iter 047/100  loss=0.09040131  mmd=0.07640578  q=0.01923721  bit=0.07655193
  SPSA iter 048/100  loss=0.08644564  mmd=0.07289237  q=0.01897207  bit=0.07341882
  SPSA iter 049/100  loss=0.07820873  mmd=0.06403847  q=0.01902322  bit=0.07845381
  SPSA iter 050/100  loss=0.07177604  mmd=0.05815218  q=0.01673611  bit=0.07866528
  SPSA iter 051/100  loss=0.10362096  mmd=0.08927726  q=0.02225227  bit=0.07317194
  SPSA iter 052/100  loss=0.27615950  mmd=0.25099737  q=0.05336499  bit=0.09850733
  SPSA iter 053/100  loss=0.12646205  mmd=0.11265862  q=0.02397286  bit=0.06508510
  SPSA iter 054/100  loss=0.23728236  mmd=0.21805444  q=0.03353142  bit=0.09037549
  SPSA iter 055/100  loss=0.09481154  mmd=0.07989667  q=0.02479988  bit=0.07262417
  SPSA iter 056/100  loss=0.24407513  mmd=0.22087110  q=0.05006099  bit=0.08907321
  SPSA iter 057/100  loss=0.24528802  mmd=0.22089584  q=0.05124160  bit=0.09651489
  SPSA iter 058/100  loss=0.07602024  mmd=0.06142423  q=0.01812066  bit=0.08388201
  SPSA iter 059/100  loss=0.09276626  mmd=0.07761948  q=0.01734940  bit=0.09007860
  SPSA iter 060/100  loss=0.09930979  mmd=0.08453786  q=0.02007929  bit=0.08126756
  SPSA iter 061/100  loss=0.10204502  mmd=0.08545141  q=0.02481152  bit=0.08658946
  SPSA iter 062/100  loss=0.09540642  mmd=0.07969284  q=0.01965483  bit=0.08999897
  SPSA iter 063/100  loss=0.08412300  mmd=0.07034203  q=0.01414657  bit=0.08536944
  SPSA iter 064/100  loss=0.09496295  mmd=0.07962214  q=0.02018902  bit=0.08577959
  SPSA iter 065/100  loss=0.09689440  mmd=0.08187353  q=0.01929271  bit=0.08498079
  SPSA iter 066/100  loss=0.08073929  mmd=0.06543008  q=0.01709334  bit=0.09196560
  SPSA iter 067/100  loss=0.07701825  mmd=0.06312889  q=0.01321316  bit=0.08821731
  SPSA iter 068/100  loss=0.11624967  mmd=0.09999996  q=0.02023703  bit=0.09325380
  SPSA iter 069/100  loss=0.07366903  mmd=0.05946606  q=0.01317186  bit=0.09091671
  SPSA iter 070/100  loss=0.08476366  mmd=0.07017163  q=0.01884751  bit=0.08233457
  SPSA iter 071/100  loss=0.10842289  mmd=0.09052122  q=0.02668019  bit=0.09359687
  SPSA iter 072/100  loss=0.08714977  mmd=0.07167570  q=0.02029460  bit=0.08667012
  SPSA iter 073/100  loss=0.07976148  mmd=0.06469316  q=0.01807641  bit=0.08791015
  SPSA iter 074/100  loss=0.09894774  mmd=0.08398706  q=0.01939364  bit=0.08426892
  SPSA iter 075/100  loss=0.09186013  mmd=0.07676009  q=0.02018008  bit=0.08379185
  SPSA iter 076/100  loss=0.08544760  mmd=0.07035183  q=0.01958536  bit=0.08499531
  SPSA iter 077/100  loss=0.09001786  mmd=0.07461793  q=0.01984375  bit=0.08699154
  SPSA iter 078/100  loss=0.08472603  mmd=0.06986538  q=0.01811202  bit=0.08610538
  SPSA iter 079/100  loss=0.06388091  mmd=0.05188628  q=0.01155302  bit=0.07588646
  SPSA iter 080/100  loss=0.06463049  mmd=0.05179098  q=0.01240422  bit=0.08115384
  SPSA iter 081/100  loss=0.07344132  mmd=0.05849157  q=0.01178217  bit=0.10003501
  SPSA iter 082/100  loss=0.08178405  mmd=0.06667858  q=0.01922711  bit=0.08582242
  SPSA iter 083/100  loss=0.07164137  mmd=0.05716658  q=0.01547962  bit=0.08837405
  SPSA iter 084/100  loss=0.07643167  mmd=0.06377252  q=0.01291899  bit=0.07857829
  SPSA iter 085/100  loss=0.07761024  mmd=0.06215080  q=0.01860978  bit=0.09005827
  SPSA iter 086/100  loss=0.06811178  mmd=0.05350997  q=0.01263264  bit=0.09536375
  SPSA iter 087/100  loss=0.07117465  mmd=0.05694355  q=0.01571017  bit=0.08586293
  SPSA iter 088/100  loss=0.07656964  mmd=0.06056090  q=0.01901202  bit=0.09379781
  SPSA iter 089/100  loss=0.08603955  mmd=0.06948900  q=0.02383709  bit=0.08826066
  SPSA iter 090/100  loss=0.08608075  mmd=0.07039809  q=0.01370155  bit=0.10214395
  SPSA iter 091/100  loss=0.08520183  mmd=0.07067230  q=0.01314541  bit=0.09369316
  SPSA iter 092/100  loss=0.07130255  mmd=0.05595119  q=0.01343834  bit=0.09993149
  SPSA iter 093/100  loss=0.07350706  mmd=0.05777040  q=0.01479783  bit=0.10031005
  SPSA iter 094/100  loss=0.07070844  mmd=0.05521789  q=0.01278118  bit=0.10246044
  SPSA iter 095/100  loss=0.07741485  mmd=0.06226524  q=0.01200650  bit=0.10123319
  SPSA iter 096/100  loss=0.07591638  mmd=0.06122915  q=0.01275444  bit=0.09582180
  SPSA iter 097/100  loss=0.06663292  mmd=0.05111629  q=0.01287882  bit=0.10247438
  SPSA iter 098/100  loss=0.07920595  mmd=0.06517973  q=0.01287476  bit=0.09006273
  SPSA iter 099/100  loss=0.07256602  mmd=0.05768944  q=0.01332000  bit=0.09622145
  SPSA iter 100/100  loss=0.06676097  mmd=0.05192981  q=0.01255294  bit=0.09744109

semplovanje istreniranog 9_lex_mezon kola...

9_lex_mezon - Qiskit QCBM W-mu-pi-mu-W nad 1D lex nizom
========================================================================

KORAK 1: lex niz (bijekcija kombinacija u 1..C(39,7))

  CSV:                  /data/loto7lex_4626_k44.csv
  Validnih lex tacaka:  4626
  Preskoceno redova:    1
  C(39,7):              15,380,937
  Zadnji lex seed:      2,770,100

KORAK 2: Kvantni mezon model nad lex nizom

  Model:                QCBM / parametrizovano kvantno kolo
  Loss:                 multi-MMD + 0.25*quantile + 0.12*bit-MSE
  Recency:              exponential weights nad celom krivom
  Qubita:               25 = 5 blokova x 5
  Layers:               4
  Parametara:           364
  Conditional seed:     zadnji lex-indeks enkodovan X-gateovima
  Mezon path:           W-mu-pi-mu-W zatvoren CRY/CRZ ciklus
  Pion center:          srednji blok kao centralna fazna veza
  Intra-block:          CRY lanac unutar svakog 5q bloka
  Kandidati:            score po lex-klasteru, filter placeholder + vec izvuceno
  SPSA iteracija:        100
  train shots:           4096
  final shots:           150000
  initial loss:          0.06975441
  final loss:            0.06676097
  best loss:             0.02960408
  final multi-MMD:       0.05192981
  final quantile loss:   0.01255294
  final bit MSE:         0.09744109

Filter finalnih kandidata:
  out-of-range shots:    112164
  placeholder shots:     0
  vec izvuceni shots:    1

PREDIKCIJA: NEXT / 9_lex_mezon
========================================================================

Glavna kvantna prognoza:
  sampled count:         70
  cluster count:         2669
  cluster score:         0.00047497
  sampled prob:          0.00046667
  pred. lex:             3,514,196
  lex-region:            D3 (22.85%)
  pred. kombinacija:     (2, 5, 7, 10, 19, 25, 32)
  vec izvucena ranije:   NE (filtrirano)

Top kvantni kandidati (cele kombinacije / lex-klasteri):
  rang    count   cluster        score           lex  region       kombinacija                   
  1          70      2669   0.00047497     3,514,196  D3 (22.85%)  (2, 5, 7, 10, 19, 25, 32)     
  2          67      2666   0.00045461     3,512,148  D3 (22.83%)  (2, 5, 7, 10, 11, 34, 39)     
  3          65      2657   0.00044101     3,511,636  D3 (22.83%)  (2, 5, 7, 9, 29, 32, 36)      
  4          58      2669   0.00039355     3,513,684  D3 (22.84%)  (2, 5, 7, 10, 17, 18, 39)     
  5          51      2729   0.00034619     3,495,252  D3 (22.72%)  (2, 5, 6, 17, 23, 25, 32)     
  6          49      2161   0.00033137     2,447,188  D2 (15.91%)  (1, 12, 19, 23, 29, 30, 36)   
  7          49      2115   0.00033127     2,463,572  D2 (16.02%)  (1, 12, 27, 29, 30, 34, 36)   
  8          49      2111   0.00033126     2,463,060  D2 (16.01%)  (1, 12, 26, 29, 30, 31, 37)   
  9          48      2109   0.00032450     2,465,620  D2 (16.03%)  (1, 13, 14, 15, 20, 24, 38)   
  10         48      1800   0.00032384     7,706,452  D6 (50.10%)  (4, 7, 15, 25, 27, 29, 36)    
  11         44      2727   0.00029867     3,495,764  D3 (22.73%)  (2, 5, 6, 17, 29, 32, 34)     
  12         44      2669   0.00029855     3,514,324  D3 (22.85%)  (2, 5, 7, 10, 20, 22, 34)     

Vreme treninga:       0:10:44 (644.2 s)
Ukupno vreme:         0:13:32 (811.5 s)
PNG:                  /9_lex_mezon.png

TXT saved -> /9_lex_mezon.txt
PNG saved -> /9_lex_mezon.png
"""





"""
Analiza 9_lex_mezon:

Trening (slabija konvergencija nego bozon)

Loss jedva pao: 0.0698 → 0.0668 (best 0.0296). 
Finalni multi-MMD 0.0519 je visok — kolo nije dobro naučilo lex raspodelu. 
Za poređenje, lex_bozon je imao MMD ~0.008.
bit MSE 0.0974 najviši do sad. 
Mezonsko kolo (pion-centar + CRZ prsten) 
je očigledno teže za SPSA da uštima u 100 iteracija; 
verovatno previše vezivanja a premalo koraka.

Filter (problem)
out-of-range: 112164 od 150k = ~75% shotova bačeno van validnog opsega. 
To je duplo gore nego bozon (37%). 
Mezonsko kolo gura masu u gornju polovinu 25-bitnog opsega (>15.38M), koja je „mrtva". 
Efektivno je samo ~38k shotova upotrebljivo.
vec izvuceni: 1 — predikcija je dobro.

Predikcija
Glavna: lex 3,514,196 → (2, 5, 7, 10, 19, 25, 32), region D3 (22.85%).
Kandidati se grupišu u dva klastera: 
rang 1–5 oko 3.49–3.51M (D3), rang 6–9 oko 2.44–2.46M (D2). 
Mezon ima dva „jezgra", dok je bozon imao uži jedan oko 3.14M.
cluster score najboljeg (0.00047) je viši nego kod bozona (0.00030) 
samo zato što je manje validnih shotova pa je count/FINAL_SHOTS relativno koncentrisaniji — 
nije znak jačeg signala, naprotiv.

Zaključak
Mezon je slabije istreniran (visok MMD, 75% bačeno), 
ali i dalje upire u D3 kao i bozon i quant modeli — 
to je jedini stabilan obrazac kroz sve pristupe.
"""




"""
kolo i parametri su mezonski: 
zatvoreni A→B→C→D→E→D→C→B→A ciklus sa CRY/CRZ vezama i dodatnim pion-centar couplingom.

mezonski lex model, 
sa W-mu-pi-mu-W zatvorenim ciklusom, 
srednjim pion blokom i istim 25q ograničenjem.
"""
