import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torch.nn.utils.rnn import pad_sequence

from tokenizer import SimpleTokenizer
from dataset import SpeechesClassificationDataset, LanguageModelingDataset
from transformer import (TransformerEncoder, FeedforwardClassifier, EncoderClassifier,
                         TransformerDecoderLM)
from utilities import Utilities


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

""" Hyperparameters (unchanged from the assignment) """
batch_size = 16
block_size = 32
learning_rate = 1e-3
n_embd = 64
n_head = 2
n_layer = 4

max_iters = 2000          # default for part 2; override with --iters
eval_interval = 100      # default for part 2; override with --eval-every
eval_batches_train = 100  # train perplexity: this many batches of a FIXED random subset

n_input = 64
n_hidden = 100
n_output = 3
epochs_CLS = 15

n_ff_decoder = 100
n_ff_encoder = 4 * n_embd

_HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("PA2_DATA_DIR", os.path.join(_HERE, "speechesdataset"))

S1 = "We must never give up on the promise of this country."
S2 = "The level of world cooperation and condemnation of Iraq is unprecedented."


def load_texts(directory):
    """Load all non-test files; used only to build the tokenizer vocabulary."""
    texts = []
    for filename in os.listdir(directory):
        if "test" in filename:
            continue
        with open(os.path.join(directory, filename), 'r', encoding='utf-8') as file:
            texts.append(file.read())
    return texts


def collate_batch(batch):
    data, labels = zip(*batch)
    padded_sequences = pad_sequence(data, batch_first=True, padding_value=0)
    padded_sequences = padded_sequences[:, :block_size]
    padded_sequences = torch.nn.functional.pad(
        padded_sequences, (0, max(0, block_size - padded_sequences.shape[1])), "constant", 0)
    labels = torch.stack(labels)
    return padded_sequences, labels


def compute_classifier_accuracy(classifier, data_loader):
    classifier.eval()
    total_correct, total_samples = 0, 0
    with torch.no_grad():
        for X, Y in data_loader:
            X, Y = X.to(device), Y.to(device)
            _, predicted = torch.max(classifier(X).data, 1)
            total_correct += (predicted == Y).sum().item()
            total_samples += Y.size(0)
    classifier.train()
    return 100 * total_correct / total_samples


def compute_perplexity(decoderLMmodel, data_loader, max_batches=None):
    """Token-weighted perplexity = exp(mean cross-entropy per token).
    max_batches=None evaluates the WHOLE loader (used for the test sets)."""
    decoderLMmodel.eval()
    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for b, (X, Y) in enumerate(data_loader):
            if max_batches is not None and b >= max_batches:
                break
            X, Y = X.to(device), Y.to(device)
            loss = decoderLMmodel(X, Y)
            total_loss += loss.item() * Y.numel()
            total_tokens += Y.numel()
    decoderLMmodel.train()
    return float(np.exp(total_loss / total_tokens))


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def run_sanity_check(tokenizer, model, sentence, outdir):
    """Save attention maps (CPU run) directly into outdir."""
    model.eval().cpu()
    with torch.no_grad():
        Utilities(tokenizer, model).sanity_check(sentence, block_size, save_dir=outdir, n_head=n_head)
    model.to(device).train()
    print(f"Attention maps saved to {outdir}/")


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {path}")


def stack(rows, key, n_seeds):
    """rows are ordered seed by seed -> array (n_seeds, steps)."""
    return np.array([r[key] for r in rows], dtype=float).reshape(n_seeds, -1)


def mean_std(a):
    sd = a.std(axis=0, ddof=1) if a.shape[0] > 1 else np.zeros(a.shape[1])
    return a.mean(axis=0), sd


# --------------------------------------------------------------------------- #
# Part 1
# --------------------------------------------------------------------------- #
def part1(tokenizer, seeds, out):
    print("\n===== Part 1: Encoder + classifier =====")
    os.makedirs(out, exist_ok=True)
    train_ds = SpeechesClassificationDataset(tokenizer, f"{DATA_DIR}/train_CLS.tsv")
    test_ds = SpeechesClassificationDataset(tokenizer, f"{DATA_DIR}/test_CLS.tsv")
    rows = []
    for si, sd in enumerate(seeds):
        torch.manual_seed(sd)
        train_loader = DataLoader(train_ds, batch_size=batch_size, collate_fn=collate_batch, shuffle=True)
        train_eval_loader = DataLoader(train_ds, batch_size=batch_size, collate_fn=collate_batch, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=batch_size, collate_fn=collate_batch, shuffle=False)

        encoder = TransformerEncoder(tokenizer.vocab_size, block_size, n_embd, n_head, n_layer, n_ff_encoder)
        clf = FeedforwardClassifier(n_input, n_hidden, n_output)
        model = EncoderClassifier(encoder, clf).to(device)
        if si == 0:
            print(f"Encoder parameters:    {count_params(encoder):,}")
            print(f"Classifier parameters: {count_params(clf):,}")
            print(f"Total parameters:      {count_params(model):,}")
        print(f"--- seed {sd} ---")
        opt = torch.optim.AdamW(model.parameters(), lr=learning_rate)
        for epoch in range(1, epochs_CLS + 1):
            model.train()
            total_loss, n = 0.0, 0
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                loss = F.cross_entropy(model(xb), yb)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total_loss += loss.item() * xb.size(0)
                n += xb.size(0)
            tr = compute_classifier_accuracy(model, train_eval_loader)
            te = compute_classifier_accuracy(model, test_loader)
            rows.append(dict(seed=sd, epoch=epoch, train_loss=total_loss / n, train_acc=tr, test_acc=te))
            print(f"epoch {epoch:2d} | train loss {total_loss / n:.4f} | train acc {tr:6.2f}% | test acc {te:6.2f}%")
        if si == 0:  # attention maps from the first seed only
            for i, s in enumerate([S1, S2], 1):
                print(f"\nSanity check, sentence {i}: {s}")
                run_sanity_check(tokenizer, model.encoder, s, f"{out}/part1_attention/sentence{i}")

    write_csv(f"{out}/part1_history.csv", rows)
    n = len(seeds)
    tr, te, ls = stack(rows, "train_acc", n), stack(rows, "test_acc", n), stack(rows, "train_loss", n)
    final = te[:, -1]
    print("\n=== Part 1 summary ===")
    print(f"Final-epoch test acc over {n} seed(s): {final.mean():.2f} +- {final.std(ddof=1) if n > 1 else 0:.2f}  {np.round(final, 2)}")
    print(f"Final-epoch train acc: {tr[:, -1].mean():.2f}")
    print(f"Best-epoch test acc (picked on test, optimistic): {te.max(axis=1).mean():.2f}")

    ep = np.arange(1, epochs_CLS + 1)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for arr, lab, ls_ in [(tr, "train", "--"), (te, "test", "-")]:
        m, s = mean_std(arr)
        ax[0].plot(ep, m, ls_, label=lab)
        ax[0].fill_between(ep, m - s, m + s, alpha=0.2)
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("accuracy (%)"); ax[0].set_title("Encoder + classifier accuracy")
    ax[0].legend(); ax[0].grid(alpha=0.3)
    m, s = mean_std(ls)
    ax[1].plot(ep, m); ax[1].fill_between(ep, m - s, m + s, alpha=0.2)
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("train loss"); ax[1].set_title("Training loss"); ax[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{out}/part1_curves.png", dpi=200); plt.close(fig)
    print(f"Wrote {out}/part1_curves.png")


# --------------------------------------------------------------------------- #
# Part 2
# --------------------------------------------------------------------------- #
def part2(tokenizer, seeds, iters, eval_every, out):
    print("\n===== Part 2: Decoder language model =====")
    os.makedirs(out, exist_ok=True)

    def read(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()

    train_ds = LanguageModelingDataset(tokenizer, read(f"{DATA_DIR}/train_LM.txt"), block_size)
    # fixed random subset of training windows for train perplexity (same for every eval/seed)
    g = torch.Generator().manual_seed(0)
    idx = torch.randperm(len(train_ds), generator=g)[:eval_batches_train * batch_size].tolist()
    train_eval_loader = DataLoader(Subset(train_ds, idx), batch_size=batch_size, shuffle=False)
    test_loaders = {}
    for name in ["obama", "wbush", "hbush"]:
        ds = LanguageModelingDataset(tokenizer, read(f"{DATA_DIR}/test_LM_{name}.txt"), block_size)
        test_loaders[name] = DataLoader(ds, batch_size=batch_size, shuffle=False)  # full test set

    rows = []
    for si, sd in enumerate(seeds):
        torch.manual_seed(sd)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        model = TransformerDecoderLM(tokenizer.vocab_size, block_size, n_embd, n_head, n_layer, n_ff_decoder).to(device)
        if si == 0:
            print(f"Decoder parameters: {count_params(model):,}")
        opt = torch.optim.AdamW(model.parameters(), lr=learning_rate)
        print(f"--- seed {sd} ---")

        def report(it):
            tr = compute_perplexity(model, train_eval_loader)
            te = {k: compute_perplexity(model, v) for k, v in test_loaders.items()}
            rows.append(dict(seed=sd, iter=it, train_ppl=tr, obama=te["obama"], wbush=te["wbush"], hbush=te["hbush"]))
            if it % 100 == 0 or it == iters:
                print(f"iter {it:4d} | train ppl {tr:8.2f} | obama {te['obama']:8.2f} | "
                      f"wbush {te['wbush']:8.2f} | hbush {te['hbush']:8.2f}")

        model.train()
        report(0)
        for i, (xb, yb) in enumerate(train_loader):
            if i >= iters:
                break
            xb, yb = xb.to(device), yb.to(device)
            loss = model(xb, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if (i + 1) % eval_every == 0 or (i + 1) == iters:
                report(i + 1)
        if si == 0:
            for i, s in enumerate([S1, S2], 1):
                print(f"\nSanity check, sentence {i}: {s}")
                run_sanity_check(tokenizer, model, s, f"{out}/part2_attention/sentence{i}")

    write_csv(f"{out}/part2_history.csv", rows)
    n = len(seeds)
    its = stack(rows, "iter", n)[0]
    print("\n=== Part 2 summary (final iteration) ===")
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for key, lab, ls_ in [("train_ppl", "train", "--"), ("obama", "Obama", "-"), ("wbush", "W. Bush", "-"), ("hbush", "H. Bush", "-")]:
        a = stack(rows, key, n)
        m, s = mean_std(a)
        ax.plot(its, m, ls_, label=lab)
        ax.fill_between(its, m - s, m + s, alpha=0.2)
        print(f"{lab:8s}: {a[:, -1].mean():8.2f}" + (f" +- {a[:, -1].std(ddof=1):.2f}" if n > 1 else ""))
    ax.set_yscale("log"); ax.set_xlabel("iteration"); ax.set_ylabel("perplexity (log scale)")
    ax.set_title("Decoder LM perplexity"); ax.legend(); ax.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(f"{out}/part2_perplexity.png", dpi=200); plt.close(fig)
    print(f"Wrote {out}/part2_perplexity.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("parts", nargs="*", choices=["part1", "part2"], help="which part(s) to run; default: both")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42], help="random seeds (default: 42)")
    parser.add_argument("--iters", type=int, default=max_iters, help="part 2 training iterations (default 500)")
    parser.add_argument("--eval-every", type=int, default=25, help="part 2 evaluation interval (default 25)")
    parser.add_argument("--out", default="results", help="output folder for CSVs, plots, attention maps")
    args = parser.parse_args()
    parts = args.parts or ["part1", "part2"]

    if not os.path.isdir(DATA_DIR):
        raise SystemExit(f"Data folder not found: {DATA_DIR}\n"
                         "Put the 'speechesdataset' folder next to main.py, or set PA2_DATA_DIR.")
    print("Loading data and creating tokenizer ...")
    tokenizer = SimpleTokenizer(' '.join(load_texts(DATA_DIR)))
    print("Vocabulary size is", tokenizer.vocab_size)

    if "part1" in parts:
        part1(tokenizer, args.seeds, args.out)
    if "part2" in parts:
        part2(tokenizer, args.seeds, args.iters, args.eval_every, args.out)


if __name__ == "__main__":
    main()