import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch


class Utilities:
    def __init__(self, tokenizer, model):
        self.tokenizer = tokenizer
        self.model = model

    def sanity_check(self, sentence, block_size, save_dir=".", n_head=None):
        """Run the sentence through the model, check that every attention row sums
        to 1, and save one heatmap per (layer, head) as attention_map_<j>.png in
        save_dir. If n_head is given, titles read "Layer l, Head h". The plotted map
        is cropped to the real tokens (padding is dropped from the figure only; the
        normalization test still uses the full block_size x block_size map)."""
        os.makedirs(save_dir, exist_ok=True)
        wordids = self.tokenizer.encode(sentence)
        n_real = min(len(wordids), block_size)

        padded_sentence = wordids[:block_size] + [0] * (block_size - len(wordids))
        input_tensor = torch.tensor(padded_sentence, dtype=torch.long).unsqueeze(0)
        print("Input tensor shape:", input_tensor.shape)

        _, attn_maps = self.model(input_tensor)
        print("Number of attention maps:", len(attn_maps))

        labels = [self.tokenizer.decode([i]) for i in wordids[:n_real]]

        for j, attn_map in enumerate(attn_maps):
            full = attn_map.squeeze(0).detach().cpu()

            total_prob_over_rows = torch.sum(full, dim=1)
            if torch.any(total_prob_over_rows < 0.99) or torch.any(total_prob_over_rows > 1.01):
                print("Failed normalization test: probabilities do not sum to 1.0 over rows")
                print("Total probability over rows:", total_prob_over_rows.numpy())

            att_map = full[:n_real, :n_real].numpy()
            fig, ax = plt.subplots(figsize=(6, 5))
            cax = ax.imshow(att_map, cmap="hot", interpolation="nearest")
            ax.xaxis.tick_top()
            ax.set_xticks(range(n_real))
            ax.set_yticks(range(n_real))
            ax.set_xticklabels(labels, rotation=90, fontsize=8)
            ax.set_yticklabels(labels, fontsize=8)
            fig.colorbar(cax, ax=ax)
            if n_head:
                title = f"Layer {j // n_head + 1}, Head {j % n_head + 1}"
            else:
                title = f"Attention Map {j + 1}"
            ax.set_title(title, pad=40)
            fig.tight_layout()
            fig.savefig(os.path.join(save_dir, f"attention_map_{j + 1}.png"), dpi=150)
            plt.close(fig)