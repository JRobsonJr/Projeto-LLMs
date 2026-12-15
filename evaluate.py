import argparse
import hashlib
import math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer
from llms_from_scratch.ch04 import GPTModel

GPT_CONFIG = {
    "vocab_size": 16000,
    "context_length": 256,
    "emb_dim": 256,
    "n_heads": 4,
    "n_layers": 4,
    "drop_rate": 0.1,
    "qkv_bias": False,
}

SEP = "\n<|endoftext|>\n"


class TokenizadorUFCG:
    def __init__(self, caminho):
        self.tok = Tokenizer.from_file(caminho)
        self.eot_id = self.tok.token_to_id("<|endoftext|>")
        self.n_vocab = self.tok.get_vocab_size()

    def encode_batch(self, textos):
        return [e.ids for e in self.tok.encode_batch(textos)]

    def decode(self, ids):
        return self.tok.decode(list(ids), skip_special_tokens=False)


class GPTDatasetTokens(Dataset):
    def __init__(self, token_ids, max_length, stride):
        self.ids = torch.from_numpy(token_ids.astype(np.int64))
        self.max_length, self.stride = max_length, stride
        self.n = len(range(0, len(token_ids) - max_length, stride))

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        i = idx * self.stride
        return self.ids[i:i + self.max_length], self.ids[i + 1:i + self.max_length + 1]


class PyTorchMultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, num_heads, dropout=0.0, qkv_bias=False):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.d_out = d_out
        self.qkv = nn.Linear(d_in, 3 * d_out, bias=qkv_bias)
        self.proj = nn.Linear(d_out, d_out)
        self.dropout = dropout

    def forward(self, x):
        b, t, _ = x.shape
        qkv = self.qkv(x).view(b, t, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv
        use_dropout = 0.0 if not self.training else self.dropout
        out = nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=use_dropout, is_causal=True
        )
        return self.proj(out.transpose(1, 2).contiguous().view(b, t, self.d_out))


class MoEFeedForward(nn.Module):
    def __init__(self, emb_dim, hidden_dim, num_experts=8, top_k=2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(emb_dim, num_experts, bias=False)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(emb_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, emb_dim),
            )
            for _ in range(num_experts)
        ])

    def forward(self, x):
        b, t, d = x.shape
        x_flat = x.view(-1, d)
        probs = nn.functional.softmax(self.router(x_flat), dim=-1)
        topk_probs, topk_idx = torch.topk(probs, self.top_k, dim=-1)
        topk_weights = topk_probs / (topk_probs.sum(dim=-1, keepdim=True) + 1e-9)

        out = torch.zeros_like(x_flat)
        for i, expert in enumerate(self.experts):
            token_idx, k_idx = torch.where(topk_idx == i)
            if token_idx.numel() > 0:
                expert_out = expert(x_flat[token_idx])
                weights = topk_weights[token_idx, k_idx].unsqueeze(-1)
                out.index_add_(0, token_idx, (expert_out * weights).to(out.dtype))
        return out.view(b, t, d)


class RMSNorm(nn.Module):
    def __init__(self, emb_dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(emb_dim))

    def forward(self, x):
        x_fp32 = x.float()
        means = x_fp32.pow(2).mean(dim=-1, keepdim=True)
        return (x_fp32 * torch.rsqrt(means + self.eps) * self.weight).to(dtype=x.dtype)


class SiLU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


class SwiGLUFeedForward(nn.Module):
    def __init__(self, cfg, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(cfg["emb_dim"], hidden_dim, bias=False)
        self.fc2 = nn.Linear(cfg["emb_dim"], hidden_dim, bias=False)
        self.fc3 = nn.Linear(hidden_dim, cfg["emb_dim"], bias=False)
        self.silu = SiLU()

    def forward(self, x):
        return self.fc3(self.silu(self.fc1(x)) * self.fc2(x))


def reconstituir_modelo(tipo, usar_flash_attn=True):
    model = GPTModel(GPT_CONFIG)
    emb_dim = GPT_CONFIG["emb_dim"]

    if usar_flash_attn:
        for block in model.trf_blocks:
            block.att = PyTorchMultiHeadAttention(
                d_in=emb_dim,
                d_out=emb_dim,
                num_heads=GPT_CONFIG["n_heads"],
                dropout=GPT_CONFIG["drop_rate"],
                qkv_bias=GPT_CONFIG["qkv_bias"],
            )

    if tipo == "treino_2":
        for block in model.trf_blocks:
            block.ff = MoEFeedForward(emb_dim, hidden_dim=512, num_experts=8, top_k=2)
    elif tipo == "treino_3":
        for block in model.trf_blocks:
            block.ff = MoEFeedForward(emb_dim, hidden_dim=128, num_experts=8, top_k=2)
    elif tipo == "treino_4":
        for block in model.trf_blocks:
            block.norm1 = RMSNorm(emb_dim, eps=1e-5)
            block.norm2 = RMSNorm(emb_dim, eps=1e-5)
            block.ff = SwiGLUFeedForward(GPT_CONFIG, hidden_dim=688)
        model.final_norm = RMSNorm(emb_dim, eps=1e-5)
    elif tipo != "treino_1" and tipo != "treino_0":
        raise ValueError(f"Tipo de modelo inválido: {tipo}")

    return model


def sha256_arquivo(caminho):
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


@torch.no_grad()
def avaliar_bpb(model, loader, bytes_por_token, device):
    model.eval()
    soma_loss, soma_bytes = 0.0, 0
    for xb, yb in loader:
        logits = model(xb.to(device))
        soma_loss += nn.functional.cross_entropy(
            logits.flatten(0, 1), yb.to(device).flatten(), reduction="sum"
        ).item()
        soma_bytes += bytes_por_token[yb].sum().item()
    return soma_loss / (math.log(2) * soma_bytes)


def main():
    parser = argparse.ArgumentParser(
        description="Calcula o BPB de um checkpoint sobre um arquivo de texto."
    )
    parser.add_argument("--checkpoint", required=True, help="Caminho para o arquivo .pt.")
    parser.add_argument("--texto", required=True, help="Caminho para o arquivo .txt (ex.: val.txt ou test.txt).")
    parser.add_argument(
        "--tokenizer",
        default="tokenizer_16k/tokenizer.json",
        help="Caminho para tokenizer.json (padrão: tokenizer_16k/tokenizer.json).",
    )
    parser.add_argument(
        "--modelo",
        required=True,
        choices=["treino_0", "treino_1", "treino_2", "treino_3", "treino_4"],
        help="Arquitetura correspondente ao checkpoint.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = TokenizadorUFCG(args.tokenizer)

    with open(args.texto, encoding="utf-8") as f:
        docs = [d for d in f.read().split(SEP) if d.strip()]

    pedacos = []
    for i in range(0, len(docs), 1000):
        for ids in tokenizer.encode_batch(docs[i:i + 1000]):
            pedacos.append(np.asarray(ids + [tokenizer.eot_id], dtype=np.uint16))
    token_ids = np.concatenate(pedacos)

    dataset = GPTDatasetTokens(token_ids, GPT_CONFIG["context_length"], GPT_CONFIG["context_length"])
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, drop_last=False)

    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    state_dict = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    usar_flash_attn = any("att.qkv.weight" in k for k in state_dict.keys())

    model = reconstituir_modelo(args.modelo, usar_flash_attn=usar_flash_attn).to(device)
    model.load_state_dict(state_dict)

    bytes_por_token = torch.tensor(
        [len(tokenizer.decode([i]).encode("utf-8")) for i in range(tokenizer.n_vocab)]
    )
    bytes_por_token[tokenizer.eot_id] = 1

    bpb = avaliar_bpb(model, loader, bytes_por_token, device)
    print(f"Dispositivo: {device}")
    print(f"Checkpoint:  {args.checkpoint}")
    print(f"SHA-256:     {sha256_arquivo(args.checkpoint)}")
    print(f"Arquivo:     {args.texto} ({len(token_ids):,} tokens)")
    print(f"BPB:         {bpb:.4f}")


if __name__ == "__main__":
    main()