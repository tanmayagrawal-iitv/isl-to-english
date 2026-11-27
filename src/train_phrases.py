"""Closed-set phrase classifier on pose sequences.
Usage: python train_phrases.py --data phrases --out runs\\phrases
"""
import argparse, json, os
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import train as T

dev = T.dev


class Clips(Dataset):
    def __init__(s, df, d, train=False): s.df, s.d, s.train = df.reset_index(drop=True), d, train
    def __len__(s): return len(s.df)

    def __getitem__(s, i):
        r = s.df.iloc[i]; x = np.load(f"{s.d}/feats/{r.uid}.npy").astype(np.float32)
        if s.train:
            x = x * np.random.uniform(0.9, 1.1) + np.random.randn(*x.shape).astype(np.float32) * 0.01 * (x != 0)
        return torch.from_numpy(x), int(r.label)


def collate(b):
    xs, ys = zip(*b); L = max(len(x) for x in xs)
    X = torch.zeros(len(b), L, xs[0].shape[1]); pad = torch.ones(len(b), L, dtype=torch.bool)
    for i, x in enumerate(xs): X[i, :len(x)] = x; pad[i, :len(x)] = False
    return X, pad, torch.tensor(ys)


class PhraseNet(nn.Module):
    def __init__(s, in_dim, k, d=128, layers=2, drop=0.2):
        super().__init__()
        s.proj = nn.Sequential(nn.Linear(in_dim, d), nn.LayerNorm(d), nn.Dropout(drop)); s.pos = T.PosEnc(d)
        cfg = dict(d_model=d, nhead=4, dim_feedforward=d * 4, dropout=drop, batch_first=True, norm_first=True)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(**cfg), layers, norm=nn.LayerNorm(d), enable_nested_tensor=False)
        s.head = nn.Linear(d, k)

    def forward(s, x, pad):
        h = s.enc(s.pos(s.proj(x)), src_key_padding_mask=pad); m = (~pad).unsqueeze(-1).float()
        return s.head((h * m).sum(1) / m.sum(1))


@torch.no_grad()
def accuracy(model, dl, shuffle=False):
    model.eval(); c1 = c3 = n = 0
    for x, pad, y in dl:
        x, pad, y = x.to(dev), pad.to(dev), y.to(dev)
        if shuffle: x, pad = x.roll(1, 0), pad.roll(1, 0)
        top = model(x, pad).topk(min(3, model.head.out_features), 1).indices
        c1 += (top[:, 0] == y).sum().item(); c3 += (top == y[:, None]).any(1).sum().item(); n += len(y)
    return 100 * c1 / n, 100 * c3 / n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="phrases"); ap.add_argument("--out", default="runs/phrases")
    ap.add_argument("--epochs", type=int, default=80); ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--d", type=int, default=128); ap.add_argument("--layers", type=int, default=2)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.manual_seed(0); np.random.seed(0)
    m = pd.read_csv(f"{a.data}/manifest.csv"); classes = json.load(open(f"{a.data}/classes.json"))
    tr, va, te = (m[m.split == s] for s in ("train", "val", "test"))
    print(f"{len(classes)} classes | train {len(tr)} val {len(va)} test {len(te)} | majority-class baseline "
          f"{100 * te.label.value_counts().iloc[0] / len(te):.1f}% | chance {100 / len(classes):.1f}% | device {dev}")
    mk = lambda df, t: DataLoader(Clips(df, a.data, t), a.bs, shuffle=t, collate_fn=collate)
    tl, vl, tel = mk(tr, True), mk(va, False), mk(te, False)
    in_dim = np.load(f"{a.data}/feats/{m.uid.iloc[0]}.npy").shape[1]
    model = PhraseNet(in_dim, len(classes), a.d, a.layers).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2); lossf = nn.CrossEntropyLoss(label_smoothing=0.1)
    best = -1
    for ep in range(1, a.epochs + 1):
        model.train(); tot = 0
        for x, pad, y in tl:
            x, pad, y = x.to(dev), pad.to(dev), y.to(dev)
            loss = lossf(model(x, pad), y); opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        v1, v3 = accuracy(model, vl)
        if ep % 5 == 0 or ep == 1: print(f"epoch {ep:3d} | loss {tot / len(tl):.3f} | val top-1 {v1:.1f}% top-3 {v3:.1f}%")
        if v1 > best: best = v1; torch.save(model.state_dict(), f"{a.out}/best.pt")
    model.load_state_dict(torch.load(f"{a.out}/best.pt", map_location=dev))
    t1, t3 = accuracy(model, tel); s1, _ = accuracy(model, tel, True)
    res = dict(test_top1=t1, test_top3=t3, shuffled_pose_top1=s1, classes=len(classes), test_clips=len(te))
    print(json.dumps(res, indent=2)); json.dump(res, open(f"{a.out}/results.json", "w"), indent=2)
