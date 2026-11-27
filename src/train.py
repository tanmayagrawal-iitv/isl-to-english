"""Pose -> English Transformer.
  python train.py --data processed_full --out runs/base
  python train.py --data processed_full --out runs/feat --rel --vel          (richer input features)
  python train.py --data processed_full --out runs/down --down 2             (compress time 2x: faster, often better)
Long runs on Colab: add  --amp --workers 2 --resume  and point --out at a Google Drive folder.
--thoughts K adds the simplified "latent thoughts" idea from the SignThought paper.
"""
import argparse, json, math, os, time
import numpy as np, pandas as pd, sacrebleu, sentencepiece as spm, torch, torch.nn as nn
from rouge_score import rouge_scorer
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from features_extra import add_features
from face_points import PRESETS
from decoding import banned_next_tokens

BASE_DIM = 134   # 25 body points + 2 x 21 hand points, x and y
PAD, UNK, BOS, EOS = 0, 1, 2, 3
dev = "cuda" if torch.cuda.is_available() else "cpu"


class PoseText(Dataset):
    def __init__(s, df, feat_dir, sp, train=False, rel=False, vel=False, ncols=None):
        s.df, s.dir, s.sp, s.train, s.rel, s.vel, s.ncols = df.reset_index(drop=True), feat_dir, sp, train, rel, vel, ncols

    def __len__(s): return len(s.df)

    def __getitem__(s, i):
        r = s.df.iloc[i]
        try:
            x = np.load(f"{s.dir}/{r.uid}.npy").astype(np.float32)[:, :s.ncols]   # ncols: use only the first N stored values (drops face points)
        except Exception as e:
            raise RuntimeError(f"cannot read clip '{r.uid}' ({s.dir}/{r.uid}.npy): {e!r}") from e
        if s.train:
            x = x + np.random.randn(*x.shape).astype(np.float32) * 0.01 * (x != 0)
        x = add_features(x, s.rel, s.vel)
        ids = [BOS] + s.sp.encode(r.text.lower())[:46] + [EOS]
        return r.uid, torch.from_numpy(x), torch.tensor(ids)


def collate(b):
    uids, xs, ys = zip(*b)
    T, L = max(len(x) for x in xs), max(len(y) for y in ys)
    X = torch.zeros(len(b), T, xs[0].shape[1]); pad = torch.ones(len(b), T, dtype=torch.bool)
    Y = torch.zeros(len(b), L, dtype=torch.long)
    for i, (x, y) in enumerate(zip(xs, ys)):
        X[i, :len(x)] = x; pad[i, :len(x)] = False; Y[i, :len(y)] = y
    return list(uids), X, pad, Y


class PosEnc(nn.Module):
    def __init__(s, d, n=512):
        super().__init__()
        pe = torch.zeros(n, d); p = torch.arange(n)[:, None]
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(p * div), torch.cos(p * div)
        s.register_buffer("pe", pe[None])

    def forward(s, x): return x + s.pe[:, :x.size(1)]


class SignTransformer(nn.Module):
    def __init__(s, in_dim, vocab, d=256, heads=4, layers=3, ff=1024, drop=0.1, k=0, down=1):
        super().__init__()
        s.d, s.k, s.down = d, k, down
        s.proj = nn.Sequential(nn.Linear(in_dim, d), nn.LayerNorm(d), nn.Dropout(drop))
        if down > 1:  # strided convolution over time: fewer, richer frames
            s.conv = nn.Sequential(nn.Conv1d(d, d, 3, stride=down, padding=1), nn.GELU())
        s.pos, s.emb = PosEnc(d), nn.Embedding(vocab, d, padding_idx=PAD)
        cfg = dict(d_model=d, nhead=heads, dim_feedforward=ff, dropout=drop, batch_first=True, norm_first=True)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(**cfg), layers, norm=nn.LayerNorm(d), enable_nested_tensor=False)
        s.dec = nn.TransformerDecoder(nn.TransformerDecoderLayer(**cfg), layers, norm=nn.LayerNorm(d))
        if k > 0:  # K learnable "thought" queries that read the encoder output (simplified SignThought)
            s.thoughts = nn.Parameter(torch.randn(k, d) * 0.02)
            s.think = nn.TransformerDecoder(nn.TransformerDecoderLayer(**cfg), 2, norm=nn.LayerNorm(d))
        s.out = nn.Linear(d, vocab)

    def encode(s, x, pad):
        h = s.proj(x)
        if s.down > 1:
            lens = (~pad).sum(1)
            h = s.conv(h.transpose(1, 2)).transpose(1, 2)
            pad = torch.arange(h.size(1), device=h.device)[None] * s.down >= lens[:, None]
        h = s.enc(s.pos(h), src_key_padding_mask=pad)
        if s.k:
            B = x.size(0)
            cm = torch.triu(torch.ones(s.k, s.k, dtype=torch.bool, device=x.device), 1)  # ordered chain
            c = s.think(s.thoughts[None].expand(B, -1, -1), h, tgt_mask=cm, memory_key_padding_mask=pad)
            h = torch.cat([c, h], 1)
            pad = torch.cat([torch.zeros(B, s.k, dtype=torch.bool, device=x.device), pad], 1)
        return h, pad

    def decode(s, y, mem, mpad):
        n = y.size(1)
        cm = torch.triu(torch.ones(n, n, dtype=torch.bool, device=y.device), 1)
        h = s.dec(s.pos(s.emb(y)), mem, tgt_mask=cm, tgt_key_padding_mask=(y == PAD), memory_key_padding_mask=mpad)
        return s.out(h)

    def forward(s, x, pad, y_in):
        mem, mpad = s.encode(x, pad)
        return s.decode(y_in, mem, mpad)


@torch.no_grad()
def greedy(model, x, pad, max_len=48, no_repeat=0):
    mem, mpad = model.encode(x, pad)
    ys = torch.full((x.size(0), 1), BOS, device=x.device)
    done = torch.zeros(x.size(0), dtype=torch.bool, device=x.device)
    for _ in range(max_len):
        logits = model.decode(ys, mem, mpad)[:, -1]
        if no_repeat > 1:                                   # forbid repeating any n-gram (stops loops like "usa, usa, usa")
            done_l = done.tolist()
            for b, seq in enumerate(ys.tolist()):
                if not done_l[b]:
                    for t in banned_next_tokens(seq, no_repeat): logits[b, t] = float("-inf")
        nxt = logits.argmax(-1)
        nxt = torch.where(done, torch.zeros_like(nxt), nxt)
        ys = torch.cat([ys, nxt[:, None]], 1)
        done |= nxt == EOS
        if done.all(): break
    return ys[:, 1:].tolist()


def evaluate(model, loader, sp, shuffle=False, no_repeat=0):
    model.eval(); uids, refs, hyps = [], [], []
    for u, x, pad, y in loader:
        x, pad = x.to(dev), pad.to(dev)
        if shuffle:  # sanity check: give every clip somebody else's pose
            x, pad = x.roll(1, 0), pad.roll(1, 0)
        for ids in greedy(model, x, pad, no_repeat=no_repeat):
            ids = ids[:ids.index(EOS)] if EOS in ids else ids
            hyps.append(sp.decode([i for i in ids if i > EOS]))
        refs += [sp.decode([i for i in r.tolist() if i > EOS]) for r in y]; uids += u
    bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
    sc = rouge_scorer.RougeScorer(["rougeL"])
    rouge = 100 * np.mean([sc.score(r, h)["rougeL"].fmeasure for r, h in zip(refs, hyps)])
    return bleu, rouge, uids, refs, hyps


@torch.no_grad()
def val_loss(model, loader, shuffle=False):
    """Teacher-forced loss on val data. If it is lower with the real poses than with shuffled poses, the model uses the signing."""
    model.eval(); tot, n = 0.0, 0
    for _, x, pad, y in loader:
        x, pad, y = x.to(dev), pad.to(dev), y.to(dev)
        if shuffle: x, pad = x.roll(1, 0), pad.roll(1, 0)
        lg = model(x, pad, y[:, :-1])
        tot += nn.functional.cross_entropy(lg.reshape(-1, lg.size(-1)), y[:, 1:].reshape(-1), ignore_index=PAD, reduction="sum").item()
        n += (y[:, 1:] != PAD).sum().item()
    return tot / n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="processed"); ap.add_argument("--out", default="runs/base")
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--d", type=int, default=256); ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--thoughts", type=int, default=0); ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--vocab", type=int, default=4000); ap.add_argument("--val_n", type=int, default=500)
    ap.add_argument("--rel", action="store_true", help="add hand-shape features (hand points relative to the wrist)")
    ap.add_argument("--vel", action="store_true", help="add frame-to-frame motion features")
    ap.add_argument("--down", type=int, default=1, help="compress time by this factor with a strided conv")
    ap.add_argument("--face", choices=list(PRESETS), default=None, help="face points to feed the model; default = everything stored in the data. Use --face none on face data to get the no-face model")
    ap.add_argument("--amp", action="store_true", help="mixed precision (GPU only, faster)")
    ap.add_argument("--workers", type=int, default=0, help="data loading processes (use 2 on Colab, 0 on Windows)")
    ap.add_argument("--resume", action="store_true", help="continue from last.pt in --out")
    ap.add_argument("--max_train", type=int, default=0, help="use only this many training clips (for quick tests)")
    ap.add_argument("--seed", type=int, default=0, help="random seed; run the same setting with another seed to measure training noise")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); torch.manual_seed(a.seed); np.random.seed(a.seed)

    m = pd.read_csv(f"{a.data}/manifest.csv")
    tr, va, te = (m[m.split == s] for s in ("train", "val", "test"))
    if a.max_train: tr = tr.head(a.max_train)
    print(f"train {len(tr)} | val {len(va)} | test {len(te)} | device {dev}")
    if not (a.resume and os.path.exists(f"{a.out}/sp.model")):
        with open(f"{a.out}/sp_train.txt", "w") as f:
            f.write("\n".join(tr.text.str.lower()))
        spm.SentencePieceTrainer.train(input=f"{a.out}/sp_train.txt", model_prefix=f"{a.out}/sp", vocab_size=a.vocab,
                                       pad_id=PAD, unk_id=UNK, bos_id=BOS, eos_id=EOS, hard_vocab_limit=False,
                                       character_coverage=1.0, minloglevel=2)
    sp = spm.SentencePieceProcessor(model_file=f"{a.out}/sp.model")

    fd = f"{a.data}/feats"
    fcfg = f"{a.data}/feature_config.json"
    data_face = json.load(open(fcfg)).get("face", "none") if os.path.exists(fcfg) else "none"
    face = a.face or data_face                                  # which face points the model gets
    ncols = BASE_DIM + 2 * len(PRESETS[face])
    stored = np.load(f"{fd}/{m.uid.iloc[0]}.npy").shape[1]
    if stored < ncols:
        raise SystemExit(f"--face {face} needs {ncols} stored values per frame but this data has {stored}. Re-run preprocess.py with --face {face}.")
    in_dim = add_features(np.load(f"{fd}/{m.uid.iloc[0]}.npy")[:5, :ncols].astype(np.float32), a.rel, a.vel).shape[1]
    json.dump(dict(d=a.d, layers=a.layers, thoughts=a.thoughts, down=a.down, rel=a.rel, vel=a.vel, face=face, in_dim=in_dim),
              open(f"{a.out}/config.json", "w"))
    mk = lambda df, t: DataLoader(PoseText(df, fd, sp, t, a.rel, a.vel, ncols), a.bs, shuffle=t, collate_fn=collate,
                                  num_workers=a.workers, pin_memory=(dev == "cuda"), persistent_workers=a.workers > 0)
    tl, vl, tel = mk(tr, True), mk(va.head(a.val_n), False), mk(te, False)
    V = sp.get_piece_size()

    model = SignTransformer(in_dim, V, a.d, 4, a.layers, a.d * 4, 0.1, a.thoughts, a.down).to(dev)
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M | input dim {in_dim} | down {a.down}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / 200, (200 / (s + 1)) ** 0.5))
    lossf = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=0.1)
    use_amp = a.amp and dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start, best, last = 1, float("inf"), f"{a.out}/last.pt"
    if a.resume and os.path.exists(last):
        ck = torch.load(last, map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best = ck["epoch"] + 1, ck["best"]
        print(f"resumed: epochs 1-{ck['epoch']} already done")

    for ep in range(start, a.epochs + 1):
        model.train(); tot = 0; t0 = time.time()
        for _, x, pad, y in tqdm(tl, desc=f"epoch {ep}", leave=False):
            x, pad, y = x.to(dev), pad.to(dev), y.to(dev)
            with torch.autocast(device_type=dev, dtype=torch.float16, enabled=use_amp):
                logits = model(x, pad, y[:, :-1])
            loss = lossf(logits.float().reshape(-1, V), y[:, 1:].reshape(-1))
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        b, r, *_ = evaluate(model, vl, sp)
        v, vs = val_loss(model, vl), val_loss(model, vl, True)
        print(f"epoch {ep:2d} | train {tot / len(tl):.3f} | val loss {v:.3f} (shuffled poses {vs:.3f}, gap {vs - v:+.3f}) "
              f"| val BLEU {b:.2f} ROUGE-L {r:.2f} | {time.time() - t0:.0f}s", flush=True)
        logf = f"{a.out}/log.csv"                               # one row per epoch, for the report's training curves
        new_log = not os.path.exists(logf)
        with open(logf, "a") as f:
            if new_log: f.write("epoch,train_loss,val_loss,val_loss_shuffled,gap,val_bleu,val_rouge,seconds\n")
            f.write(f"{ep},{tot / len(tl):.4f},{v:.4f},{vs:.4f},{vs - v:.4f},{b:.3f},{r:.3f},{time.time() - t0:.0f}\n")
        if v < best:
            best = v; torch.save(model.state_dict(), f"{a.out}/best.pt")
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=ep, best=best), last)

    model.load_state_dict(torch.load(f"{a.out}/best.pt", map_location=dev))
    b, r, uids, refs, hyps = evaluate(model, tel, sp)
    sb, sr, _, _, shyps = evaluate(model, tel, sp, shuffle=True)
    res = dict(test_bleu=b, test_rouge_l=r, shuffled_pose_bleu=sb, shuffled_pose_rouge_l=sr, thoughts=a.thoughts,
               rel=a.rel, vel=a.vel, down=a.down, train_clips=len(tr), test_clips=len(te))
    print(json.dumps(res, indent=2))
    json.dump(res, open(f"{a.out}/results.json", "w"), indent=2)
    pd.DataFrame(dict(uid=uids, reference=refs, raw=hyps, raw_shuffled=shyps)).to_csv(f"{a.out}/predictions.csv", index=False)
