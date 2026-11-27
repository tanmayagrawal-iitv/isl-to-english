"""Extract only the pose files you need from the iSign multipart archive.
Reads the 4 parts as one virtual file, so you do NOT need to join them (saves ~170 GB of disk).
Handles zip and tar / tar.gz. Resumable: already-extracted files are skipped.
Usage: python extract_poses.py --archive poses.tar   (or --parts_dir isign)
       python extract_poses.py --parts_dir isign --out poses --csv isign/iSign_v1.1.csv --max_files 5000
"""
import argparse, glob, io, os, shutil, tarfile, zipfile
import pandas as pd


class MultiPartFile(io.RawIOBase):
    def __init__(s, paths):
        s.files = [open(p, "rb") for p in paths]
        s.sizes = [os.path.getsize(p) for p in paths]
        s.total, s.pos = sum(s.sizes), 0

    def readable(s): return True
    def seekable(s): return True
    def tell(s): return s.pos

    def seek(s, off, whence=0):
        s.pos = off if whence == 0 else s.pos + off if whence == 1 else s.total + off
        return s.pos

    def readinto(s, b):
        got = 0
        while got < len(b) and s.pos < s.total:
            start = 0
            for f, sz in zip(s.files, s.sizes):
                if s.pos < start + sz: break
                start += sz
            f.seek(s.pos - start)
            chunk = f.read(min(len(b) - got, start + sz - s.pos))
            if not chunk: break
            b[got:got + len(chunk)] = chunk
            got += len(chunk); s.pos += len(chunk)
        return got


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts_dir", help="folder containing iSign-poses_v1.1_part_* files")
    ap.add_argument("--archive", help="OR: path to ONE already-joined archive (.tar / .tar.gz / .zip)")
    ap.add_argument("--out", default="poses")
    ap.add_argument("--csv"); ap.add_argument("--uid_col", default="uid"); ap.add_argument("--text_col", default="text")
    ap.add_argument("--max_files", type=int, default=5000)
    a = ap.parse_args()

    if a.archive:
        parts = [a.archive]
    elif a.parts_dir:
        parts = sorted(glob.glob(os.path.join(a.parts_dir, "**", "iSign-poses_v1.1_part_*"), recursive=True))
    else:
        raise SystemExit("Give --archive <file> or --parts_dir <folder>")
    if not parts or not all(os.path.isfile(p) for p in parts):
        raise SystemExit(f"Archive file(s) not found: {parts}")
    print("parts:", [os.path.basename(p) for p in parts])
    f = io.BufferedReader(MultiPartFile(parts), 1 << 20)
    head = f.read(512); f.seek(0)

    keep = None
    if a.csv:  # only extract clips we will actually use (short sentences)
        df = pd.read_csv(a.csv); n = df[a.text_col].astype(str).str.split().str.len()
        keep = set(df[(n >= 3) & (n <= 15)][a.uid_col].astype(str))
        print(f"{len(keep)} clips in the CSV have 3-15 words")

    def want(name):
        return name.endswith(".pose") and (keep is None or os.path.splitext(os.path.basename(name))[0] in keep)

    os.makedirs(a.out, exist_ok=True)
    count = 0

    def save(name, src):
        global count
        dst = os.path.join(a.out, os.path.basename(name))
        if not os.path.exists(dst):
            with open(dst, "wb") as out: shutil.copyfileobj(src, out)
        count += 1
        if count % 500 == 0: print("extracted", count)

    if head[:4] == b"PK\x03\x04":
        print("format: zip")
        zf = zipfile.ZipFile(f)
        for info in zf.infolist():
            if count >= a.max_files: break
            if want(info.filename):
                with zf.open(info) as src: save(info.filename, src)
    elif head[:2] == b"\x1f\x8b" or head[:3] == b"BZh" or head[:6] == b"\xfd7zXZ\x00" or head[257:262] == b"ustar":
        print("format: tar (streaming; this reads the archive from the start)")
        with tarfile.open(fileobj=f, mode="r|*") as tf:
            for m in tf:
                if count >= a.max_files: break
                if m.isfile() and want(m.name): save(m.name, tf.extractfile(m))
    else:
        raise SystemExit(f"Unknown archive type. First bytes: {head[:16]!r}. "
                         "If it starts with 37 7A BC AF it is 7z: join the parts and use 7-Zip. Send me these bytes.")
    print(f"done: {count} pose files in {a.out}")
