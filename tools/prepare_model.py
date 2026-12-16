"""核对本机 Paraformer 文件。仅在显式给出 --download 后才从公开模型页下载。"""
import argparse
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
import urllib.request

BASE = "https://huggingface.co/csukuangfj/sherpa-onnx-paraformer-zh-2023-09-14/resolve/main/"
FILES = {
    "model.int8.onnx": (243371218, "f36a0433bcf096bd6d6f11b80a3ac8bed110bdca632fe0d731df8d1a84475945"),
    "tokens.txt": (75756, "59aba8873a2ed1e122c25fee421e25f283b63290efbde85c1f01a853d83cb6e6"),
}


def valid(path):
    n, expected = FILES[path.name]
    if not path.is_file() or path.stat().st_size != n:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == expected


def download(path):
    n, expected = FILES[path.name]
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        size = 0
        with urllib.request.urlopen(BASE + path.name + "?download=true", timeout=90) as source:
            with temp.open("wb") as out:
                while block := source.read(1024 * 1024):
                    size += len(block)
                    if size > n:
                        raise ValueError("下载的文件超过预期大小")
                    out.write(block)
                    digest.update(block)
        if size != n or digest.hexdigest() != expected:
            raise ValueError("下载文件与本次实测版本不一致，未写入模型目录")
        if path.exists():
            raise FileExistsError("目录中已经有同名文件")
        temp.rename(path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="下载缺少的文件，已有文件不覆盖")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / "models" / "paraformer"
    for name in FILES:
        path = root / name
        if not path.exists() and args.download:
            print("下载", name, flush=True)
            download(path)
        if not valid(path):
            raise SystemExit(f"{name} 文件缺失或校验不匹配。请对照 README.md 中的模型来源。")
        print(name, "SHA-256 校验通过")


if __name__ == "__main__":
    main()
