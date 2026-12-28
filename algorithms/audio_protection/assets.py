"""校验本地资源，或者在 Git 源码副本中恢复未打包的大文件。"""
import argparse
from hashlib import sha256
import json
import zipfile
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "assets.json"


def digest(path):
    h=sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(2**20),b""):
            h.update(part)
    return h.hexdigest()


def check(fetch=False, bundle=None):
    table = json.loads(MANIFEST.read_text(encoding="utf-8"))
    errors = []
    need_calibration = False
    for name, item in table.items():
        f = (ROOT / name).resolve()
        if not f.is_relative_to(ROOT):
            raise ValueError("清单路径无效")
        if fetch and name == "weights/calibration.npz" and not f.exists():
            need_calibration = True
            continue
        if not f.exists() and bundle is not None and name.startswith("weights/"):
            # 只读取清单内的固定文件，既不展开原包，也不执行其中的程序。
            member = bundle.getinfo("project/" + name)
            if member.file_size != item["bytes"]:
                raise ValueError("离线包版本不同，文件大小不符 "+name)
            f.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=f.parent) as temp:
                dest = Path(temp) / "part"
                with bundle.open(member) as source, dest.open("wb") as out:
                    shutil.copyfileobj(source, out)
                if digest(dest) != item["sha256"]:
                    raise ValueError("离线包内容校验失败 "+name)
                if not f.exists():
                    dest.rename(f)
        if not f.exists() and fetch and item.get("url"):
            f.parent.mkdir(parents=True,exist_ok=True)
            print("下载",name,flush=True)
            with tempfile.TemporaryDirectory(dir=f.parent) as temp:
                dest = Path(temp)/"part"
                with urlopen(item["url"], timeout=90) as response, dest.open("wb") as out:
                    shutil.copyfileobj(response, out)
                if digest(dest) != item["sha256"]:
                    raise ValueError("下载内容校验失败 "+name)
                if not f.exists():
                    dest.rename(f)
        if not f.is_file() or digest(f)!=item["sha256"]:
            errors.append(name)
    if errors:
        raise SystemExit("文件缺失或校验不符，未覆盖原文件。请从原包恢复\n"+"\n".join(errors))
    if need_calibration:
        print("公开文件已校验。还缺本组的 weights/calibration.npz，"
              "请按 docs/实验复算.md 恢复，随后运行 python assets.py 做完整校验。")
    else:
        print(f"模型、码本和示例校验通过（{len(table)} 个文件）")


if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    source=cli.add_mutually_exclusive_group()
    source.add_argument("--fetch",action="store_true",help="恢复原作者公开文件，校准结果另行提供")
    source.add_argument("--from-zip",type=Path,help="从课程离线包的 project/weights 校验导入")
    args=cli.parse_args()
    if args.from_zip:
        with zipfile.ZipFile(args.from_zip) as archive:
            check(bundle=archive)
    else:
        check(args.fetch)
