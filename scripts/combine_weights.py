"""从两个离线项目按清单恢复课程仓库需要的全部权重。不会覆盖不同内容的同名文件。"""
from pathlib import Path
import hashlib
import json
import shutil
import sys

root = Path(__file__).resolve().parents[1]
lab = root / "algorithms" / "audio_protection"
folders = [root.parent / n / "project" for n in ("项目一-潜空间音频水印", "项目二-说话人特征量化保护")]
def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
def main():
    todo=[]
    for rel,record in json.loads((lab / 'assets.json').read_text(encoding='utf-8')).items():
        if not rel.startswith("weights/"):
            continue
        dest=lab / rel
        if not dest.resolve().is_relative_to((lab/"weights").resolve()):
            raise ValueError("非法权重路径")
        if dest.exists():
            if digest(dest)!=record['sha256']:
                raise ValueError("已有同名文件内容不符，停止导入。"+rel)
            continue
        sources=[f/rel for f in folders if (f/rel).is_file() and (f/rel).resolve().is_relative_to(f.resolve())]
        if len(sources)!=1 or digest(sources[0])!=record['sha256']:
            raise ValueError("请确认两个离线项目均完整解压到课程仓库的同级目录。缺失或校验失败的文件为 "+rel)
        todo.append((sources[0],dest))
    for src,dest in todo:
        dest.parent.mkdir(exist_ok=True,parents=True)
        with src.open("rb") as inp,dest.open("xb") as out:
            shutil.copyfileobj(inp,out)
    print("已导入并校验",len(todo),"个文件")
if __name__=="__main__":
    main()
