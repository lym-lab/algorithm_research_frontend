"""Create a private handoff ZIP for a selected, verified LibriTTS manifest."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from io import StringIO,BytesIO
from pathlib import Path
import wave
import zipfile

from restore_frozen_libritts import safe_relative,check_wav


def csv_bytes(rows):
    text=StringIO(newline="")
    writer=csv.DictWriter(text,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue().encode("utf-8")


def package(manifest, split, output):
    with manifest.open(encoding="utf-8-sig",newline="") as source:
        rows=[row for row in csv.DictReader(source) if row["split"]==split]
    if not rows:
        raise ValueError("Empty split.")
    checked=[]
    with zipfile.ZipFile(output,"w",zipfile.ZIP_DEFLATED,compresslevel=5) as archive:
        for row in rows:
            rel=safe_relative(row["path"])
            audio=manifest.parent.joinpath(*rel)
            data=audio.read_bytes()
            wave_hash=sha256(data).hexdigest()
            if row.get("wav_sha256"):
                dep=check_wav(data,row)
            else:
                # Stage-2's pcm_sha256 field hashes the complete WAV.
                if wave_hash!=row["pcm_sha256"]:
                    raise ValueError(f"Stage-2 WAV mismatch: {row['path']}")
                with wave.open(BytesIO(data),"rb") as pcm:
                    rate,count=pcm.getframerate(),pcm.getnframes()
                    assert (rate,pcm.getnchannels(),pcm.getsampwidth())==(24000,1,2)
                    values=pcm.readframes(count)
                    assert len(values)==2*count
                    dep={"sample_rate":rate,"samples":count,"pcm_sha256":sha256(values).hexdigest()}
            archive.writestr(row["path"],data)
            checked.append({"path":row["path"],"speaker_id":row["speaker_id"],
                            "archive_member":row["archive_member"],"wav_sha256":wave_hash,**dep})
        archive.writestr("manifest.csv",csv_bytes(rows))
        archive.writestr("WAV_CHECKSUMS.csv",csv_bytes(checked))
        archive.writestr("README_LICENSE.md",f"""# A046 LibriTTS {split} 数据交接

包含 {len(rows)} 段按冻结清单核对的 LibriTTS 英文朗读样本。清单中的 path 相对 ZIP 根目录。
WAV_CHECKSUMS.csv 分列整个 WAV 与 PCM 帧哈希。数据由 OpenSLR 发布，许可 CC BY 4.0。
录音及语料归属请追溯归档成员、说话人编号与 LibriTTS 数据说明。请保存归属和许可。
阶段二历史清单中的 pcm_sha256 实际是完整 WAV 哈希，真实帧哈希见本 ZIP 的 WAV_CHECKSUMS.csv。
面向课程组内训练与验证，避免把数据文件提交到课程 GitHub。

- https://www.openslr.org/60/
- https://creativecommons.org/licenses/by/4.0/
- Zen 等人，《LibriTTS: A Corpus Derived from LibriSpeech for Text-to-Speech》
  https://www.isca-archive.org/interspeech_2019/zen19_interspeech.html
""")
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Data archive failed CRC verification.")
        for row in checked:
            check_wav(archive.read(row["path"]),row)
    print(f"{output.name}: {len(rows)} verified WAVs and {len({r['speaker_id'] for r in checked})} speakers.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--split",choices=("train","val","test"),required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    package(args.manifest,args.split,args.out)
