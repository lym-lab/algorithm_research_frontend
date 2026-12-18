"""Lossless single-file alternative to PCM low-bit overwriting for spoken_alias."""
from io import BytesIO
import av
from audio_carrier import CHUNK_HEADER, as_riff
from audio_privacy import MAX_WAV, decode_wav
from spoken_alias import MAGIC, MAX_CARRIER, restore, unpack

APP=b"IOA1"

def _blocks(blob):
    if len(blob)>MAX_CARRIER or blob[:4]!=b"fLaC":
        raise ValueError("Expected native FLAC")
    pos=4
    while True:
        if pos+4>len(blob):
            raise ValueError("Truncated metadata")
        kind=blob[pos]
        size=int.from_bytes(blob[pos+1:pos+4],"big")
        end=pos+4+size
        if end>=len(blob):
            raise ValueError("Incomplete FLAC")
        yield kind&127,blob[pos+4:end]
        pos=end
        if kind&128:
            return pos

def _block(kind,data,last=False):
    if len(data)>=1<<24:
        raise ValueError("FLAC metadata block too large")
    return bytes([kind|(128 if last else 0)])+len(data).to_bytes(3,"big")+data

def pack(carrier):
    public,patch=unpack(carrier)
    audio=decode_wav(public)
    if audio.rate!=16000 or audio.channels!=1:
        raise ValueError("Only 16 kHz mono")
    buf=BytesIO()
    with av.open(BytesIO(public)) as src, av.open(buf,"w",format="flac") as dst:
        stream=dst.add_stream("flac",rate=16000)
        stream.layout="mono"
        for frame in src.decode(audio=0):
            for pkt in stream.encode(frame):
                dst.mux(pkt)
        for pkt in stream.encode(None):
            dst.mux(pkt)
    blob=buf.getvalue()
    blocks=list(_blocks(blob))
    offset=4+sum(4+len(data) for _,data in blocks)
    if blocks[0][0]!=0 or len(blocks[0][1])!=34:
        raise ValueError("Missing STREAMINFO")
    # Discard encoder padding. Retain STREAMINFO and authenticated application data.
    result=b"fLaC"+_block(0,blocks[0][1])+_block(2,APP+patch,True)+blob[offset:]
    if len(result)>MAX_CARRIER:
        raise ValueError("Oversized carrier")
    return result

def playable(blob):
    from spoken_alias import _pcm16
    import numpy as np
    frames=[]
    size=44
    with av.open(BytesIO(blob),format="flac") as src:
        for frame in src.decode(audio=0):
            if frame.sample_rate!=16000 or len(frame.layout.channels)!=1 or frame.format.name!="s16":
                raise ValueError("Unexpected FLAC audio")
            size+=2*frame.samples
            if size>MAX_WAV:
                raise ValueError("Oversized PCM")
            frames.append(frame.to_ndarray().ravel())
    if not frames:
        raise ValueError("Empty audio")
    return _pcm16(16000,np.concatenate(frames))

def recover(blob,password):
    chunks=[data[4:] for k,data in _blocks(blob) if k==2 and data.startswith(APP)]
    if len(chunks)!=1:
        raise ValueError("Missing or duplicate recovery record")
    patch=chunks[0]
    wav=playable(blob)
    return restore(as_riff(wav[8:]+CHUNK_HEADER.pack(MAGIC,len(patch))+patch+bytes(len(patch)%2)),password)

if __name__=="__main__":
    import argparse,getpass
    from pathlib import Path
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["pack","recover"])
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    with args.source.open("rb") as stream:
        data=stream.read(MAX_CARRIER+1)
    value=pack(data) if args.mode=="pack" else recover(data,getpass.getpass())
    with args.output.open("xb") as f:
        f.write(value)
