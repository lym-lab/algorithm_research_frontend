import zlib
import struct
import numpy as np

def text_bits(text, nbits=4096):
    data=text.encode("utf-8")
    packet=b"AW01"+struct.pack(">HI",len(data),zlib.crc32(data))+data
    bits=np.unpackbits(np.frombuffer(packet,dtype=np.uint8))
    if len(bits)>nbits: raise ValueError(f"Text needs {len(bits)} bits; available {nbits}")
    return np.pad(bits,(0,nbits-len(bits)))

def bits_text(bits):
    data=np.packbits(np.asarray(bits,dtype=np.uint8)).tobytes()
    if len(data)<10 or data[:4]!=b"AW01":
        return {"valid":False,"reason":"No valid AW01 frame (not a watermark existence test)"}
    size,crc=struct.unpack(">HI",data[4:10]);content=data[10:10+size]
    if len(content)!=size or zlib.crc32(content)!=crc:
        return {"valid":False,"reason":"CRC mismatch: payload damaged or wrong configuration"}
    try: return {"valid":True,"text":content.decode("utf-8")}
    except UnicodeDecodeError: return {"valid":False,"reason":"Invalid UTF-8"}

def logo_bits():
    # Original procedural binary test logo, deliberately not copied from the paper.
    a=np.zeros((64,64),dtype=np.uint8)
    a[4:60,4:7]=1;a[4:60,57:60]=1;a[4:7,4:60]=1;a[57:60,4:60]=1
    for i in range(12,52):
        j=12+int(38*(0.5+0.4*np.sin(i/5)))
        a[i,max(8,j-2):min(56,j+2)]=1
    a[25:39,29:35]=1
    return a.ravel()
