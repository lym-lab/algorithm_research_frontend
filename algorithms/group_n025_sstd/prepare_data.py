
from pathlib import Path
from skimage import data
from PIL import Image

root = Path(__file__).resolve().parent

audio_dir = root / "data" / "audio"
watermark_dir = root / "data" / "watermarks"

audio_dir.mkdir(parents=True, exist_ok=True)
watermark_dir.mkdir(parents=True, exist_ok=True)

image = Image.fromarray(data.camera()).convert("L")

for size in [64, 128, 256]:
    resized = image.resize((size, size))
    path = watermark_dir / f"cameraman_{size}.png"
    resized.save(path)
    print(f"生成成功：{path}")

print("实验水印图片准备完成！")
