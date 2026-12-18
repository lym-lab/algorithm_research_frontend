"""Windows desktop demo for local audio protection and recovery."""

from array import array
import json
from pathlib import Path
from tempfile import mkdtemp
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import winsound

from audio_privacy import MAX_PACKAGE, MAX_WAV, decode_wav, protect, read_limited, recover


DEMO = Path(__file__).resolve().parent / "demo"


class App:
    def __init__(self, root):
        self.root = root
        root.title("音频隐私保护与恢复")
        root.geometry("870x670")
        root.minsize(760, 640)
        root.option_add("*Font", ("Microsoft YaHei UI", 10))

        self.source, self.public, self.package = (tk.StringVar() for _ in range(3))
        self.start, self.end, self.password = (tk.StringVar() for _ in range(3))
        self.status = tk.StringVar(value="请选择 WAV，或载入自带的合成语音。")
        self.paths = {}
        self.waves = {}

        main = ttk.Frame(root, padding=20)
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=1)
        ttk.Label(main, text="音频隐私保护与恢复", font=("Microsoft YaHei UI", 21, "bold")).grid(sticky="w")
        ttk.Label(main, text="16 位 PCM WAV，单声道或双声道，最大 24 MiB").grid(sticky="w", pady=(3, 12))
        secrets = ttk.Frame(main)
        secrets.grid(sticky="ew", pady=(0, 8))
        ttk.Label(secrets, text="恢复口令（12–128 个字符）").pack(side="left")
        ttk.Entry(secrets, textvariable=self.password, show="•", width=28).pack(side="left", padx=8)

        protection = ttk.LabelFrame(main, text="保护", padding=10)
        protection.grid(sticky="ew", pady=(0, 8))
        protection.columnconfigure(1, weight=1)
        self.file_row(protection, 0, "原始音频", self.source, "*.wav")
        times = ttk.Frame(protection)
        times.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(5, 0))
        for title, variable in (("开始（秒）", self.start), ("结束（秒）", self.end)):
            ttk.Label(times, text=title).pack(side="left")
            ttk.Entry(times, textvariable=variable, width=9).pack(side="left", padx=(4, 12))
        ttk.Button(times, text="载入示例", command=self.load_demo).pack(side="left")
        ttk.Button(times, text="生成保护音频和恢复包", command=self.run_protect).pack(side="right")

        restoration = ttk.LabelFrame(main, text="恢复", padding=10)
        restoration.grid(sticky="ew", pady=(0, 8))
        restoration.columnconfigure(1, weight=1)
        self.file_row(restoration, 0, "保护音频", self.public, "*.wav")
        self.file_row(restoration, 1, "恢复包", self.package, "*.apw")
        ttk.Button(restoration, text="恢复原始音频", command=self.run_recover).grid(row=2, column=2, sticky="e", pady=(4, 0))

        comparison = ttk.LabelFrame(main, text="波形与试听", padding=8)
        comparison.grid(sticky="ew")
        comparison.columnconfigure(1, weight=1)
        for index, name in enumerate(("原始", "保护", "恢复")):
            ttk.Label(comparison, text=name).grid(row=index, column=0, padx=(0, 8))
            canvas = tk.Canvas(comparison, height=28, background="#172138", highlightthickness=0)
            canvas.grid(row=index, column=1, sticky="ew", pady=2)
            canvas.bind("<Configure>", lambda event, label=name: self.draw(label))
            self.waves[name] = (canvas, None)
            ttk.Button(comparison, text="播放", command=lambda label=name: self.play(label)).grid(row=index, column=2, padx=8)
        ttk.Button(comparison, text="停止", command=lambda: winsound.PlaySound(None, 0)).grid(row=3, column=2)
        ttk.Label(main, textvariable=self.status, wraplength=715).grid(sticky="w", pady=(8, 0))

    def file_row(self, parent, row, label, value, pattern):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w")
        ttk.Entry(parent, textvariable=value).grid(row=row, column=1, sticky="ew", padx=8, pady=3)

        def choose():
            path = filedialog.askopenfilename(filetypes=[(pattern, pattern)])
            if path:
                value.set(path)

        ttk.Button(parent, text="选择文件", command=choose).grid(row=row, column=2)

    def draw(self, label):
        canvas, audio = self.waves[label]
        canvas.delete("all")
        width, center = canvas.winfo_width(), 14
        canvas.create_line(0, center, width, center, fill="#41516e")
        if audio is None or width < 10:
            return
        samples = array("h", audio.pcm)
        stride = max(1, (len(samples) + width - 1) // width)
        for x, offset in enumerate(range(0, len(samples), stride)):
            chunk = samples[offset:offset + stride]
            canvas.create_line(x, center - max(chunk) / 2700, x, center - min(chunk) / 2700, fill="#7ee0c6")

    def display(self, label, path, data):
        self.paths[label] = path
        self.waves[label] = self.waves[label][0], decode_wav(data)
        self.draw(label)

    def play(self, label):
        try:
            if label not in self.paths:
                self.status.set(f"请先载入或生成{label}音频。")
                return
            winsound.PlaySound(str(self.paths[label]), winsound.SND_FILENAME | winsound.SND_ASYNC)
        except RuntimeError as exc:
            messagebox.showerror("无法播放", str(exc), parent=self.root)

    def load_demo(self):
        path = DEMO / "sample.wav"
        settings = json.loads((DEMO / "sample.json").read_text(encoding="utf-8"))
        self.source.set(str(path))
        self.start.set(settings["start"])
        self.end.set(settings["end"])
        self.display("原始", path, read_limited(path, MAX_WAV))
        self.status.set("已载入合成语音和演示区间。输入一个口令后可生成保护音频。")

    def run_protect(self):
        try:
            path = Path(self.source.get())
            original = read_limited(path, MAX_WAV)
            public, package = protect(original, self.start.get().strip(), self.end.get().strip(), self.password.get())
            folder = filedialog.askdirectory(title="选择输出所在文件夹")
            if not folder:
                return
            output = Path(mkdtemp(prefix="protected-", dir=folder))
            public_path, package_path = output / "protected.wav", output / "recovery.apw"
            try:
                public_path.write_bytes(public)
                package_path.write_bytes(package)
            except OSError:
                public_path.unlink(missing_ok=True)
                package_path.unlink(missing_ok=True)
                output.rmdir()
                raise
            self.public.set(str(public_path))
            self.package.set(str(package_path))
            self.display("原始", path, original)
            self.display("保护", public_path, public)
            self.paths.pop("恢复", None)
            self.waves["恢复"] = self.waves["恢复"][0], None
            self.draw("恢复")
            self.status.set(f"已保存保护音频和恢复包。恢复包和口令请单独保管。\n{output}")
        except (ValueError, OSError) as exc:
            messagebox.showerror("保护失败", str(exc), parent=self.root)

    def run_recover(self):
        try:
            public_path = Path(self.public.get())
            public = read_limited(public_path, MAX_WAV)
            package = read_limited(self.package.get(), MAX_PACKAGE)
            original = recover(public, package, self.password.get())
            folder = filedialog.askdirectory(title="选择恢复文件所在文件夹")
            if not folder:
                return
            output_dir = Path(mkdtemp(prefix="recovered-", dir=folder))
            output = output_dir / "recovered.wav"
            try:
                output.write_bytes(original)
            except OSError:
                output.unlink(missing_ok=True)
                output_dir.rmdir()
                raise
            if self.waves["原始"][1] != decode_wav(original):
                self.paths.pop("原始", None)
                self.waves["原始"] = self.waves["原始"][0], None
                self.draw("原始")
            self.display("保护", public_path, public)
            self.display("恢复", output, original)
            self.status.set(f"已通过认证并恢复原始 WAV。\n{output}")
        except (ValueError, OSError) as exc:
            messagebox.showerror("恢复失败", str(exc), parent=self.root)


if __name__ == "__main__":
    window = tk.Tk()
    App(window)
    window.mainloop()
