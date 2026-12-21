import io
from pathlib import Path
import tarfile
import tempfile
import unittest
from uniap.resources import extract


class ResourceTests(unittest.TestCase):
    def test_archive_path_and_symlink_escape_are_rejected(self):
        for kind in ("parent", "symlink"):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "archive.tar.gz"
                with tarfile.open(str(path), "w:gz") as handle:
                    info = tarfile.TarInfo("../escape" if kind == "parent" else "link")
                    if kind == "symlink":
                        info.type, info.linkname = tarfile.SYMTYPE, "/etc/passwd"
                        handle.addfile(info)
                    else:
                        info.size = 1
                        handle.addfile(info, io.BytesIO(b"x"))
                with self.assertRaisesRegex(ValueError, "unsafe"):
                    extract(path, Path(directory) / "extracted")


if __name__ == "__main__":
    unittest.main()
