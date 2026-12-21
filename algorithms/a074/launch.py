"""Open the local demo or reuse this project's running service."""
from urllib.request import urlopen
import json
import subprocess
import sys
import webbrowser
from pathlib import Path

if __name__ == '__main__':
    home=Path(__file__).resolve().parent
    url='http://127.0.0.1:8076/'
    try:
        with urlopen(url+'info',timeout=2) as reply:
            info=json.load(reply)
        running=info.get('step')==20000 and info.get('samples')==500000
    except (OSError,ValueError,AttributeError):
        running=False
    if running:
        print(url)
        webbrowser.open(url)
    else:
        sys.exit(subprocess.call([sys.executable,'demo.py','runs/night_2000/best.pt',
                                  '--device','auto','--port','8076','--open'],cwd=home))
