"""Command-line interface for the N047 experiment."""

import argparse
import json
from pathlib import Path

from .watermark import configured_key, detect, protect


def main():
    parser = argparse.ArgumentParser(prog='python -m n047')
    actions = parser.add_subparsers(dest='action', required=True)
    write = actions.add_parser('protect')
    write.add_argument('input', type=Path)
    write.add_argument('output', type=Path)
    verify = actions.add_parser('detect')
    verify.add_argument('input', type=Path)
    args = parser.parse_args()
    try:
        key = configured_key()
        source = args.input.read_bytes()
        if args.action == 'protect':
            output, result = protect(source, key)
            with args.output.open('xb') as handle:
                handle.write(output)
        else:
            result = detect(source, key)
    except (ValueError, OSError) as error:
        parser.exit(2, f'{error}\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
