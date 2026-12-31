"""Verify the supplementary package and reconstruct A's train/validation exports."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from n038b.a48_data import prepare

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.parse_args()
    report = prepare()
    print({k:v for k,v in report.items() if k not in ('inputs','bundle')})
