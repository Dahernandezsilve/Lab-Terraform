import argparse
import seaborn as sns
import pandas as pd
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="/data/titanic.csv")
    args = parser.parse_args()

    df = sns.load_dataset("titanic")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"[extractor] CSV guardado en: {out}")

if __name__ == "__main__":
    main()
