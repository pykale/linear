"""
Multi-source domain adaptation on Office-Caltech10 with features from pretrained networks

Reference:
[1] Gong, B., Shi, Y., Sha, F. and Grauman, K. (2012). Geodesic flow kernel for unsupervised domain adaptation. In CVPR, 2066-2073. https://doi.org/10.1109/CVPR.2012.6247911
"""

import argparse
import os

import pandas as pd
from config import get_cfg_defaults
from evaluation import evaluate, summarize


def arg_parse():
    parser = argparse.ArgumentParser(description="Multi-source Domain Adaptation on Office-Caltech10")
    parser.add_argument("--cfg", required=True, help="path to config file", type=str)
    args = parser.parse_args()
    return args


def main():
    args = arg_parse()

    # ---- Set up configs ----
    cfg = get_cfg_defaults()
    cfg.merge_from_file(args.cfg)
    cfg.freeze()
    print(cfg)

    os.makedirs(cfg.OUTPUT.OUT_DIR, exist_ok=True)
    result_file = os.path.join(cfg.OUTPUT.OUT_DIR, "results.csv")

    # ---- Adapt the other three domains to each target, saving after each one ----
    results = []
    for target in cfg.DATASET.TARGETS:
        results += evaluate(target, cfg)
        pd.DataFrame(results).to_csv(result_file, index=False)

    # ---- Summary ----
    print(summarize(pd.DataFrame(results)).to_string(float_format="{:.3f}".format))
    print(f"Results saved to {result_file}")


if __name__ == "__main__":
    main()
