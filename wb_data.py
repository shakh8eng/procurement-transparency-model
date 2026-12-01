"""
Average number of bids in World Bank-funded tenders in Central Asia.

Data: Fazekas, Abdou, Kazmina and Regos (2022), Development Aid Contracts Database,
Mendeley Data, https://data.mendeley.com/datasets/5mb3j5953f/1
(the CSV file is not stored in this repository because it is about 400 MB).

The script keeps World Bank contract awards in Kazakhstan, Uzbekistan, Kyrgyzstan and Tajikistan
that report the number of bids and were awarded through competitive bidding
(international and national competitive bidding, international shopping, limited international bidding),
and computes the average number of bids, the median and the share of contracts with one bid.

Run:  python wb_data.py "path/to/Development Aid Contracts Database ... .csv"
"""

import sys
from math import exp
import pandas as pd

COUNTRIES = {"KZ": "Kazakhstan", "UZ": "Uzbekistan", "KG": "Kyrgyzstan", "TJ": "Tajikistan"}
COMPETITIVE = ["INTERNATIONAL_COMPETITIVE_BIDDING", "NATIONAL_COMPETITIVE_BIDDING",
               "INTERNATIONAL_SHOPPING", "LIMITED_INTERNATIONAL_BIDDING"]


def main(path):
    cols = ["dataset", "noticetype", "pr_country_iso", "procedure_type", "bids_count", "ca_signdate"]
    df = pd.read_csv(path, usecols=cols, low_memory=False)
    df = df[(df.dataset == "WB") & (df.noticetype == "CONTRACT_AWARD")
            & df.pr_country_iso.isin(COUNTRIES) & df.bids_count.notna()
            & df.procedure_type.isin(COMPETITIVE)].copy()
    df["sign_year"] = pd.to_datetime(df.ca_signdate, errors="coerce").dt.year

    print(f"{'country':<12} {'contracts':>9} {'years':>10} {'mean bids':>10} {'median':>7} {'one bid %':>10} {'model one bid %':>16}")
    for iso, name in COUNTRIES.items():
        s = df[df.pr_country_iso == iso].bids_count
        years = df[df.pr_country_iso == iso].sign_year
        lam = s.mean()
        model_single = 100 * lam * exp(-lam) / (1 - exp(-lam))
        print(f"{name:<12} {len(s):9d} {int(years.min()):>5}-{int(years.max())} {lam:10.2f} {s.median():7.1f} "
              f"{100 * (s == 1).mean():10.1f} {model_single:16.1f}")

    # calibration for Kazakhstan: national tenders 2021 (3.16 bidders per lot) vs World Bank-funded tenders
    n_N = 3.16
    n_D = df[df.pr_country_iso == "KZ"].bids_count.mean()
    theta = 1 - n_N * (n_N + 1) / (n_D * (n_D + 1))
    p = lambda n, c_L=60.0: c_L + 2 * (100 - c_L) / (n + 1)
    print(f"\nKazakhstan: n_N = {n_N}, n_D = {n_D:.2f}, theta = {theta:.3f}, "
          f"price {p(n_N):.2f} -> {p(n_D):.2f} (saving {100 * (p(n_N) - p(n_D)) / p(n_N):.1f}%)")
    theta_2024 = 1 - 4.2 * 5.2 / (n_D * (n_D + 1))
    print(f"Kazakhstan with national 2024 (4.2 bidders) instead: theta = {theta_2024:.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
