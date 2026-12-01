# Transparency, Entry and Prices in Public Procurement

Simulation code for the paper "Transparency, Entry and Prices in Public Procurement: A Simulated Auction Model for Central Asia" (Shohrukh Tojidinov, ECON8001 Independent Research Paper, Marmara University).

## What the code does

- checks the model formulas with a Monte Carlo simulation of 200,000 random tenders for each number of bidders;
- computes the number of bidders and the expected price when transparency changes from 0 to 1;
- calibrates the model to the average number of bidders (currently Kazakhstan's national tenders, 2021 and 2024);
- draws Figure 1 of the paper;
- `random_entry.py` adds random entry (Poisson number of bidders), the shares of tenders with one bid or no bid, the split of the price, and draws Figure 2;
- `wb_data.py` computes the average number of bids in World Bank-funded tenders in Kazakhstan and Uzbekistan from the Development Aid Contracts Database (Fazekas et al. 2022, https://data.mendeley.com/datasets/5mb3j5953f/1). The data file (about 400 MB) is not stored here; download it and run `python wb_data.py "path/to/file.csv"`.

## How to run

```
pip install numpy matplotlib
python simulation.py
python random_entry.py
```

The scripts print the tables used in Section 5 and save `figure1.png`, `figure2.png` (and PDF versions) and `results_tau.csv`.
