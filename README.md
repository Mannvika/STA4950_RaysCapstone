# STA4950 Capstone Project Repo

By: Manav Sanghvi & Miles Bryan

Repo containing EDA, model development code, and figure plots for our presentation and paper.

Project Description:  
  
Analyzing the park-to-park effect on whiff rate to see if we can rank pitchers by removing the effects of the parks they play in and how they'd improve if they played as a Ray.  

## Data

Download the data and store it from the repo root:

- Pitch data: `data/pitches_[year].csv` (`pitches_23.csv`, `pitches_24.csv`, `pitches_25.csv`)
- MLB venue data: download our venue dataset from [here](https://drive.google.com/file/d/1k6t3cEjW-P9mOWzx4ZDb11TcjrdIOA7N/view?usp=drive_link) and save it as `data/mlb_venues_2023_2025.csv`

Install packages with `pip install -r requirements.txt`.

## Notebook run order

Every notebook loads the data itself with `%run ../utils/data_pipeline.ipynb`, so you never need to run `utils/data_pipeline.ipynb` on its own. 

Notebooks at the same level can run in any order. 

An indented notebook needs the one above it to run first. Tables are written to `outputs/` and figures to `figures/`.

```
Only need the data:
├── eda/pitch_characteristics_to_venue_characteristics.ipynb
├── eda/pitch_characteristics_to_whiff_per_venue.ipynb
├── eda/pitch_types_to_whiff_per_venue.ipynb
├── eda/venue_characteristics_to_whiff_rate.ipynb
├── models/baseline_whiff_model.ipynb
├── paper_and_presentation/descriptive_statistics.ipynb
├── paper_and_presentation/presentation_figures.ipynb
└── models/venue_glm_model.ipynb
    └── models/venue_xgb_model.ipynb
        └── models/park_adjustments.ipynb
            └── models/indirect_effect.ipynb
                └── models/park_adjusted_leaderboard.ipynb
                    ├── paper_and_presentation/paper_figures.ipynb
                    └── paper_and_presentation/rankings_for_slides.ipynb
```
