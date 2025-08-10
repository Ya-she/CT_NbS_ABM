# Cape Town NbS ABM

Agent-based model (Mesa) simulating how Nature-based Solutions (NbS) affect rents, vacancies, and displacement in Cape Town wards.  
The model outputs CSV results and visualisations.

## Project Structure
```
.
├── data/                  # Input CSVs and shapefiles
│   ├── grid_capetown.csv
│   ├── ctdata.csv
│   └── electoral wards for cpt.*   # Shapefile set
├── nbs_basemodel.py       # Core Mesa ABM model
├── data_processing.py     # Data prep for Cape Town grid and CT data
├── run_model.py           # Runs the simulation, saves results
├── Visualisations.py      # Generates plots and maps from results
```
