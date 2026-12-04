# Ergodicity-informed adaptive sensing

Code and data for the paper:

> Mayar Ariss, Oluwatobi Oyinlola, Simone Mora, Paolo Santi and Carlo Ratti.
> **Ergodicity-Informed Adaptive Sensing for Energy-Constrained Urban IoT Networks.**
> *IEEE Internet of Things Journal* 12(24), 54804–54815 (2025).
> [doi:10.1109/JIOT.2025.3621047](https://doi.org/10.1109/JIOT.2025.3621047)

Solar-powered environmental sensors mounted on taxis in Stockholm sample the streets they drive through, but busy streets are oversampled and batteries run down. The paper shows that switching sensors off according to their recent sampling history redistributes measurements toward undersampled areas and saves energy, and proves, through the random waypoint model, that temporally aggregated sensor data converge to a stable spatial distribution set by long-term mobility patterns.

The version used for the paper is tagged [`v1.0`](https://github.com/mayar-ariss/ergodic_sensing/releases/tag/v1.0).

## Contents

| Path | What it is |
| --- | --- |
| `CODE/IPYNB/final.ipynb` | The analysis in the paper: data cleaning, spatiotemporal binning and stationary periods, the cumulative-time threshold, the 40 m grid, state-of-charge depletion under sensor-off strategies, and baseline versus adaptive coverage statistics and maps. |
| `CODE/IPYNB/initial.ipynb` | The exploratory version, with further analyses: battery depletion, XGBoost state-of-charge forecasting, Markov transition modelling and Q-learning for mobility prediction. |
| `CODE/MATLAB/` | Simulations of the convergence of empirical means to the theoretical value under uniform sampling (`ergodicity.m`) and under a random-waypoint-like density (`nonuniform.m`). |
| `CODE/PYTHON/` | A Viterbi-based sensor scheduler compared with EGO (`Holistic_Optimization_vs_EGO.py`, with its modules and the `SmarterTimeTimeslots` data it reads); `converted_script.ipynb` runs it. |
| `DATA/` | Sensor records (`2022_vitals.xlsx`: one sheet per device, with position, battery state of charge and readings) and the intermediate results the notebooks write: cleaned records, transition matrices, post-depletion validation and state of charge with energy savings. |
| `Dockerfile` | The environment: the RAPIDS GPU image with the Python packages the notebooks use. |

## Running it

The notebooks use RAPIDS (cuDF, cuML, cuSpatial) and need an NVIDIA GPU. From the repository root:

```bash
docker build -t sensing-whale .
docker run -it --gpus all --shm-size=1g --ulimit memlock=-1 --ulimit stack=67108864 \
  -v "$(pwd)/DATA:/workspace/data" -p 127.0.0.1:8888:8888 sensing-whale
```

Then open the URL with the token that Jupyter prints. The notebooks read the data from `/workspace/data/`. Outside Docker, install the RAPIDS libraries for your CUDA version and `pip install -r requirements.txt`.

The MATLAB scripts run on their own.

## Citation

If you use this code or data, please cite the paper above. GitHub's **Cite this repository** button gives the reference in APA and BibTeX.

## Licence

MIT, © 2025 Mayar Ariss. See [LICENSE](LICENSE).
