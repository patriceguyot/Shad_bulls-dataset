# Shad_bulls-dataset

This repository is associated with the submission of the article *Annotated audio recordings of shad spawning bulls in French rivers* to [Bioacoustic Data](https://www.nature.com/collections/igddbigeec), a collection of [Scientific Data](https://www.nature.com/sdata/).
The code allows you to handle and visualize the associated data, and to train a model to automatically detect the bull events. It is organized in two parts:

1. [Visualisation and statistics](#1-visualisation-and-statistics) (folder `stats_visualisation/`): the code to build tables from the data, visualize them and produce some statistics on the number of bulls;
2. [Automatic detection](#2-automatic-detection) (folder `detection/`): the code to train a model (CRNN with a VGG16 backbone) and test it to automatically detect the bull events.

## 1. Visualisation and statistics

The code in `stats_visualisation/` allows you to visualize the data and to produce some statistics on the number of bulls.

### 1.1 Installation

```
pip install pandas numpy matplotlib seaborn "librosa>=0.10" jupyter
```

`openpyxl` is also needed (`pip install openpyxl`) only if you want to use the optional `recordings_summary.xlsx` file described below.

### 1.2 Build the tables

`data_scrapper.py` goes through the data and builds two tables, `recordings_data.csv` and `bulls_data.csv`. The data folder must be organized as `<provider>/<river>/<year>/`, each recording being made of a `.wav` file and a `.txt` annotation file (one bull per line: start time, end time and an optional comment, separated by tabs) with the same name `YYYY_MM_DD-HH_MM_SS`.

```
cd stats_visualisation
python data_scrapper.py /path/to/shad_bulls -o ../results
```

The tables are saved in the `results/` folder, where the notebook reads them. If the path to the data is not given, the default path written at the top of the script is used.

| `recordings_data.csv` | Description |
|---|---|
| `id` | Recording number |
| `provider`, `river`, `year` | Folders in which the recording is stored |
| `date`, `time`, `timestamp` | Date and start time of the recording (`time` is `unknown` if the file name contains an impossible time) |
| `file` | Name of the annotation file |
| `duration` | Duration of the recording in seconds, read from the `.wav` file (empty if there is no `.wav` file) |
| `site`, `recorder`, `latitude`, `longitude` | Only if a `recordings_summary.xlsx` file is at the root of the data folder: they are read from this file |

| `bulls_data.csv` | Description |
|---|---|
| `recording_id` | Number of the recording (`id` in `recordings_data.csv`) |
| `start time`, `end time`, `duration` | Position and duration of the bull in the recording (seconds) |
| `comment` | Comment of the annotator, if any |

Lines that cannot be read in an annotation file, and files with an invalid name, are reported in the terminal and skipped.

### 1.3 Visualize the data

Open `visualisation.ipynb` with Jupyter:

```
jupyter notebook stats_visualisation/visualisation.ipynb
```

The notebook plots:

- the number of recordings by provider;
- the distribution of the bull durations;
- the number of bulls per year;
- the mean number of bulls per recording by hour of the day;
- the recorded hours, the number of bulls and the number of bulls per hour, by year and provider.

The path to the `results/` folder can be changed with the `RESULTS_DIR` variable at the top of the notebook.

### 1.4 Results

The tables contain 92 recordings (343.2 hours of audio, recorded between 2009 and 2022) and 1,584 annotated bulls.

| Provider | Recordings | Hours | Bulls |
|---|---|---|---|
| CMCS | 16 | 70.6 | 647 |
| LOGRAMI | 17 | 84.5 | 133 |
| MIGADO | 12 | 25.9 | 477 |
| MRM | 47 | 162.3 | 327 |
| **Total** | **92** | **343.2** | **1,584** |

The recorded hours, the number of bulls and the number of bulls per recorded hour, by year and provider:

![Recorded hours, bulls and bulls per hour by year and provider](stats_visualisation/figures/year_provider_summary.png)

The bulls last 4.9 s on average (median 4.5 s, between 1.5 s and 21.0 s):

![Distribution of the bull durations](stats_visualisation/figures/bull_durations.png)

Most of the recordings start between 22:00 and 02:00 (79 out of 92). Mean number of bulls per recording, by starting hour (recordings without any bull count as 0):

![Mean number of bulls per recording by hour of the day](stats_visualisation/figures/bulls_by_hour.png)

All the figures are produced by the notebook (`recordings_per_provider` and `bulls_per_year` are also available in `stats_visualisation/figures/`).

## 2. Automatic detection

The notebook `detection/bull_detection_CRNN_VGG16_baseline.ipynb` is a complete example of how the dataset can be used to train and test a deep-learning detector of bull events. A copy of the notebook executed with `jupyter nbconvert`, with all its outputs, is given in `detection/bull_detection_CRNN_VGG16_baseline_nbconvert.ipynb`.

The notebook:

1. indexes the recordings and their annotations;
2. splits the recordings into train, validation and test subsets **by river**, so that the test score measures the ability of the model to generalize to rivers it has never seen;
3. cuts the recordings into 15 s segments (one segment every 5 s) labeled *bull* or *no bull*;
4. trains a convolutional-recurrent network (VGG16 convolutional layers pre-trained on ImageNet, followed by a bidirectional LSTM) on the mel-spectrograms of the segments, with a class-weighted loss and early stopping on the validation score;
5. repeats the whole experiment with 3 random seeds, reports the variability of the results, and keeps the model with the best validation score.

All the settings (segment duration and step, spectrogram parameters, rivers of the validation and test subsets, learning rate, number of epochs, seeds...) are defined in the configuration cell at the top of the notebook, and each step is explained in the notebook.

### 2.1 Installation

The notebook was tested with Python 3.10, PyTorch 2.5.1, torchaudio 2.5.1 and torchvision 0.20.1 (CUDA 12.1):

```
pip install torch==2.5.1 torchaudio==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install torchinfo pandas numpy matplotlib soundfile jupyter
```

A GPU is strongly recommended.

### 2.2 Usage

1. Set `DATA_ROOT` in the configuration cell to the folder containing the data.
2. Run the notebook. Each seed has its own cell, so a run can be repeated alone, and its results are written to disk as soon as it is finished.

The runs are long (between about 6 and 12 hours each on a single GPU in our experiments, with a 5 s step between segments; the running time is inversely proportional to this step). The notebook can also be executed without interface:

```
cd detection
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 bull_detection_CRNN_VGG16_baseline.ipynb
```

Everything written by the notebook goes in the `outputs/` folder, next to the notebook:

| Path | Content |
|---|---|
| `split_files.csv` | Recordings with their subset, duration and number of events |
| `runs/run_seed<N>.json` | Results of each run (best epoch, validation and test metrics) |
| `checkpoints/` | Weights of the best epoch of each run |
| `predictions_test/seed<N>/` | Test segments sorted in `True_positive`, `False_positive`, `False_negative` and `True_negative` (one file per recording, with `start<TAB>end` intervals in seconds) |
| `summary_<date>.csv` | Table of the runs |
| `models/` | Weights of the run with the best validation score, and a json file describing it |

The trained models are not included in this repository because of their size. They can be reproduced by running the notebook, and reloaded with:

```python
model = model_crnn(pretrained=False)
model.load_state_dict(torch.load("outputs/models/<file>.pth", map_location="cpu", weights_only=True))
model.eval()   # input: mel-spectrograms [B, 1, 128, 646]; output: logits [B, 2]; class 1 = bull
```

### 2.3 Results

Results of the three runs on the test subset (rivers never seen during training) and on the validation subset. The bull class is evaluated on 15 s segments; the *score* is the weighted harmonic mean of the precision and the recall (weights 0.2 and 0.8), used to select the best epoch and the best run.

| Seed | Best epoch | Validation score | Test recall | Test precision | Test F1 | Test score |
|---|---|---|---|---|---|---|
| 0 (selected) | 1 | 0.763 | 0.460 | 0.547 | 0.500 | 0.475 |
| 1 | 2 | 0.702 | 0.439 | 0.595 | 0.506 | 0.464 |
| 2 | 10 | 0.698 | 0.363 | 0.299 | 0.328 | 0.348 |
| **Mean ± std** | | 0.721 ± 0.036 | 0.421 ± 0.051 | 0.480 ± 0.159 | 0.444 ± 0.101 | 0.429 ± 0.070 |

The selected model is the run with the best validation score (seed 0); the test subset plays no role in this choice. The results vary noticeably from one seed to another, so they should be read as a baseline rather than as the best achievable performance. The complete outputs are in `detection/bull_detection_CRNN_VGG16_baseline_nbconvert.ipynb`.
