# Deep Learning Practice Repository

This repository contains Jupyter notebooks and one Python script covering fundamental deep learning concepts, neural network architectures, training techniques, and practical classification and regression examples.

The examples progress from basic perceptrons and gradient descent to Keras/TensorFlow networks, convolutional neural networks, recurrent neural networks, and LSTMs.

## Topics covered

### Neural network fundamentals
- Perceptron demonstrations, loss functions, and the perceptron learning trick
- Backpropagation for classification and regression
- Batch versus stochastic gradient descent
- Feature scaling
- Vanishing gradients

### Regularization and training
- Dropout for classification and regression
- Early stopping

### Neural network architectures
- Fully connected (dense) neural networks
- LeNet-5
- Convolutional neural networks, including padding, strides, and pooling
- Recurrent neural networks
- Long short-term memory networks

### Example applications
- MNIST digit classification
- Cats versus dogs image classification
- Customer churn prediction
- Admission prediction
- Social network ad classification
- Placement prediction
- IMDB sentiment analysis

## Repository files

| File | Description |
| --- | --- |
| `perceptron_*.ipynb` | Perceptron concepts, demonstrations, loss, and training logic |
| `backpropagation_*.ipynb` | Backpropagation examples for regression and classification |
| `batch-vs-stochastic_gradient.ipynb` | Comparison of batch and stochastic gradient descent |
| `feature_scaling.ipynb` | Feature scaling techniques |
| `vanishing-gradient.ipynb` | Illustration of the vanishing-gradient problem |
| `dropout-*.ipynb` | Dropout examples for classification and regression |
| `early-stopping.ipynb` | Training with an early-stopping callback |
| `cnn-*.ipynb` | CNN padding, strides, and pooling examples |
| `lenet-5-architecture.ipynb` | Implementation of the LeNet-5 architecture |
| `rnn-architecture.ipynb` | Basic recurrent neural network architecture |
| `lstm.py` | TensorFlow/Keras LSTM sentiment classifier for the IMDB dataset |
| `mnist-classification.ipynb` | MNIST image classification |
| `cats_vs_dogs_classification.ipynb` | Cats versus dogs image classification |
| `admission-prediction.ipynb` | Admission prediction model |
| `customer_churn_prediction.ipynb` | Customer churn prediction model |
| `Social_Network_Ads.csv` | Data used in social network advertisement classification examples |
| `placement.csv` | Data used in placement prediction examples |

## Requirements

The notebooks use a combination of the following packages:

- Python 3
- Jupyter Notebook or JupyterLab
- TensorFlow and Keras
- NumPy
- pandas
- Matplotlib
- Seaborn
- scikit-learn
- mlxtend
- Kaggle or KaggleHub, for examples that download datasets

## Setup

Clone the repository and enter it:

```bash
git clone https://github.com/Agarwalsonali/Deep-Learning.git
cd Deep-Learning
```

Create and activate a virtual environment:

**Windows:**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS/Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

Install the commonly used dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install jupyter tensorflow numpy pandas matplotlib seaborn scikit-learn mlxtend kaggle kagglehub
```

Some notebooks are based on Kaggle notebooks and may require Kaggle API credentials or dataset paths to be configured in the Kaggle environment. Locally stored CSV files can be used directly.

## Running the notebooks

Start Jupyter from the repository directory:

```bash
jupyter notebook
```

Open an individual `.ipynb` file from the Jupyter interface and run the cells from top to bottom.

To run the standalone LSTM sentiment example:

```bash
python lstm.py
```

The script downloads the IMDB dataset through Keras, trains a recurrent neural network for five epochs, evaluates it on the test set, and prints a sentiment prediction.

## Notes

- Notebook outputs, random seeds, and installed library versions can affect reproduced accuracy.
- Some example datasets are downloaded automatically; others require a Kaggle account or a separately mounted input directory.
- GPU support is optional for small notebooks but can significantly speed up larger CNN, RNN, and LSTM experiments.
