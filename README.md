# time-series-forecasting
 Transformer Architecture and Time Series Forecasting Model Deployment.


# Summary
The project begins with the creation of a synthetic time series, built with sinusoidal waves and a bit of noise to simulate a real-world scenario. Next, the series is split into training and testing sets, normalized with MinMaxScaler, and rearranged into sliding windows, which transform the original sequence into input and target pairs. This data is converted to tensors and loaded into PyTorch DataLoaders, which facilitates batch training and efficient use of CPU or GPU.

The heart of the project is a Transformer for time series. It uses a linear layer to transform the input data into embeddings, sums a positional encoding based on sine and cosine to give the model a sense of order, and passes everything through multiple layers of TransformerEncoder with self-attention multihead.

Training is performed using the MSE loss function and the Adam optimizer, and model performance is evaluated with metrics such as MSE, RMSE, and MAE, as well as graphs comparing actual values ​​with predictions on the test set. Following this, the production phase begins, with an autoregressive forecast function that generates several steps ahead from an initial sequence. The predictions are denormalized and presented in a single graph showing the history, test performance, and predicted future range, creating a clear view of how the model would behave in a deployment scenario for time series forecasting.

> [!NOTE]
> I'm using Python 3.13.6


# Instructions
'''python3 -m venv .venv

source .venv/bin/activate

pip install -r requirements.txt'''

### Use Jupyter Notebook or VSCode to run

'deactivate'

> [!NOTE]
> Use the Transformer explainer to visualize what happens in each part of the Transformer architecture

https://poloclub.github.io/transformer-explainer/

![Transformer Explainer](/images/transformer%20explainer.png)

