"""
@author: mikhail.galkin
"""

# %% Setup the Tensorflow ------------------------------------------------------ +
import tensorflow as tf

print("tensorflow ver.:", tf.__version__)
print("keras ver.:", tf.keras.__version__)
gpus = tf.config.list_physical_devices("GPU")
if gpus:
    try:
        # Currently, memory growth needs to be the same across GPUs
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        logical_gpus = tf.config.list_logical_devices("GPU")
        cuda = tf.test.is_built_with_cuda()
        gpu_support = tf.test.is_built_with_gpu_support()
        print(f"\tPhysical GPUs: {len(gpus)}\n\tLogical GPUs: {len(logical_gpus)}")
        print(f"\tIs built with GPU support: {gpu_support}")
        print(f"\tIs built with CUDA: {cuda}")
    except RuntimeError as e:
        # Memory growth must be set before GPUs have been initialized
        print(e)


# %% Setup ---------------------------------------------------------------------
import sys
import json
import inspect
import datetime
import math
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import probplot
from pathlib import Path

# from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from sklearn import metrics
from IPython.display import display
from pprint import pprint

pd.set_option("display.float_format", lambda x: "%.5f" % x)


# %% Setup project's stuff -----------------------------------------------------
sys.path.extend([".", "./.", "././.", "..", "../..", "../../..", "src"])
PROJECT_ROOT_DIR_NAME = "mg-hw-ventureslab"

try:
    id = list(Path.cwd().parts).index(PROJECT_ROOT_DIR_NAME)
    PROJECT_DIR_PATH = Path(*Path.cwd().parts[: id + 1])
except ValueError:
    print(f"Project folder '{PROJECT_ROOT_DIR_NAME}' could not found in the path. See 'config.py'.")

print(f"\nRoot project folder path is: {PROJECT_DIR_PATH}")

PROJECT_DATA_DIR_PATH = PROJECT_DIR_PATH / "data"
PROJECT_REPORTS_DIR_PATH = PROJECT_DIR_PATH / "reports"
PROJECT_MODELS_DIR_PATH = PROJECT_DIR_PATH / "models"
PROJECT_TRACKING_DIR_PATH = PROJECT_DIR_PATH / "tracks"


# %% ----------------------------------------------------------------------------
# * -------------         C U S T O M    F U N C T I O N S         --------------
# * -----------------------------------------------------------------------------
# Define function to pad lacking number of tsteps with zeros
def _pad_df_tsteps_with_zero(df, max_steps):
    print(f"\nGet the DF with total {len(df)} rows to pad players tsteps up to {max_steps}.")
    df = df.sort_values(["user_id", "month"], ascending=True)
    max_steps = max_steps

    # Function to pad packages' groups with zeros
    def pad_with_zeros(group):
        num_rows_to_pad = max_steps - len(group)
        if num_rows_to_pad > 0:
            group_zero = pd.DataFrame(0, index=range(num_rows_to_pad), columns=group.columns)
            group_padded = pd.concat([group, group_zero], axis=0, ignore_index=True)
            return group_padded
        else:
            return group

    # Apply the padding function to each package group in df
    df_padded = (
        df.groupby("user_id").apply(pad_with_zeros, include_groups=False).reset_index(level=0)
    )
    df_padded["deposit_sum"] = df_padded.groupby("user_id")["deposit_sum"].transform("max")

    # For future resolving ValueError: Failed to convert a NumPy array to a Tensor
    object_cols = df_padded.select_dtypes(include=["object"]).columns.to_list()
    for col in object_cols:
        df_padded[col] = df_padded[col].replace(0, "[unk]")
    print(f"\tReturn the DF with total {len(df_padded)} rows.")
    print(f"\tfor {df_padded['user_id'].nunique()} unique players.")
    df_padded = df_padded.reset_index(drop=True)
    return df_padded


def _df_to_ds_for_lstm(df, X_cols, Y_cols, timesteps, batch_size=None):
    X_cols = X_COLS
    Y_cols = Y_COLS
    timesteps = N_TIMESTEPS
    batch_size = 32

    """
    Converts a Pandas DataFrame with features and timesteps on axis=0
    to a TensorFlow Dataset.

    DF example:                          Timesteps ↓
    ------------------------------------------------------------------
    | package_id        current_city    current_datetime   is_delayed
    | 300000544729618   fedex city      2023-07-05 22:58    0
    | 300000544729618	fedex smartpost	2023-07-06 00:58    1
    | 300000544733830	olathe	        2023-07-01 03:12    0
    | 300000544733830	olathe	        2023-07-01 07:04    0
    ------------------------------------------------------------------

    Args:
        df (Pandas DataFrame): The pandas DataFrame containing time-series data.
        timesteps (int): The number of timesteps for each sequence along with axis=0.
        batch_size (int, optional): Optional static batch size.
            Defaults is None.

    Returns:
        Dataset: A `tf.data.Dataset` where each feature has shape (batch_size, timesteps).

    """

    # Reset index & sort DataFrame by index (assuming index is along with time)
    df = df.reset_index(drop=True).sort_index()

    # Create a dict to store sequences of timesteps
    X_timesteps = {}
    # Create X_timesteps and targets
    for x_col in X_cols:
        # print(f"feature: {x_col} \t is converting to tf.data.Dataset for LSTM ...")
        x_col_observations = []
        for i in range(0, len(df), timesteps):
            x_col_observations.append(df.loc[i : i + timesteps - 1, x_col].values)
        X_timesteps[x_col] = np.array(x_col_observations)
    ds_X = tf.data.Dataset.from_tensor_slices(X_timesteps)

    # Create a tuple to store sequences of timesteps
    if Y_cols is not None:
        labels = []
        for y_col in Y_cols:
            y_col_labels = []
            for i in range(timesteps - 1, len(df), timesteps):
                y_col_labels.append(df.loc[i, y_col])
            labels.append(np.array(y_col_labels))
        # Create TensorFlow Dataset
        ds_Y = tf.data.Dataset.from_tensor_slices(tuple(labels))
        ds = tf.data.Dataset.zip((ds_X, ds_Y))
    else:
        ds = ds_X
        labels = None

    if batch_size is not None:
        ds = ds.batch(batch_size)

    return ds, labels


#! -----------------------------------------------------------------------------
#! -------------  F E A T U R E    S P A C E     E N C O D I N G  --------------
#! -----------------------------------------------------------------------------
""" Function for demonstrate several types of feature column -------------------
    TensorFlow provides many types of feature columns.
    In this section, we will create several types of feature columns,
    and demonstrate how they transform a column from the dataframe.
    We will use this batch to demonstrate several types of feature columns
        example_batch = next(iter(ds_val))[0]
    A utility method to create a feature column
    and to transform a batch of data
    def demo(feature_column):
        feature_layer = keras.layers.DenseFeatures(feature_column)
        print(feature_layer(example_batch).numpy())
"""


def numeric_to_normalized(feature_name, dataset, **kwargs):
    """Int\Float values to be preprocessed via featurewise standardization.
    A preprocessing which normalizes continuous features.
    https://keras.io/api/layers/preprocessing_layers/numerical/normalization/
    # * Can be used for TimeSeries data. See func df_to_ds_for_lstm()

    Args:
        feature_name (str): A numeric feature name to be normalized.
        dataset (tf.data.Dataset): TF Dataset gotten from Pandas DF with this feature.
        kwargs (optional):
            Related to Normalization layer:
                axis (int); -1, by default.
                mean (float): None, The mean value(s) to use during normalization.
                variance (float): None, The variance value(s) to use during normalization.
            Related to custom params:
                ts_timesteps (int, optional): The number of timesteps for each sequence along with axis=0.
    Returns:
        Keras Input object with normalized feature.
    """
    print(f"\tNumeric: Start to Normalize ...")

    try:
        ts_timesteps = kwargs.pop("ts_timesteps")
        if ts_timesteps is not None:
            print(f"\tTime Series: Timesteps = {ts_timesteps} ...")
            input = tf.keras.layers.Input(
                shape=(
                    ts_timesteps,
                    1,
                ),
                name=feature_name,
            )
        else:
            input = tf.keras.layers.Input(shape=(1,), name=feature_name)
    except:
        input = tf.keras.layers.Input(shape=(1,), name=feature_name)

    # Prepare a Dataset that only yields our feature
    feature_ds = dataset.map(lambda x, _: x[feature_name])
    feature_ds = feature_ds.map(lambda x: tf.expand_dims(x, -1))

    # Create a Normalization layer for our feature
    normalizer = tf.keras.layers.Normalization(
        name=f"norm-{feature_name}",
        **kwargs,
    )

    print(f"\tLearn statistics for the < {feature_name} > ...")
    normalizer.adapt(feature_ds)
    print(f"\tNormalize the input feature ...")
    encoded_feature = normalizer(input)

    #! It is possible to not use the Normalization:
    # encoded_feature = input
    print(f"\tDone: < {feature_name} >.")
    return input, encoded_feature


def categorical_to_encoded(feature_name, dataset, **kwargs):
    """Prepare Keras Input & and encoded categorical features, both for string and integer types.
    https://keras.io/api/layers/preprocessing_layers/categorical/string_lookup/#stringlookup-class
    https://keras.io/api/layers/preprocessing_layers/categorical/integer_lookup/#integerlookup-class

    Args:
        feature_name (str): A categorical feature name to be encoded.
        dataset (tf.data.Dataset): TF Dataset gotten from Pandas DF with this feature.
        **kwargs (optional):
            Related to Lookup layer:
                "max_tokens": None, Maximum size of the vocabulary for this layer.
                "num_oov_indices": 1, The number of out-of-vocabulary tokens to use.
                "mask_token": None, An integer token that represents masked inputs.
                "oov_token": -1 or "[OOV]", The token to return for OOV indices.
                "vocabulary" (optional): None, Either an array of integers or a string path to a text file.
                "output_mode": "one_hot", Specification for the output of the layer:
                    ["int", "one_hot", "multi_hot", "count", "tf_idf"].
            Related to custom params:
                "is_string" (bool): False for Integer and True for String type.
                ts_timesteps (int, optional): The number of timesteps for each sequence along with axis=0.
    Returns:
        Keras Input object with encoded feature.
    """
    # Get params related to Lookup layer:
    mode = kwargs["output_mode"]
    vocabulary = kwargs["vocabulary"]

    # Get custom params
    ts_timesteps = None

    # Define a Lookup layer class and a dtype class of feature
    is_string = kwargs.pop("is_string")
    if is_string:
        lookup_class = tf.keras.layers.StringLookup
        dtype_class = "string"
    else:
        lookup_class = tf.keras.layers.IntegerLookup
        dtype_class = "int64"
    print(f"\tCategorical {dtype_class.upper()}: Encoding to '{mode.upper()}' ...")

    # Define an Input shape for the feature depends on timeseries nature
    try:
        ts_timesteps = kwargs.pop("ts_timesteps")
        if ts_timesteps is not None:
            print(f"\tTime Series: Timesteps = {ts_timesteps} ...")
            input = tf.keras.layers.Input(
                shape=(
                    ts_timesteps,
                    1,
                ),
                name=feature_name,
                dtype=dtype_class,
            )
        else:
            input = tf.keras.layers.Input(shape=(1,), name=feature_name, dtype=dtype_class)
    except:
        input = tf.keras.layers.Input(shape=(1,), name=feature_name, dtype=dtype_class)

    # Prepare a Dataset that only yields our feature
    feature_ds = dataset.map(lambda x, _: x[feature_name])
    feature_ds = feature_ds.map(lambda x: tf.expand_dims(x, -1))

    # Create a Lookup layer for our feature
    lookup = lookup_class(
        name=f"{mode}-{feature_name}",
        **kwargs,
    )

    if vocabulary is None:
        print(f"\tLearn a vocabulary for the < {feature_name} > ...")
        lookup.adapt(feature_ds)
    vocab_size = lookup.vocabulary_size()
    print(f"\tGot the vocabulary with size # {vocab_size} ...")
    print(f"\tTurn the categorical input into integer indices ...")

    if ts_timesteps is not None:
        encoded_feature = tf.keras.layers.TimeDistributed(
            lookup,
            name=f"time-{feature_name}",
        )(input)
    else:
        encoded_feature = lookup(input)

    print(f"\tDone: < {feature_name} >.")
    return input, encoded_feature


def categorical_to_encoded_or_embedded(feature_name, dataset, **kwargs):
    """Prepare Keras Input & and embedded categorical features, both for string and integer types.
    https://keras.io/api/layers/core_layers/embedding/
    https://keras.io/api/layers/preprocessing_layers/categorical/string_lookup/#stringlookup-class
    https://keras.io/api/layers/preprocessing_layers/categorical/integer_lookup/#integerlookup-class

    Args:
        feature_name (str): A categorical feature name to be encoded.
        dataset (tf.data.Dataset): TF Dataset gotten from Pandas DF with this feature.
        **kwargs (optional):
            Related to Lookup layer:
                "max_tokens": None, Maximum size of the vocabulary for this layer.
                "num_oov_indices": 1, The number of out-of-vocabulary tokens to use.
                "mask_token": None, An integer token that represents masked inputs.
                "oov_token": -1 or "[OOV]", The token to return for OOV indices.
                "vocabulary" (optional): None, Either an array of integers or a string path to a text file.
                "output_mode": "one_hot", Specification for the output of the layer:
                    ["int", "one_hot", "multi_hot", "count", "tf_idf"].
            Related to Embedding layer:
                "output_dim" (int): None, Dimension of the dense embedding.
                "mask_zero" (bool): False, Whether or not the input value 0 is a special "padding" value.
                "input_length" (int): None, Length of input sequences.
            Related to custom params:
                "use_embedding" (bool): False for Encoding only, True for futher Embedding.
                "is_string" (bool): False for Integer and True for String type.
                ts_timesteps (int, optional): The number of timesteps for each sequence along with axis=0.
    Returns:
        Keras Input object with encoded feature.
    """
    # Get params related to Embedding layer:
    mode = kwargs["output_mode"]
    vocabulary = kwargs["vocabulary"]

    embed_params_ls = ["output_dim", "mask_zero", "input_length"]
    try:
        embed_params = {k: kwargs.pop(k) for k in embed_params_ls}
    except:
        embed_params = {k: None for k in embed_params_ls}

    # Get custom params
    use_embedding = kwargs.pop("use_embedding")
    ts_timesteps = None

    # Define a Lookup layer class and a dtype class of feature
    is_string = kwargs.pop("is_string")
    if is_string:
        lookup_class = tf.keras.layers.StringLookup
        dtype_class = "string"
    else:
        lookup_class = tf.keras.layers.IntegerLookup
        dtype_class = "int64"
    print(f"\tCategorical {dtype_class.upper()}: Encoding to '{mode.upper()}' ...")

    # Define an Input shape for the feature depends on timeseries nature
    try:
        ts_timesteps = kwargs.pop("ts_timesteps")
        if ts_timesteps is not None:
            print(f"\tTime Series: Timesteps = {ts_timesteps} ...")
            input = tf.keras.layers.Input(
                shape=(
                    ts_timesteps,
                    1,
                ),
                name=feature_name,
                dtype=dtype_class,
            )
        else:
            input = tf.keras.layers.Input(shape=(1,), name=feature_name, dtype=dtype_class)
    except:
        input = tf.keras.layers.Input(shape=(1,), name=feature_name, dtype=dtype_class)

    # Prepare a Dataset that only yields our feature
    feature_ds = dataset.map(lambda x, _: x[feature_name])
    feature_ds = feature_ds.map(lambda x: tf.expand_dims(x, -1))

    # Create a Lookup layer for our feature.
    # Since we are not using a mask token we set mask_token to None,
    # and possible expecting any out of vocabulary (oov) token - set num_oov_indices to 1.
    # https://keras.io/api/layers/preprocessing_layers/categorical/string_lookup/
    lookup = lookup_class(
        name=f"{mode}-{feature_name}",
        **kwargs,
    )

    if vocabulary is None:
        print(f"\tLearn a vocabulary for the < {feature_name} > ...")
        lookup.adapt(feature_ds)
    vocab_size = lookup.vocabulary_size()
    print(f"\tGot the vocabulary with size # {vocab_size:,} ...")
    print(f"\tTurn the categorical input into integer indices ...")

    # To address the encoding of the feature in the time series data
    if ts_timesteps is not None:
        encoded_feature = tf.keras.layers.TimeDistributed(
            lookup,
            name=f"time-{feature_name}",
        )(input)
    else:
        encoded_feature = lookup(input)

    # * Here start to Embedding ------------------------------------------------
    if use_embedding:
        print(f"\tCreate an embeddings with", end=" ")
        output_dim = embed_params.pop("output_dim")
        if output_dim is None:
            output_dim = int(math.sqrt(vocab_size))
            print(f"a calculated dimension # {output_dim} ...")
        else:
            print(f"a specified dimension # {output_dim} ...")

        embedding = tf.keras.layers.Embedding(
            input_dim=vocab_size,
            output_dim=output_dim,
            name=f"embed-{feature_name}",
            **embed_params,
        )
        embedded_feature = embedding(encoded_feature)
        flatten = tf.keras.layers.Flatten(name=f"flat-{feature_name}")
        flattened_feature = flatten(embedded_feature)

        print(f"\tDone: < {feature_name} >.")
        return input, embedded_feature, flattened_feature

    else:
        print(f"\tParameter 'use_embedding' = {use_embedding} ...")
        print(f"\tDone: < {feature_name} >.")
        return input, encoded_feature


def create_model_inputs_and_features(
    set_of_features,
    dataset,
    print_result=True,
):
    """_summary_

    Args:
        set_of_features (dict):
            set_of_features = {
                    "x": X_COLS,
                    "y": Y_COLS,
                    "x_type": {
                        "binary": BINARY_FEATURES,
                        "numeric_to_normalized": NUMERIC_TO_NORMALIZED,
                        "numeric_to_discretized: NUMERIC_TO_DISCRETIZED,
                        "categorical_int_to_encoded": CAT_INTEGER_TO_ENCODED,
                        "categorical_str_to_encoded": CAT_STRING_TO_ENCODED,
                        "categorical_int_to_embedded": CAT_INTEGER_TO_EMBEDDED
                        "categorical_str_to_embedded": CAT_STRING_TO_EMBEDDED,
                        "text_to_embedded": TEXT_TO_EMBEDDED
                        },
                    "y_type": {
                        "regression: REGRESSION_TARGETS,
                        "binary": BINARY_TARGETS,
                        "multiclass": MULTI_CLASS_TARGETS,
                        "multilabel": MULTI_LABEL_TARGETS,
                        },
                    }
        dataset (tf.data.Dataset): TF train dataset.
        print_result (bool, optional): _description_. Defaults to True.

    Returns:
        tf.kerass.Input (object):
        feature_space (dict): custom feature space for keras NN.
    """
    print(f"\nCreate Inputs + Encoded & Embedded & Flattened features:\n")
    inputs = {}
    normalized_features = {}
    encoded_features = {}
    embedded_features = {}
    flattened_features = {}

    x_type = set_of_features["x_type"]
    for feature_name in set_of_features["x"]:
        print(f"Feature: < {feature_name} > :")

        if feature_name in x_type["numeric_to_normalized"]:
            params = x_type["numeric_to_normalized"][feature_name]
            input, normalized_feature = numeric_to_normalized(
                feature_name,
                dataset,
                **params,
            )
            normalized_features[feature_name] = normalized_feature

        if feature_name in x_type["categorical_int_to_encoded"]:
            params = x_type["categorical_int_to_encoded"][feature_name]
            input, encoded_feature = categorical_to_encoded_or_embedded(
                feature_name,
                dataset,
                **params,
            )
            encoded_features[feature_name] = encoded_feature

        if feature_name in x_type["categorical_str_to_encoded"]:
            params = x_type["categorical_str_to_encoded"][feature_name]
            input, encoded_feature = categorical_to_encoded_or_embedded(
                feature_name,
                dataset,
                **params,
            )
            encoded_features[feature_name] = encoded_feature

        if feature_name in x_type["categorical_str_to_embedded"]:
            params = x_type["categorical_str_to_embedded"][feature_name]
            input, embedded_feature, flattened_feature = categorical_to_encoded_or_embedded(
                feature_name,
                dataset,
                **params,
            )
            embedded_features[feature_name] = embedded_feature
            flattened_features[feature_name] = flattened_feature

        inputs[feature_name] = input

    features_space = {
        "normalized": normalized_features,
        "encoded": encoded_features,
        "embedded": embedded_features,
        "flattened": flattened_features,
    }

    if print_result:
        print(f"\nPrepared Inputs: {len(inputs)} features:")
        display(inputs)
        print(f"\nNormalized features: {len(normalized_features)} features:")
        display(normalized_features)
        print(f"\nEncoded features: {len(encoded_features)} features:")
        display(encoded_features)
        print(f"\nEmbedded features: {len(embedded_features)} features:")
        display(embedded_features)
        print(f"\nFlattened features: {len(flattened_features)} features:")
        display(flattened_features)
    print(f"PROCESSED.")
    return inputs, features_space


#! -----------------------------------------------------------------------------
#! ------------------------   P L O T S   --------------------------------------
#! -----------------------------------------------------------------------------
def plot_history_metrics(history, model_name):
    metrics = [x for x in history.history.keys() if x[:3] != "val" if x != "lr"]
    nrows = math.ceil(len(metrics) / 2)
    ncols = 2

    plt.figure(figsize=(16, 6 * nrows))
    for n, metric in enumerate(metrics):
        print
        plt.subplot(nrows, ncols, n + 1)
        plt.plot(
            history.epoch,
            history.history[metric],
            label="Train",
        )
        plt.plot(
            history.epoch,
            history.history["val_" + metric],
            linestyle="--",
            label="Val",
        )
        plt.xlabel("epoch")
        plt.ylabel(metric)
        y_min = 0.99 * min(min(history.history[metric]), min(history.history["val_" + metric]))
        y_max = 1.01 * max(max(history.history[metric]), max(history.history["val_" + metric]))
        plt.ylim([y_min, y_max])
        plt.legend()

    # get current figure
    fig = plt.gcf()

    # create main title
    fig.tight_layout()
    fig.subplots_adjust(top=0.95)
    fig.suptitle(model_name, fontsize="x-large")

    plt.close()
    return fig


def plot_regression_performance(y_true, y_pred, model_name):
    # Get metrics
    r2 = metrics.r2_score(y_true, y_pred)
    mae = metrics.mean_absolute_error(y_true, y_pred)
    mse = metrics.mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mape = metrics.mean_absolute_percentage_error(y_true, y_pred)

    # Calculate residuals
    residuals = y_true - y_pred
    zeros = np.count_nonzero(y_pred == 1)

    # Create figure with subplots
    fig = plt.figure(figsize=(20, 12))
    fig.suptitle(f"{model_name}")

    # * 1. Predicted vs Actual with perfect prediction line
    ax1 = plt.subplot(2, 3, 1)
    ax1.scatter(y_pred, y_true, alpha=0.5, edgecolors="k", linewidth=0.25)

    # Perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax1.plot([min_val, max_val], [min_val, max_val], "r--", lw=1, label="Perfect Prediction")

    ax1.set_xlabel("Predicted Values", fontsize=10)
    ax1.set_ylabel("Actual Values", fontsize=10)
    ax1.set_title("Predicted vs Actual Values", fontsize=11)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Add metrics text
    textstr = f"R² = {r2:.4f}\nMAE = {mae:.4f}\nRMSE = {rmse:.4f}\nMean Residual = {np.mean(residuals):.4f}"
    ax1.text(
        0.05,
        0.95,
        textstr,
        transform=ax1.transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    # * 2. Residuals vs Predicted Values
    ax2 = plt.subplot(2, 3, 2)
    ax2.scatter(y_pred, residuals, alpha=0.5, edgecolors="k", linewidth=0.25)
    ax2.axhline(y=0, color="r", linestyle="--", lw=1)
    ax2.set_xlabel("Predicted Values", fontsize=10)
    ax2.set_ylabel("Residuals", fontsize=10)
    ax2.set_title("Residual Plot", fontsize=11)
    ax2.grid(True, alpha=0.3)

    # * 3. Distribution of Residuals (Histogram)
    ax3 = plt.subplot(2, 3, 3)
    ax3.hist(residuals, bins=10, color="green", edgecolor="black", alpha=0.7)
    ax3.axvline(x=0, color="r", linestyle="--", lw=1)
    ax3.set_xlabel("Residual (Actual - Predicted)", fontsize=10)
    ax3.set_ylabel("Frequency", fontsize=10)
    ax3.set_title("Distribution of Residuals", fontsize=11)
    ax3.grid(True, alpha=0.3, axis="y")

    # * 4. Q-Q Plot for normality of residuals
    ax4 = plt.subplot(2, 3, 4)
    probplot(residuals, dist="norm", plot=ax4)
    ax4.set_title("Q-Q Plot (Normality Check)", fontsize=11)
    ax4.get_lines()[0].set_marker("o")
    ax4.get_lines()[0].set_markersize(8.0)
    ax4.get_lines()[1].set_linewidth(1)
    ax4.set_xlabel(ax4.get_xlabel(), fontsize=10)
    ax4.set_ylabel(ax4.get_ylabel(), fontsize=10)
    ax4.grid(True, alpha=0.3)

    # * 5. Absolute Residual Distribution
    ax5 = plt.subplot(2, 3, 5)
    abs_errors = np.abs(residuals)
    ax5.hist(abs_errors, bins=10, edgecolor="black", alpha=0.7, color="orange")
    ax5.set_xlabel("Absolute Residual", fontsize=10)
    ax5.set_ylabel("Frequency", fontsize=10)
    ax5.set_title("Distribution of Absolute Residual", fontsize=11)
    ax5.grid(True, alpha=0.3, axis="y")

    # * 6. Error over sample index (if order matters)
    ax6 = plt.subplot(2, 3, 6)
    ax6.plot(residuals, alpha=0.6, linewidth=0.8)
    ax6.axhline(y=0, color="r", linestyle="--", lw=1)
    ax6.set_xlabel("Sample Index", fontsize=10)
    ax6.set_ylabel("Residuals", fontsize=10)
    ax6.set_title("Residuals Over Sample Index", fontsize=11)
    ax6.grid(True, alpha=0.3)

    plt.tight_layout()
    fig = plt.gcf()
    plt.close()

    # Print metrics
    print("=" * 50)
    print("REGRESSION MODEL PERFORMANCE METRICS")
    print("=" * 50)
    print(f"R² Score:                               {r2:.6f}")
    print(f"Mean Absolute Error (MAE):              {mae:.6f}")
    print(f"Mean Squared Error (MSE):               {mse:.6f}")
    print(f"Root Mean Squared Error (RMSE):         {rmse:.6f}")
    print(f"Mean Absolute Percentage Error (MAPE):  {mape:.6f}")
    print(f"Mean Residual:                          {np.mean(residuals):.6f}")
    print(f"Std Dev of Residuals:                   {np.std(residuals):.6f}")
    print(f"Min Residual:                           {np.min(residuals):.6f}")
    print(f"Max Residual:                           {np.max(residuals):.6f}")
    print(f"Predicted Zeros:                        # {zeros:,} - % {zeros / len(y_pred) * 100}")
    print(f"Predicted Minimum:                      {y_pred.min()}")
    print(f"Predicted Maximum:                      {y_pred.max():,}")
    print("=" * 50)
    return fig


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
def plot_regression_performance(y_true, y_pred, model_name):
    # Get metrics
    r2 = metrics.r2_score(y_true, y_pred)
    mae = metrics.mean_absolute_error(y_true, y_pred)
    mse = metrics.mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mape = metrics.mean_absolute_percentage_error(y_true, y_pred)

    # Calculate residuals
    residuals = y_true - y_pred
    zeros = np.count_nonzero(y_pred == 1)

    # Create figure with subplots
    fig = plt.figure(figsize=(20, 12))
    fig.suptitle(f"{model_name}")

    # * 1. Predicted vs Actual with perfect prediction line
    ax1 = plt.subplot(2, 3, 1)
    ax1.scatter(y_pred, y_true, alpha=0.5, edgecolors="k", linewidth=0.25)

    # Perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax1.plot([min_val, max_val], [min_val, max_val], "r--", lw=1, label="Perfect Prediction")

    ax1.set_xlabel("Predicted Values", fontsize=10)
    ax1.set_ylabel("Actual Values", fontsize=10)
    ax1.set_title("Predicted vs Actual Values", fontsize=11)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Add metrics text
    textstr = f"R² = {r2:.4f}\nMAE = {mae:.4f}\nRMSE = {rmse:.4f}\nMean Residual = {np.mean(residuals):.4f}"
    ax1.text(
        0.05,
        0.95,
        textstr,
        transform=ax1.transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    # * 2. Residuals vs Predicted Values
    ax2 = plt.subplot(2, 3, 2)
    ax2.scatter(y_pred, residuals, alpha=0.5, edgecolors="k", linewidth=0.25)
    ax2.axhline(y=0, color="r", linestyle="--", lw=1)
    ax2.set_xlabel("Predicted Values", fontsize=10)
    ax2.set_ylabel("Residuals", fontsize=10)
    ax2.set_title("Residual Plot", fontsize=11)
    ax2.grid(True, alpha=0.3)

    # * 3. Distribution of Residuals (Histogram)
    ax3 = plt.subplot(2, 3, 3)
    ax3.hist(residuals, bins=10, color="green", edgecolor="black", alpha=0.7)
    ax3.axvline(x=0, color="r", linestyle="--", lw=1)
    ax3.set_xlabel("Residual (Actual - Predicted)", fontsize=10)
    ax3.set_ylabel("Frequency", fontsize=10)
    ax3.set_title("Distribution of Residuals", fontsize=11)
    ax3.grid(True, alpha=0.3, axis="y")

    # * 4. Q-Q Plot for normality of residuals
    ax4 = plt.subplot(2, 3, 4)
    probplot(residuals, dist="norm", plot=ax4)
    ax4.set_title("Q-Q Plot (Normality Check)", fontsize=11)
    ax4.get_lines()[0].set_marker("o")
    ax4.get_lines()[0].set_markersize(8.0)
    ax4.get_lines()[1].set_linewidth(1)
    ax4.set_xlabel(ax4.get_xlabel(), fontsize=10)
    ax4.set_ylabel(ax4.get_ylabel(), fontsize=10)
    ax4.grid(True, alpha=0.3)

    # * 5. Absolute Residual Distribution
    ax5 = plt.subplot(2, 3, 5)
    abs_errors = np.abs(residuals)
    ax5.hist(abs_errors, bins=10, edgecolor="black", alpha=0.7, color="orange")
    ax5.set_xlabel("Absolute Residual", fontsize=10)
    ax5.set_ylabel("Frequency", fontsize=10)
    ax5.set_title("Distribution of Absolute Residual", fontsize=11)
    ax5.grid(True, alpha=0.3, axis="y")

    # * 6. Error over sample index (if order matters)
    ax6 = plt.subplot(2, 3, 6)
    ax6.plot(residuals, alpha=0.6, linewidth=0.8)
    ax6.axhline(y=0, color="r", linestyle="--", lw=1)
    ax6.set_xlabel("Sample Index", fontsize=10)
    ax6.set_ylabel("Residuals", fontsize=10)
    ax6.set_title("Residuals Over Sample Index", fontsize=11)
    ax6.grid(True, alpha=0.3)

    plt.tight_layout()
    fig = plt.gcf()
    plt.close()

    # Print metrics
    print("=" * 50)
    print("REGRESSION MODEL PERFORMANCE METRICS")
    print("=" * 50)
    print(f"R² Score:                               {r2:.6f}")
    print(f"Mean Absolute Error (MAE):              {mae:.6f}")
    print(f"Mean Squared Error (MSE):               {mse:.6f}")
    print(f"Root Mean Squared Error (RMSE):         {rmse:.6f}")
    print(f"Mean Absolute Percentage Error (MAPE):  {mape:.6f}")
    print(f"Mean Residual:                          {np.mean(residuals):.6f}")
    print(f"Std Dev of Residuals:                   {np.std(residuals):.6f}")
    print(f"Min Residual:                           {np.min(residuals):.6f}")
    print(f"Max Residual:                           {np.max(residuals):.6f}")
    print(f"Predicted Zeros:                        # {zeros:,} - % {zeros / len(y_pred) * 100}")
    print(f"Predicted Minimum:                      {y_pred.min()}")
    print(f"Predicted Maximum:                      {y_pred.max():,}")
    print("=" * 50)
    return fig




# %% Params --------------------------------------------------------------------
# To get reproducible results
RND_STATE = 42
np.random.seed(RND_STATE)
tf.keras.utils.set_random_seed(RND_STATE)

N_TIMESTEPS = 6
TRAIN_DATA_PATH = PROJECT_DATA_DIR_PATH / f"players_train.csv"
VAL_DATA_PATH = PROJECT_DATA_DIR_PATH / f"players_val.csv"
TEST_DATA_PATH = PROJECT_DATA_DIR_PATH / f"players_test.csv"

DTYPE = {
    "month": "period[M]",
    "user_id": "int64",
    "brand": "object",
    "user_affiliate_id": "object",
    "deposit_sum": "float64",
    "withdraw_sum": "float64",
    "all_bet_sum": "float64",
    "all_win_sum": "float64",
    "deposit_count": "int64",
    "withdraw_count": "int64",
    "all_bet_count": "int64",
    "all_win_count": "int64",
    "deposit_avg": "float64",
    "withdraw_avg": "float64",
    "all_bet_avg": "float64",
    "all_win_avg": "float64",
    "deposit_min": "float64",
    "withdraw_min": "float64",
    "all_bet_min": "float64",
    "all_win_min": "float64",
    "deposit_max": "float64",
    "withdraw_max": "float64",
    "all_bet_max": "float64",
    "all_win_max": "float64",
    "days_active_count": "int32",
    "days_active_max_seq": "int64",
    "days_max_btw_deposit": "int32",
    "months_span_count": "int64",
    "deposit_first": "float64",
    "days_span_count": "int64",
    "deposit_act_freq": "float64",
    "withdraw_act_freq": "float64",
    "all_bet_act_freq": "float64",
    "all_win_act_freq": "float64",
    "days_active_ratio": "float64",
    "deposit_withdraw_ratio": "float64",
    "deposit_all_bet_ratio": "float64",
    "deposit_all_win_ratio": "float64",
    "deposit_income_ratio": "float64",
    "all_bet_win_ratio": "float64",
    "deposit_withdraw_diff": "float64",
    "all_bet_win_diff": "float64",
    "deposit_sum_first_month": "float64",
}

X_COLS = [
    "brand",
    "user_affiliate_id",
    "withdraw_sum",
    "all_bet_sum",
    "all_win_sum",
    "deposit_count",
    "withdraw_count",
    "all_bet_count",
    "all_win_count",
    "deposit_avg",
    "withdraw_avg",
    "all_bet_avg",
    "all_win_avg",
    "deposit_min",
    "withdraw_min",
    "all_bet_min",
    "all_win_min",
    "deposit_max",
    "withdraw_max",
    "all_bet_max",
    "all_win_max",
    "days_active_count",
    "days_active_max_seq",
    "days_max_btw_deposit",
    "months_span_count",
    "deposit_first",
    "days_span_count",
    "deposit_act_freq",
    "withdraw_act_freq",
    "all_bet_act_freq",
    "all_win_act_freq",
    "days_active_ratio",
    "deposit_withdraw_ratio",
    "deposit_all_bet_ratio",
    "deposit_all_win_ratio",
    "deposit_income_ratio",
    "all_bet_win_ratio",
    "deposit_withdraw_diff",
    "all_bet_win_diff",
    "deposit_sum_first_month",
]
Y_COLS = [
    "deposit_sum",
]

MODEL_PARAMS = {
    "_batch_size": 64,
    "_epochs": 50,
    "_optimizer": tf.keras.optimizers.RMSprop(learning_rate=0.001),
    "_loss": tf.keras.losses.MeanAbsoluteError(name="mae"),  # +
    # "_loss": tf.keras.losses.MeanAbsolutePercentageError(name="mape"),
    # "_loss": tf.keras.losses.MeanSquaredLogarithmicError(name="msle"),
    "_metrics": tf.keras.metrics.MeanAbsolutePercentageError(name="mape"),
}


# To get reproducible results
np.random.seed(RND_STATE)
tf.keras.utils.set_random_seed(RND_STATE)


# %% Setup a FeatureSpace ------------------------------------------------------
# A dictionaries of the features' names and **kwargs for preprocessing layers.
NUMERIC_TO_NORMALIZED_LIST = [
    "deposit_sum",
    "withdraw_sum",
    "all_bet_sum",
    "all_win_sum",
    "deposit_count",
    "withdraw_count",
    "all_bet_count",
    "all_win_count",
    "deposit_avg",
    "withdraw_avg",
    "all_bet_avg",
    "all_win_avg",
    "deposit_min",
    "withdraw_min",
    "all_bet_min",
    "all_win_min",
    "deposit_max",
    "withdraw_max",
    "all_bet_max",
    "all_win_max",
    "days_active_count",
    "days_active_max_seq",
    "days_max_btw_deposit",
    "months_span_count",
    "deposit_first",
    "days_span_count",
    "deposit_act_freq",
    "withdraw_act_freq",
    "all_bet_act_freq",
    "all_win_act_freq",
    "days_active_ratio",
    "deposit_withdraw_ratio",
    "deposit_all_bet_ratio",
    "deposit_all_win_ratio",
    "deposit_income_ratio",
    "all_bet_win_ratio",
    "deposit_withdraw_diff",
    "all_bet_win_diff",
    "deposit_sum_first_month",
]
NUMERIC_TO_NORMALIZED_PARAMS = {
    # * Related to Normalization layer:
    "axis": -1,
    "mean": None,
    "variance": None,
    # * Related to custom params:
    "ts_timesteps": N_TIMESTEPS,  # optional
}
NUMERIC_TO_NORMALIZED = {v: NUMERIC_TO_NORMALIZED_PARAMS for v in NUMERIC_TO_NORMALIZED_LIST}

# Categorical features w/o vocabulary we want be encoding.
CAT_INTEGER_TO_ENCODED_LIST = []
CAT_INTEGER_TO_ENCODED_PARAMS = {
    # * Related to Lookup layer:
    "max_tokens": None,
    "num_oov_indices": 0,  # so 'is_eda_delay' is binary and no need for OOV
    "mask_token": None,
    "oov_token": -1,
    "vocabulary": None,
    "output_mode": "one_hot",  # (!"int", "one_hot", "multi_hot", "count", "tf_idf")
    # * Related to custom params:
    "use_embedding": False,  # mandatory
    "is_string": False,  # mandatory
    "ts_timesteps": N_TIMESTEPS,  # optional
}
CAT_INTEGER_TO_ENCODED = {v: CAT_INTEGER_TO_ENCODED_PARAMS for v in CAT_INTEGER_TO_ENCODED_LIST}

CAT_STRING_TO_ENCODED_LIST = [
    "brand",
    "user_affiliate_id",
]
CAT_STRING_TO_ENCODED_PARAMS = {
    # * Related to Lookup layer:
    "max_tokens": None,
    "num_oov_indices": 1,
    "mask_token": None,
    "oov_token": "[OOV]",
    "vocabulary": None,
    "output_mode": "one_hot",  # (!"int", "one_hot", "multi_hot", "count", "tf_idf")
    # * Related to custom params:
    "use_embedding": False,  # mandatory
    "is_string": True,  # mandatory
    "ts_timesteps": N_TIMESTEPS,  # optional
}
CAT_STRING_TO_ENCODED = {v: CAT_STRING_TO_ENCODED_PARAMS for v in CAT_STRING_TO_ENCODED_LIST}

CAT_STRING_TO_EMBEDDED_LIST = []
CAT_STRING_TO_EMBEDDED_PARAMS = {
    # * Related to Lookup layer:
    "max_tokens": None,
    "num_oov_indices": 1,
    "mask_token": None,
    "oov_token": "[UNK]",
    "vocabulary": None,
    "output_mode": "one_hot",  # (!"int", "one_hot", "multi_hot", "count", "tf_idf")
    # * Related to Embedding layer:
    "output_dim": 16,
    "mask_zero": False,
    "input_length": None,
    # * Related to custom params:
    "use_embedding": True,  # mandatory
    "is_string": True,  # mandatory
    "ts_timesteps": N_TIMESTEPS,  # optional
}
CAT_STRING_TO_EMBEDDED = {v: CAT_STRING_TO_EMBEDDED_PARAMS for v in CAT_STRING_TO_EMBEDDED_LIST}


# Targets' names and types
BINARY_TARGETS = Y_COLS

# A dictionary of all the input columns\features.
set_of_features = {
    "x": X_COLS,
    "y": Y_COLS,
    "x_type": {
        "numeric_to_normalized": NUMERIC_TO_NORMALIZED,
        "categorical_int_to_encoded": CAT_INTEGER_TO_ENCODED,
        "categorical_str_to_encoded": CAT_STRING_TO_ENCODED,
        "categorical_str_to_embedded": CAT_STRING_TO_EMBEDDED,
    },
    "y_type": {
        "binary": BINARY_TARGETS,
    },
}


# %% Load processed data ------------------------------------------------------- +
print(f"Load TRAIN dataset from: {TRAIN_DATA_PATH}", end=" ")
df_train = pd.read_csv(TRAIN_DATA_PATH, dtype=DTYPE)
print(f"\tGot {df_train.shape[0]:,} rows and {df_train.shape[1]} cols.")

print(f"Load VALIDATION dataset from: {VAL_DATA_PATH}", end=" ")
df_val = pd.read_csv(VAL_DATA_PATH, dtype=DTYPE)
print(f"\tGot {df_val.shape[0]:,} rows and {df_val.shape[1]} cols.")


print(f"Load TEST dataset from: {TEST_DATA_PATH}", end=" ")
df_test = pd.read_csv(TEST_DATA_PATH, dtype=DTYPE)
print(f"\t\tGot {df_test.shape[0]:,} rows and {df_test.shape[1]} cols.")


# Sort data by < user_id > & < month >
print(f"Sort data by < user_id > & < month > ...", end=" "),
df_train = df_train.sort_values(["user_id", "month"], ascending=True)
df_val = df_val.sort_values(["user_id", "month"], ascending=True)
df_test = df_test.sort_values(["user_id", "month"], ascending=True)
print("done.")

# Save original TEST set
# df_test_copy = df_test.copy()

# %% Create datasets with tsteps = N_TIMESTEPS only -----------------------------
print(f"Get train, validation and test datasets with {N_TIMESTEPS} tsteps per user ...", end=" ")
df_train = df_train.groupby("user_id").head(N_TIMESTEPS).copy()
df_val = df_val.groupby("user_id").head(N_TIMESTEPS).copy()
df_test = df_test.groupby("user_id").head(N_TIMESTEPS).copy()
print("done.")


# %% ZeroPadding with less than N_TIMESTEPS tsteps -----------------------------
print(f"ZeroPadding number of tsteps up to {N_TIMESTEPS} ...", end=" "),
df_train = _pad_df_tsteps_with_zero(df_train, max_steps=N_TIMESTEPS)
df_val = _pad_df_tsteps_with_zero(df_val, max_steps=N_TIMESTEPS)
df_test = _pad_df_tsteps_with_zero(df_test, max_steps=N_TIMESTEPS)
print("done.")


# %% Handle target -------------------------------------------------------------
# # # Save separately the true target values
# Y_true_train = df_train[Y_COLS].values
# Y_true_val = df_val[Y_COLS].values
# Y_true_test = df_test[Y_COLS].values

# # Log transformation for target values
# # astype("float32") helpful to decrease memory used
# df_train[Y_COLS] = np.log(df_train[Y_COLS])  # .astype("float32")
# df_val[Y_COLS] = np.log(df_val[Y_COLS])  # .astype("float32")
# df_test[Y_COLS] = np.log(df_test[Y_COLS])  # .astype("float32")


# %% Convert pd.DataFrame to tf.Dataset ----------------------------------------
print("\nTRAIN set:", end=" ")
ds_train, y_train_true = _df_to_ds_for_lstm(
    df_train,
    X_cols=X_COLS,
    Y_cols=Y_COLS,
    timesteps=N_TIMESTEPS,
    batch_size=MODEL_PARAMS["_batch_size"],
)
print("Converted.")
print("\nVAL set:", end=" ")
ds_val, y_val_true = _df_to_ds_for_lstm(
    df_val,
    X_cols=X_COLS,
    Y_cols=Y_COLS,
    timesteps=N_TIMESTEPS,
    batch_size=MODEL_PARAMS["_batch_size"],
)
print("Converted.")
print("\nTEST set:", end=" ")
ds_test, y_test_true = _df_to_ds_for_lstm(
    df_test,
    X_cols=X_COLS,
    Y_cols=Y_COLS,
    timesteps=N_TIMESTEPS,
    batch_size=MODEL_PARAMS["_batch_size"],
)
print("Converted.")

y_train_true = y_train_true[0]
y_val_true = y_val_true[0]
y_test_true = y_test_true[0]

print(f"\nInspect the train dataset's elements' shapes ...")
pprint(ds_train.element_spec)


# %% Access the element at index using take() and skip() -----------------------
print("Access the element at index using take() and skip().")
batch_index = 2  # Zero-based indexing
element_index = 23  # Zero-based indexing

batch_of_interest = ds_train.skip(batch_index).take(1)
batch_list = list(batch_of_interest.as_numpy_iterator())
batch_dict = batch_list[0][0]

element_of_interest = {}
for feature, value in batch_dict.items():
    element_of_interest[feature] = value[element_index]

print(element_of_interest)


# %% Create inputs and encoded features ---------------------------------------- +
inputs, features_space = create_model_inputs_and_features(
    set_of_features,
    ds_train,
    print_result=True,
)


# %% Basic model --------------------------------------------------------------- +
def model_rnn(
    inputs,
    features_space,
    optimizer,
    loss,
    metrics,
    print_summary=True,
    tsteps=N_TIMESTEPS,  # Number of time steps in input data
):
    """
    DO NOT USE:
    1. The 'kernel_initializer' and 'recurrent_initializer' for LSTM layer
    2. keras.layers.BatchNormalization in RNN before recurrent layer

    """
    ALPHA = 0.05
    INITIALIZER = tf.keras.initializers.GlorotNormal(seed=RND_STATE)

    # You needs 'input' and 'encoded_features' as a lists
    inputs_list = list(inputs.values())
    normalized_features = list(features_space["normalized"].values())
    encoded_features = list(features_space["encoded"].values())
    embedded_features = list(features_space["embedded"].values())

    # * Combine different features into separated tensors
    concat_normed = tf.keras.layers.concatenate(normalized_features, name="concat_normed")
    concat_encoded = tf.keras.layers.concatenate(encoded_features, name="concat_encoded")
    # concat_encoded = tf.cast(concat_encoded, dtype=tf.float32)

    # * Concatenated embedded features
    # concat_embedded = tf.keras.layers.concatenate(embedded_features, axis=2, name="concat_embedded")
    # reshaped_embedded = tf.keras.layers.Reshape((32, -1), name="reshaped_embed")(concat_embedded)

    # * Combine input features into a single tensor
    all = tf.keras.layers.concatenate(
        [
            concat_normed,
            concat_encoded,
            # reshaped_embedded,
        ],
        name="all",
    )
    lstm = tf.keras.layers.LSTM(
        units=128,
        name="lstm_1",
        dropout=0.0,
        recurrent_dropout=0.0,
        return_sequences=False,
    )(all)
    # x = MyAttention(name="attention")(x)
    # x = tf.keras.layers.Dropout(0.5)(x)
    dense_1 = tf.keras.layers.Dense(
        units=512,
        activation=tf.keras.layers.LeakyReLU(),
        kernel_regularizer=tf.keras.regularizers.l2(0.01),
        name="dense_1",
        kernel_initializer=INITIALIZER,
    )(lstm)
    dense_2 = tf.keras.layers.Dense(
        units=126,
        activation=tf.keras.layers.LeakyReLU(),
        kernel_regularizer=tf.keras.regularizers.l2(0.01),
        name="dense_2",
        kernel_initializer=INITIALIZER,
    )(dense_1)
    # * Output layer
    out = tf.keras.layers.Dense(
        units=1,
        activation=tf.keras.layers.LeakyReLU(alpha=ALPHA),
        name="prediction",
        kernel_initializer=INITIALIZER,
    )(dense_2)

    outputs = [out]
    model = tf.keras.Model(
        inputs_list,
        outputs,
        name=f"lstm-model-{tsteps}-tsteps",
    )
    model.compile(
        optimizer=optimizer,
        loss=loss,
        metrics=metrics,
        loss_weights=None,
    )

    if print_summary:
        print(model.summary(line_length=150))

    model.reset_states()
    return model


# %% Build the model ----------------------------------------------------------- +
# Create folder for logging
datetime_folder = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
tracks_dir = PROJECT_TRACKING_DIR_PATH / f"{datetime_folder}-{N_TIMESTEPS}TS"
logs_dir = tracks_dir / "logs"
if not Path(tracks_dir).is_dir():
    Path(tracks_dir).mkdir()
    Path(logs_dir).mkdir()

# Build & compile model
model = model_rnn(
    inputs,
    features_space,
    optimizer=MODEL_PARAMS["_optimizer"],
    loss=MODEL_PARAMS["_loss"],
    metrics=MODEL_PARAMS["_metrics"],
    print_summary=False,
)
# Plot the model
fig_model = tf.keras.utils.plot_model(
    model,
    to_file=logs_dir / f"{model.name}_plot.png",
    show_shapes=True,
    show_dtype=True,
    show_layer_names=True,
    expand_nested=False,
    dpi=100,
    rankdir="LR",  # "TB" -> vertical plot; "LR" -> horizontal plot.
    show_layer_activations=True,
)
display(fig_model)


# %% Get & Save model's code --------------------------------------------------- +
with open(logs_dir / f"{model.name}_code.txt", "w") as f:
    print(inspect.getsource(model_rnn), file=f)

with open(logs_dir / f"{model.name}_params.txt", "w") as f:
    print(MODEL_PARAMS, file=f)
    print(model.optimizer.learning_rate, file=f)

with open(logs_dir / f"{model.name}_features_params.json", "w") as f:
    json.dump(set_of_features, f)


# %% TRAIN the model ----------------------------------------------------------- +
callbacks = [
    tf.keras.callbacks.TensorBoard(log_dir=tracks_dir),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_mape",
        patience=4,
        verbose=1,
        mode="min",
    ),
    tf.keras.callbacks.ModelCheckpoint(
        filepath=tracks_dir / "model",
        monitor="val_mape",
        save_best_only=True,
        mode="min",
        verbose=1,
    ),
    tf.keras.callbacks.CSVLogger(tracks_dir / "logs.csv", append=False),
    tf.keras.callbacks.TerminateOnNaN(),
    # tf.keras.callbacks.LearningRateScheduler(scheduler_exp, verbose=1),
]

# * TRAIN THE MODEL
tf.keras.backend.clear_session()
history = model.fit(
    ds_train,
    batch_size=MODEL_PARAMS["_batch_size"],
    epochs=MODEL_PARAMS["_epochs"],
    validation_data=ds_val,
    callbacks=callbacks,
    verbose=1,
    shuffle=False,
    use_multiprocessing=True,
)


# %% Load a best model ---------------------------------------------------------
# tracks_dir = PROJECT_MODELS_DIR_PATH / "20250204-114410-32-lu128-du512"
model = tf.keras.models.load_model(tracks_dir / "model")


# %% Make prediction & define true values --------------------------------------
# ! FOR LOG-TRANSFORMED TARGET !
# print(f"\nMake predictions for performance calculating ...")
# y_train_pred = np.exp(model.predict(ds_train))
# y_val_pred = np.exp(model.predict(ds_val))
# y_test_pred = np.exp(model.predict(ds_test))


# ! FOR NON-TRANSFORMED TARGET !
print(f"\nMake predictions for performance calculating ...")
y_train_pred = model.predict(ds_train).flatten()
y_val_pred = model.predict(ds_val).flatten()
y_test_pred = model.predict(ds_test).flatten()


# %% Log model results ---------------------------------------------------------
# * Model's history
fig_history = plot_history_metrics(history, model.name)
fig_history.savefig(logs_dir / "history.png")
display(fig_history)


# %% Calculate and log model performance ---------------------------------------
print(f"\nCalculate metrics for performance evaluating ...")
# Train set
y_train_r2 = metrics.r2_score(y_train_true, y_train_pred)
y_train_rmse = np.sqrt(metrics.mean_squared_error(y_train_true, y_train_pred))
y_train_mae = metrics.mean_absolute_error(y_train_true, y_train_pred)
y_train_mape = metrics.mean_absolute_percentage_error(y_train_true, y_train_pred)
y_train_diff = 100 * abs((y_train_true.sum() - y_train_pred.sum()) / y_train_true.sum())
print(f"TRAIN set:")
print(f"\tMAE = {y_train_mae}\n\tMAPE = {y_train_mape}")
print(f"\t- Total Sum:")
print(f"\ttrue = {y_train_true.sum():,}\n\tpred = {y_train_pred.sum():,}")
print(f"\t% diff = {y_train_diff}")

# Validation set
y_val_r2 = metrics.r2_score(y_val_true, y_val_pred)
y_val_rmse = np.sqrt(metrics.mean_squared_error(y_val_true, y_val_pred))
y_val_mae = metrics.mean_absolute_error(y_val_true, y_val_pred)
y_val_mape = metrics.mean_absolute_percentage_error(y_val_true, y_val_pred)
y_val_diff = 100 * abs((y_val_true.sum() - y_val_pred.sum()) / y_val_true.sum())
print(f"VAL set:")
print(f"\tMAE = {y_val_mae}\n\tMAPE = {y_val_mape}")
print(f"\t- Total Sum:")
print(f"\ttrue = {y_val_true.sum():,}\n\tpred = {y_val_pred.sum():,}")
print(f"\t% diff = {y_val_diff}")

# Test set
y_test_r2 = metrics.r2_score(y_test_true, y_test_pred)
y_test_rmse = np.sqrt(metrics.mean_squared_error(y_test_true, y_test_pred))
y_test_mae = metrics.mean_absolute_error(y_test_true, y_test_pred)
y_test_mape = metrics.mean_absolute_percentage_error(y_test_true, y_test_pred)
y_test_diff = 100 * abs((y_test_true.sum() - y_test_pred.sum()) / y_test_true.sum())
print(f"TEST set:")
print(f"\tMAE = {y_test_mae}\n\tMAPE = {y_test_mape}")
print(f"\t- Total Sum:")
print(f"\ttrue = {y_test_true.sum():,}\n\tpred = {y_test_pred.sum():,}")
print(f"\t% diff = {y_test_diff}")

with open(tracks_dir / f"dl_{model.name}_performance.txt", "w") as f:
    print(
        f"Train set: {TRAIN_DATA_PATH}\nTest set: {TRAIN_DATA_PATH}\n",
        file=f,
    )
    print(
        f"""TRAIN set:
        MAE = {y_train_mae}\n\tMAPE = {y_train_mape}\n\t%DIFF = {y_train_diff}
        R2-Score = {y_train_r2}\n\tRMSE = {y_train_rmse}
        """,
        file=f,
    )
    print(
        f"""VAL set:
        MAE = {y_val_mae}\n\tMAPE = {y_val_mape}\n\t%DIFF = {y_val_diff}
        R2-Score = {y_val_r2}\n\tRMSE = {y_val_rmse}
        """,
        file=f,
    )
    print(
        f"""TEST set:
        tMAE = {y_test_mae}\n\tMAPE = {y_test_mape}\n\t%DIFF = {y_test_diff}
        R-Score = {y_test_r2}\n\tRMSE = {y_test_rmse}
        """,
        file=f,
    )
print("done.")


# %% Visualize model performance -----------------------------------------------
y_true = y_test_true
y_pred = y_test_pred

# # If you use a Modelcheckpoint Callback - this should be commented
# fig = plot_history(model.history, model.name)
# display(fig)

fig = plot_regression_performance(y_true, y_pred, model.name)
display(fig)
fig.savefig(logs_dir / "prediction-performance.png")

# Q-Q
q0 = [0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999, 0.9995]
q1 = np.quantile(y_pred, q0)
qq = pd.DataFrame({"QQ": [str(100 * x) + "%" for x in q0], "y_pred": q1})
display(qq)
print("Done.")


# %% --------------------------------------------------------------------------
# # Assume N is your desired sample size
# N = 10
# # 1. Generate N random unique indexes from 0 up to len(df_test)
# rnd_idx = np.random.choice(len(df_test_copy), size=N, replace=False)
# # 2. Pull out rows by these indexes to a new_df
# # We use .iloc for integer-position based indexing
# df_rnd = df_test.iloc[rnd_idx].copy()
# # 3. Get the values by these same indexes from np_arr
# selected_preds = y_pred[rnd_idx]
# # 4. Join these values to new_df as a new last column
# df_rnd['value_pred'] = selected_preds
# # Optional: Reset index if you want the df_rnd to start from 0
# # df_rnd = df_rnd.reset_index(drop=True)
# print(df_rnd)
