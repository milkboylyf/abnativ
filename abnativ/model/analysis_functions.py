import math
import os
from collections import defaultdict
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from pkg_resources import resource_filename
from tqdm import tqdm
import pytorch_lightning as pl

from ants.plot.plot_generator import process_PR, process_ROC
from .alignment.aho_consensus import (
    cdr1_aho_indices,
    cdr2_aho_indices,
    cdr3_aho_indices,
    fr_aho_indices,
)
from .alignment.mybio import anarci_alignments_of_Fv_sequences_iter
from .onehotencoder import (
    alphabet,
    data_loader_masking_bert_onehot,
    data_loader_masking_bert_onehot_fasta,
)


# Copied from scoring_functions to avoid circular imports!
# TODO: tidy and refactor
def norm_by_length_no_gap(scores_pposi: list, onehot_encoding: list) -> list:
    """
    Sum the scores per position of a given sequence. Normalise the result by the
    number of residues (no gaps).

    Parameters
    ----------
        - scores_pposi : list
            Scores of the chosen positions
        - onehot_encoding : list
            One-hot encoding of the chosen given positions
    """
    length = len(onehot_encoding)
    idx = np.argmax(onehot_encoding, axis=1)
    nb_gaps = np.count_nonzero(idx == 20)
    length -= nb_gaps
    if length == 0:
        print("Length portion equals zero, too many gaps. Evaluates it as np.nan")
        norm = np.nan
    else:
        norm = np.sum(scores_pposi) / length
    return norm


def linear_rescaling(list_scores: list, t_new: int, t_r: int) -> list:
    """
    Linear rescaling of the scores to translate the threshold t_r (specific to each
    model type as defined in Methods) to the new threshold t_new.
    """
    rescaled = list()
    for x in list_scores:
        rescaled.append((t_new - 1) / (t_r - 1) * (x - 1) + 1)
    return rescaled


def get_abnativ_nativeness_scores(
    output_abnativ: dict, portion_indices: list, model_type: str
) -> list:
    """
    Give the AbNatiV nativeness scores for given positions (could be full) of the outputs of the
    AbNatiV model.

    Parameters
    ----------
        - output_abnativ : dict
            Output dict of sequences evaluated by AbNatiV
            i.e. {'fp':'/my/path/to/the/dataset.txt', 'recon_error_pbe': [0.2,0.3,0.4]}
        - portion_indices : list
            Position indices to score
            e.g., range(1,150) for the all sequence / range(27,43) for the CDR-1 (AHo numbering)
        - model_type : str
            VH, VHH, VKappa, VLambda

    Returns
    ----------
        - a list of the rescaled AbNatiV nativenees scores
    """

    humanness_scores = list()
    best_thresholds = {
        "VH": 0.988047,
        "VKappa": 0.992496,
        "VLambda": 0.985580,
        # "VHH": 0.990973,
    }

    # Convert AHo-position into list index
    portion_indices = np.array(portion_indices) - 1

    # Score
    for k, profile in enumerate(output_abnativ["recon_error_pposi"]):
        score = norm_by_length_no_gap(
            profile[portion_indices].cpu().detach().numpy(),
            output_abnativ["inputs"][k][portion_indices].cpu().detach().numpy(),
        )
        humanness_scores.append(math.exp(-score))

    if model_type not in best_thresholds.keys():  # If scoring your own model
        rescaled_scores = humanness_scores

    else:
        rescaled_scores = linear_rescaling(
            humanness_scores, 0.8, best_thresholds[model_type]
        )

    return list(rescaled_scores)


def get_abnativ_scores_per_batch(
    model: pl.LightningModule, model_type: str, batch: int, scored_data_dict_mean: dict
) -> dict:
    """
    Evaluate a batch of sequences using an AbNatiV model and update the score dictionary with nativeness scores.

    Parameters
    ----------
        - model : pl.LightningModule
            An instance of the AbNatiV_Model class used to evaluate the sequences.
        - model_type : str
            VH, VHH, VKappa, VLambda
        - batch : list
            A list of sequences to be evaluated.
        - scored_data_dict_mean : dict
            A dictionary to be updated with the new batch data. It should be a defaultdict(list) or similar structure.

    Returns
    -------
        - A dictionary containing the output of the sequences evaluated by AbNatiV.
            Example: {'fp': '/my/path/to/the/dataset.txt', 'recon_error_pbe': [0.2, 0.3, 0.4]}
    """

    output_abnativ = model(batch)
    name_type = model_type

    # Sequence-level scores
    humanness_scores = get_abnativ_nativeness_scores(
        output_abnativ, range(149), model_type
    )
    cdr1_scores = get_abnativ_nativeness_scores(
        output_abnativ, cdr1_aho_indices, model_type
    )
    cdr2_scores = get_abnativ_nativeness_scores(
        output_abnativ, cdr2_aho_indices, model_type
    )
    cdr3_scores = get_abnativ_nativeness_scores(
        output_abnativ, cdr3_aho_indices, model_type
    )
    fr_scores = get_abnativ_nativeness_scores(
        output_abnativ, fr_aho_indices, model_type
    )

    scored_data_dict_mean[f"AbNatiV {name_type} Score"].extend(humanness_scores)

    scored_data_dict_mean[f"AbNatiV CDR1-{name_type} Score"].extend(cdr1_scores)
    scored_data_dict_mean[f"AbNatiV CDR2-{name_type} Score"].extend(cdr2_scores)
    scored_data_dict_mean[f"AbNatiV CDR3-{name_type} Score"].extend(cdr3_scores)
    scored_data_dict_mean[f"AbNatiV FR-{name_type} Score"].extend(fr_scores)

    return output_abnativ


def evaluate_pssm(
    model: pl.LightningModule, model_type: str, fp_pssm: str, batch_size: int
):
    """
    Evaluate PSSM scores from the specified file path using the provided model and return the results as a pandas DataFrame.

    Parameters
    ----------
        - model : pl.LightningModule
            The model used to evaluate the PSSM scores.
        - model_type : str
            VH, VHH, VKappa, VLambda
        - fp_pssm : str
            File path to the PSSM data in FASTA format.
        - batch_size : int
            Batch size for loading the PSSM data.

    Returns
    -------
        - pd.DataFrame
            A DataFrame containing the evaluated PSSM scores.
    """
    scored_data_dict_mean = defaultdict(list)

    pssm_loader = data_loader_masking_bert_onehot_fasta(
        fp_pssm, batch_size, perc_masked_residues=0, is_masking=False
    )

    # TODO: Consider better device handling
    device = next(model.parameters()).device

    for batch in pssm_loader:
        batch = [tensor.to(device) for tensor in batch]
        output_abnativ = get_abnativ_scores_per_batch(
            model=model,
            model_type=model_type,
            batch=batch,
            scored_data_dict_mean=scored_data_dict_mean,
        )

    df_mean = pd.DataFrame.from_dict(scored_data_dict_mean)

    return df_mean


def calculate_pssm_aucs(
    model: pl.LightningModule,
    model_type: str,
    df_mean_val: pd.DataFrame,
    fp_pssm: str,
    batch_size: int,
    output_dir: str,
) -> Tuple[int, int]:
    """
    Evaluate PSSM scores, save the results, and calculate PR and ROC AUCs.

    This function performs the following steps:
    1. Randomly samples 10,000 examples from the validation scores if the dataset is larger.
    2. Evaluates PSSM scores from the provided file path.
    3. Saves the evaluated PSSM scores to 'pssm_scores.csv' in the specified directory.
    4. Processes and plots Precision-Recall (PR) curves for validation and PSSM-generated data.
    5. Processes and plots Receiver Operating Characteristic (ROC) curves for validation and PSSM-generated data.
    6. Returns the PR and ROC AUC scores.

    Parameters
    ----------
        - model : pl.LightningModule
            The model used to evaluate the PSSM scores.
        - model_type : str
            The type of model being used. Possible values are 'VH', 'VHH', 'VKappa', 'VLambda'.
        - df_mean_val : pd.DataFrame
            A DataFrame containing the mean validation scores.
        - fp_pssm : str
            File path to the PSSM data in FASTA format.
        - batch_size : int
            Batch size for loading the PSSM data.
        - output_dir : str
            The directory where the results will be saved.

    Returns
    -------
    tuple
        A tuple containing the PR AUC scores and ROC AUC scores.
    """

    # Random sample 10k examples from validation scores
    if len(df_mean_val) > 10000:
        df_mean_val = df_mean_val.sample(n=10000, random_state=11)

    # Evaluate PSSM scores from the provided file path and save the results in 'pssm_scores.csv' within the specified directory.
    df_mean_pssm = evaluate_pssm(model, model_type, fp_pssm, batch_size)
    df_mean_pssm.to_csv(f"{output_dir}/pssm_scores.csv")

    pr_aucs = process_PR(
        dataframes=[df_mean_val, df_mean_pssm],
        labels=["Validation", "PSSM-generated"],
        output_filepath=f"{output_dir}/PR_val_pssm.png",
        title="PR Validation-PSSM generated",
    )

    roc_aucs = process_ROC(
        dataframes=[df_mean_val, df_mean_pssm],
        labels=["Validation", "PSSM-generated"],
        output_filepath=f"{output_dir}/ROC_val_pssm.png",
        title="ROC Validation-PSSM generated",
    )

    return pr_aucs, roc_aucs
