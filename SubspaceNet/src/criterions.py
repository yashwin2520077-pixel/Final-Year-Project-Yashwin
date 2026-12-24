"""Subspace-Net
Details
----------
Name: criterions.py
Authors: D. H. Shmuel
Created: 01/10/21
Edited: 03/06/23

Purpose:
--------
The purpose of this script is to define and document several loss functions
(RMSPELoss and MSPELoss) and a helper function (permute_prediction) for
calculating the Root Mean Square Periodic Error (RMSPE) and Mean Square
Periodic Error (MSPE) between predicted values and target values.
"""

import numpy as np
import torch
import torch.nn as nn
from itertools import permutations

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def permute_prediction(prediction: torch.Tensor):
    """
    Generates all the available permutations of the given prediction tensor.
    """
    torch_perm_list = []

    for p in list(permutations(range(prediction.shape[0]), prediction.shape[0])):
        torch_perm_list.append(
            prediction.index_select(
                0,
                torch.tensor(list(p), dtype=torch.int64).to(device)
            )
        )

    predictions = torch.stack(torch_perm_list, dim=0)
    return predictions


class RMSPELoss(nn.Module):
    """
    Root Mean Square Periodic Error (RMSPE) loss function.
    """

    def __init__(self):
        super(RMSPELoss, self).__init__()

    def forward(self, doa_predictions: torch.Tensor, doa: torch.Tensor):
        """
        Compute RMSPE loss.

        The minimum RMSPE over all possible source permutations is selected
        separately for each sample, and then the batch values are summed.
        """

        rmspe = []

        for iter in range(doa_predictions.shape[0]):
            rmspe_list = []

            batch_predictions = doa_predictions[iter].to(device)
            targets = doa[iter].to(device)

            prediction_perm = permute_prediction(batch_predictions).to(device)

            for prediction in prediction_perm:
                # Calculate periodic error
                error = (((prediction - targets) + (np.pi / 2)) % np.pi) - np.pi / 2

                # Calculate RMSPE over all sources
                rmspe_val = (1 / np.sqrt(len(targets))) * torch.linalg.norm(error)
                rmspe_list.append(rmspe_val)

            rmspe_tensor = torch.stack(rmspe_list, dim=0)

            # Choose minimum RMSPE among source permutations
            rmspe_min = torch.min(rmspe_tensor)
            rmspe.append(rmspe_min)

        # Keep original official behavior: sum over batch
        result = torch.sum(torch.stack(rmspe, dim=0))
        return result


class MSPELoss(nn.Module):
    """
    Mean Square Periodic Error (MSPE) loss function.
    """

    def __init__(self):
        super(MSPELoss, self).__init__()

    def forward(self, doa_predictions: torch.Tensor, doa: torch.Tensor):
        """
        Compute MSPE loss.

        The minimum MSPE over all possible source permutations is selected
        separately for each sample, and then the batch values are summed.
        """

        rmspe = []

        for iter in range(doa_predictions.shape[0]):
            rmspe_list = []

            batch_predictions = doa_predictions[iter].to(device)
            targets = doa[iter].to(device)

            prediction_perm = permute_prediction(batch_predictions).to(device)

            for prediction in prediction_perm:
                # Calculate periodic error
                error = (((prediction - targets) + (np.pi / 2)) % np.pi) - np.pi / 2

                # Calculate MSE over all sources
                rmspe_val = (1 / len(targets)) * (torch.linalg.norm(error) ** 2)
                rmspe_list.append(rmspe_val)

            rmspe_tensor = torch.stack(rmspe_list, dim=0)

            # Choose minimum MSPE among source permutations
            rmspe_min = torch.min(rmspe_tensor)
            rmspe.append(rmspe_min)

        result = torch.sum(torch.stack(rmspe, dim=0))
        return result


def RMSPE(doa_predictions: np.ndarray, doa: np.ndarray):
    """
    Calculate RMSPE for numpy arrays.
    """

    rmspe_list = []

    for p in list(permutations(doa_predictions, len(doa_predictions))):
        p = np.array(p)
        doa = np.array(doa)

        error = (((p - doa) * np.pi / 180) + np.pi / 2) % np.pi - np.pi / 2

        rmspe_val = (1 / np.sqrt(len(p))) * np.linalg.norm(error)
        rmspe_list.append(rmspe_val)

    return np.min(rmspe_list)


def MSPE(doa_predictions: np.ndarray, doa: np.ndarray):
    """
    Calculate MSPE for numpy arrays.
    """

    rmspe_list = []

    for p in list(permutations(doa_predictions, len(doa_predictions))):
        p = np.array(p)
        doa = np.array(doa)

        error = (((p - doa) * np.pi / 180) + np.pi / 2) % np.pi - np.pi / 2

        rmspe_val = (1 / len(p)) * (np.linalg.norm(error) ** 2)
        rmspe_list.append(rmspe_val)

    return np.min(rmspe_list)


def set_criterions(criterion_name: str):
    """
    Set the loss criteria based on the criterion name.
    """

    if criterion_name.startswith("rmse"):
        criterion = RMSPELoss()
        subspace_criterion = RMSPE

    elif criterion_name.startswith("mse"):
        criterion = MSPELoss()
        subspace_criterion = MSPE

    else:
        raise Exception(
            "criterions.set_criterions: Criterion "
            + criterion_name
            + " is not defined"
        )

    print("Loss measure = " + criterion_name)
    return criterion, subspace_criterion


if __name__ == "__main__":
    prediction = torch.tensor([1, 2, 3])
    print(permute_prediction(prediction))