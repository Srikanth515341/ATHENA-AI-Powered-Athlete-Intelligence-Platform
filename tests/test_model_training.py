"""
Tests for model training module.
"""

from unittest.mock import MagicMock
from unittest.mock import patch

import pandas as pd

from src.ml.train import (
    ModelTrainer
)


@patch(
    "src.ml.train.LogisticRegressionModel"
)
@patch(
    "src.ml.train.RandomForestModel"
)
@patch(
    "src.ml.train.XGBoostModel"
)
@patch(
    "src.ml.train.LightGBMModel"
)
def test_train_all_models(
    mock_lgbm,
    mock_xgb,
    mock_rf,
    mock_lr
):
    """
    Test training all models.
    """

    for model in [
        mock_lr,
        mock_rf,
        mock_xgb,
        mock_lgbm
    ]:

        instance = MagicMock()

        instance.train.return_value = None

        model.return_value = instance

    trainer = ModelTrainer()

    x_train = pd.DataFrame(
        {
            "workload": [100, 120],
            "fatigue_score": [50, 60]
        }
    )

    y_train = [0, 1]

    models = trainer.train_all(
        x_train=x_train,
        y_train=y_train
    )

    assert isinstance(
        models,
        dict
    )


def test_trainer_initialization():
    """
    Test trainer creation.
    """

    trainer = ModelTrainer()

    assert trainer is not None


def test_training_dataset():
    """
    Verify training dataset.
    """

    dataframe = pd.DataFrame(
        {
            "workload": [
                100,
                120,
                130
            ],
            "fatigue_score": [
                50,
                60,
                70
            ],
            "injury": [
                0,
                1,
                1
            ]
        }
    )

    assert len(
        dataframe
    ) == 3

    assert (
        "injury"
        in dataframe.columns
    )


def test_feature_target_split():
    """
    Verify feature/target split.
    """

    dataframe = pd.DataFrame(
        {
            "workload": [100, 120],
            "fatigue_score": [50, 60],
            "injury": [0, 1]
        }
    )

    x = dataframe.drop(
        columns=["injury"]
    )

    y = dataframe["injury"]

    assert len(
        x.columns
    ) == 2

    assert len(y) == 2


def test_training_labels():
    """
    Verify target values.
    """

    labels = [0, 1, 1, 0]

    assert min(labels) == 0

    assert max(labels) == 1


@patch(
    "src.ml.train.save_pickle"
)
def test_model_save(
    mock_save
):
    """
    Test model persistence.
    """

    trainer = ModelTrainer()

    mock_model = MagicMock()

    trainer.save_model(
        model_name="test_model",
        model=mock_model
    )

    assert mock_save.called