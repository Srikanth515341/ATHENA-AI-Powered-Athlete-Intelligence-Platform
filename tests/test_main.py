"""
Tests for application entry point.
"""

from unittest.mock import patch

import pytest

import main


@patch(
    "main.initialize_database"
)
def test_initialize(
    mock_initialize_database
):
    """
    Test application initialization.
    """

    main.initialize()

    mock_initialize_database.assert_called_once()


@patch(
    "main.TrainingPipeline"
)
def test_run_train(
    mock_training_pipeline
):
    """
    Test training mode.
    """

    pipeline_instance = (
        mock_training_pipeline.return_value
    )

    main.run_train()

    pipeline_instance.run.assert_called_once()


@patch(
    "main.PredictionPipeline"
)
def test_run_predict(
    mock_prediction_pipeline
):
    """
    Test prediction mode.
    """

    pipeline_instance = (
        mock_prediction_pipeline.return_value
    )

    main.run_predict()

    pipeline_instance.run.assert_called_once()


@patch(
    "main.CausalPipeline"
)
def test_run_causal(
    mock_causal_pipeline
):
    """
    Test causal mode.
    """

    pipeline_instance = (
        mock_causal_pipeline.return_value
    )

    result = main.run_causal()

    assert result == pipeline_instance


def test_run_explain():
    """
    Test explain mode.
    """

    result = main.run_explain()

    assert result is None


@patch(
    "main.parse_arguments"
)
@patch(
    "main.initialize"
)
def test_main_init_mode(
    mock_initialize,
    mock_parse_arguments
):
    """
    Test init mode execution.
    """

    mock_parse_arguments.return_value.mode = (
        "init"
    )

    main.main()

    mock_initialize.assert_called_once()


@patch(
    "main.parse_arguments"
)
@patch(
    "main.run_train"
)
def test_main_train_mode(
    mock_run_train,
    mock_parse_arguments
):
    """
    Test train mode execution.
    """

    mock_parse_arguments.return_value.mode = (
        "train"
    )

    main.main()

    mock_run_train.assert_called_once()


@patch(
    "main.parse_arguments"
)
@patch(
    "main.run_predict"
)
def test_main_predict_mode(
    mock_run_predict,
    mock_parse_arguments
):
    """
    Test predict mode execution.
    """

    mock_parse_arguments.return_value.mode = (
        "predict"
    )

    main.main()

    mock_run_predict.assert_called_once()


@patch(
    "main.parse_arguments"
)
@patch(
    "main.run_explain"
)
def test_main_explain_mode(
    mock_run_explain,
    mock_parse_arguments
):
    """
    Test explain mode execution.
    """

    mock_parse_arguments.return_value.mode = (
        "explain"
    )

    main.main()

    mock_run_explain.assert_called_once()


@patch(
    "main.parse_arguments"
)
@patch(
    "main.run_causal"
)
def test_main_causal_mode(
    mock_run_causal,
    mock_parse_arguments
):
    """
    Test causal mode execution.
    """

    mock_parse_arguments.return_value.mode = (
        "causal"
    )

    main.main()

    mock_run_causal.assert_called_once()


def test_argument_parser():
    """
    Test parser creation.
    """

    with patch(
        "sys.argv",
        [
            "main.py",
            "--mode",
            "train"
        ]
    ):
        args = main.parse_arguments()

        assert args.mode == "train"


def test_invalid_mode():
    """
    Verify unsupported mode handling.
    """

    with pytest.raises(
        SystemExit
    ):
        with patch(
            "sys.argv",
            [
                "main.py",
                "--mode",
                "invalid_mode"
            ]
        ):
            main.parse_arguments()