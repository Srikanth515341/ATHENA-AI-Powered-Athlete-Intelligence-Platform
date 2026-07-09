"""
ATHENA Main Entry Point.

ATHENA:
AI-Powered Athlete Health, Training &
Injury Intelligence Platform

Supported Modes
---------------
- train
- predict
- explain
- causal
- dashboard

Examples
--------
python main.py --mode train

python main.py --mode predict

python main.py --mode explain

python main.py --mode causal

streamlit run main.py
"""

import argparse

from src.database.init_db import (
    initialize_database
)
from src.pipelines.training_pipeline import (
    TrainingPipeline
)
from src.pipelines.prediction_pipeline import (
    PredictionPipeline
)
from src.pipelines.causal_pipeline import (
    CausalPipeline
)
from src.utils.logger import (
    get_logger
)


LOGGER = get_logger(__name__)


def run_train():
    """
    Training workflow.
    """

    LOGGER.info(
        "Training mode selected"
    )

    pipeline = TrainingPipeline()

    pipeline.run()


def run_predict():
    """
    Prediction workflow.
    """

    LOGGER.info(
        "Prediction mode selected"
    )

    pipeline = PredictionPipeline()

    pipeline.run()


def run_explain():
    """
    Explainability workflow.

    Placeholder until model
    integration is completed.
    """

    LOGGER.info(
        "Explainability mode selected"
    )

    LOGGER.info(
        "Waiting for model integration"
    )


def run_causal():
    """
    Causal analysis workflow.

    Placeholder until dataset
    integration is completed.
    """

    LOGGER.info(
        "Causal mode selected"
    )

    pipeline = CausalPipeline()

    LOGGER.info(
        "Waiting for dataset integration"
    )

    return pipeline


def initialize():
    """
    Initialize ATHENA resources.
    """

    LOGGER.info(
        "Initializing ATHENA"
    )

    initialize_database()

    LOGGER.info(
        "Initialization complete"
    )


def parse_arguments():
    """
    Parse command line arguments.

    Returns
    -------
    argparse.Namespace
    """

    parser = argparse.ArgumentParser(
        description=(
            "ATHENA - AI-Powered Athlete "
            "Intelligence Platform"
        )
    )

    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=[
            "train",
            "predict",
            "explain",
            "causal",
            "init"
        ],
        help="Execution mode"
    )

    return parser.parse_args()


def main():
    """
    Main application entry point.
    """

    args = parse_arguments()

    if args.mode == "init":

        initialize()

    elif args.mode == "train":

        run_train()

    elif args.mode == "predict":

        run_predict()

    elif args.mode == "explain":

        run_explain()

    elif args.mode == "causal":

        run_causal()

    else:

        raise ValueError(
            f"Unsupported mode: {args.mode}"
        )


if __name__ == "__main__":

    main()