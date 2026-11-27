def retrain_latest_models(training_data, batch="incoming"):
    """Retrain all latest models using data already prepared by #14."""

    from Training.train import train_all

    return train_all(
        batch=batch,
        prepared_data=training_data
    )