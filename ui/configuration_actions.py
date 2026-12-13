from transcription.configuration import Configuration


# TODO: implement saving & removing configuration
def save_configuration(cfg: Configuration):
    config = {
        "Model": cfg.modelName,
        "Batch Size": cfg.batchSize,
        "Data Type": cfg.dataType,
    }
    return config


def load_config():
    pass


def delete_config():
    pass
