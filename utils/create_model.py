
from src import diff_configs
from arch.god_dynamight import god_dynamight,god_dynamight_cond, god_dynamight_cond_RL


def create_dynamight_model(config):
    noise_observed = config.get("noise_observed", False)

    if noise_observed:
        model = god_dynamight_cond_RL(
            **getattr(diff_configs, config["diffusion_config"]),
            freq=config["freq"],
            use_features=config["use_features"],
            use_lags=config["use_lags"],
            normalization=config["normalization"],
            context_length=config["context_length"],
            prediction_length=config["prediction_length"],
            lr=config["lr"],
            init_skip=config["init_skip"],
            noise_observed=noise_observed,
        ) 
        # model = god_dynamight_cond(
        #     **getattr(diff_configs, config["diffusion_config"]),
        #     freq=config["freq"],
        #     use_features=config["use_features"],
        #     use_lags=config["use_lags"],
        #     normalization=config["normalization"],
        #     context_length=config["context_length"],
        #     prediction_length=config["prediction_length"],
        #     lr=config["lr"],
        #     init_skip=config["init_skip"],
        #     noise_observed=noise_observed,
        # ) 
    
    else:   
        model = god_dynamight(
            **getattr(diff_configs, config["diffusion_config"]),
            freq=config["freq"],
            use_features=config["use_features"],
            use_lags=config["use_lags"],
            normalization=config["normalization"],
            context_length=config["context_length"],
            prediction_length=config["prediction_length"],
            lr=config["lr"],
            init_skip=config["init_skip"],
            num_components=config["num_components"],
        )
    model.to(config["device"])
    return model


# def create_model(config):
#     model = TSDiff(
#         **getattr(diff_configs, config["diffusion_config"]),
#         freq=config["freq"],
#         use_features=config["use_features"],
#         use_lags=config["use_lags"],
#         normalization=config["normalization"],
#         context_length=config["context_length"],
#         prediction_length=config["prediction_length"],
#         lr=config["lr"],
#         init_skip=config["init_skip"],
#     )
#     model.to(config["device"])
#     return model
