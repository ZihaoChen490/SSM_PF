# exp/Timegrad/config.py
import torch
import ml_collections


def get_default_configs() -> ml_collections.ConfigDict:
    """
    Everything you might want to tune for TimeGrad goes in here.
    """
    config = ml_collections.ConfigDict()
    # -----------------------------------------------------------------------------
    # Experiment / device
    # -----------------------------------------------------------------------------
    config.seed    = 42
    config.device  = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")

    # -----------------------------------------------------------------------------
    # Model architecture
    # -----------------------------------------------------------------------------
    config.input_size          = 1484        # number of input channels (univariate default)
    config.num_layers          = 2        # RNN layers
    config.cell_type           = "GRU"    # "GRU" | "LSTM" | "RNN"
    config.hidden_size         = 40       # number of hidden units per layer
    config.dropout_rate        = 0.1

    # -----------------------------------------------------------------------------
    # Diffusion / time‐grad settings
    # -----------------------------------------------------------------------------
    config.diff_steps          = 100      # total diffusion timesteps
    config.modeling = modeling = ml_collections.ConfigDict()
    modeling.num_scales        = 100
    modeling.beta_min          = 0.01
    modeling.beta_max          = 15.0
    modeling.md_type           = "vpsde"  # "vp" | "subvpsde" | "vpsde"

    # -----------------------------------------------------------------------------
    # Data / batching
    # -----------------------------------------------------------------------------
    config.lags_seq            = [1, 4, 12, 24]
    config.prediction_length   = 96
    config.context_length      = 96
    config.freq                = "h"
    config.batch_size          = 32
    config.num_parallel_samples= 100
    config.conditioning_length = 0

    # -----------------------------------------------------------------------------
    # Optimizer / training schedule
    # -----------------------------------------------------------------------------
    config.learning_rate       = 1e-3
    config.weight_decay        = None
    config.reduce_mean         = True
    config.likelihood_weighting= False

    config.epochs              = 50
    config.num_batches_per_epoch = 100

    # -----------------------------------------------------------------------------
    # Sampling / evaluation
    # -----------------------------------------------------------------------------
    config.sampling = sampling = ml_collections.ConfigDict()
    sampling.method            = "reverse_diffusion"  # "ddpm" | "ddim" | "pc"
    sampling.corrector         = None                  # "langevin"
    sampling.n_steps_each      = 1
    sampling.noise_removal     = False
    sampling.probability_flow  = False

    # -----------------------------------------------------------------------------
    # I/O
    # -----------------------------------------------------------------------------
    config.train               = True
    config.save                = False
    config.checkpoint_path     = ""

    return config


#
# Electricity presets
#
def get_elec_ddpm_discrete_config() -> ml_collections.ConfigDict:
    cfg = get_default_configs()
    cfg.batch_size    = 64
    cfg.epochs        = 40
    cfg.diff_steps    = 200
    cfg.modeling.num_scales = 200
    cfg.modeling.beta_min   = 0.01
    cfg.modeling.beta_max   = 10.0
    cfg.modeling.md_type    = "vp"
    cfg.sampling.method     = "ddpm"
    cfg.sampling.corrector  = None
    cfg.train       = True
    cfg.save        = True
    cfg.scaling     = True
    cfg.checkpoint_path = "./temp/checkpoints/elec_ddpm_discrete.pth"
    return cfg


def get_elec_ddpm_cont_config() -> ml_collections.ConfigDict:
    cfg = get_elec_ddpm_discrete_config()
    # continuous‐time SDE
    cfg.modeling.md_type    = "vpsde"
    cfg.sampling.method     = "pc"
    cfg.sampling.corrector  = "langevin"
    cfg.checkpoint_path     = "./temp/checkpoints/elec_ddpm_continuous.pth"
    return cfg


#
# Traffic presets
#
def get_traffic_ddpm_discrete_config() -> ml_collections.ConfigDict:
    cfg = get_default_configs()
    cfg.batch_size    = 32
    cfg.epochs        = 100
    cfg.diff_steps    = 300
    cfg.modeling.num_scales = 300
    cfg.modeling.beta_min   = 0.005
    cfg.modeling.beta_max   = 20.0
    cfg.modeling.md_type    = "vp"
    cfg.sampling.method     = "ddpm"
    cfg.sampling.corrector  = None
    cfg.train       = True
    cfg.save        = True
    cfg.checkpoint_path = "./temp/checkpoints/traffic_ddpm_discrete.pth"
    return cfg


def get_traffic_ddpm_cont_config() -> ml_collections.ConfigDict:
    cfg = get_traffic_ddpm_discrete_config()
    cfg.modeling.md_type    = "vpsde"
    cfg.sampling.method     = "pc"
    cfg.sampling.corrector  = "langevin"
    cfg.checkpoint_path     = "./temp/checkpoints/traffic_ddpm_cont.pth"
    return cfg


#
# Top‐level selector
#
def get_configs(dataset: str, name: str) -> ml_collections.ConfigDict:
    """
    Dispatch table: dataset in { "elec", "traffic" },
    name in { "ddpm_d", "ddpm_c" }.
    """
    elec_dict = {
        "ddpm_d": get_elec_ddpm_discrete_config,
        "ddpm_c": get_elec_ddpm_cont_config,
    }
    traffic_dict = {
        "ddpm_d": get_traffic_ddpm_discrete_config,
        "ddpm_c": get_traffic_ddpm_cont_config,
    }

    lookup = {
        "elec":    elec_dict,
        "traffic": traffic_dict,
    }

    if dataset not in lookup or name not in lookup[dataset]:
        raise ValueError(f"Unknown dataset={dataset} name={name}")

    return lookup[dataset][name]()
