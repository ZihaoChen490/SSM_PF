# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import torch

def linear_beta_schedule(timesteps):
    beta_start = 0.0001
    beta_end = 0.1
    return torch.linspace(beta_start, beta_end, timesteps)

residual_block_s4_backbone = {
    "input_dim": 1,
    "hidden_dim": 128,
    "output_dim": 1,
    "step_emb": 128,
    "num_residual_blocks": 3,
    "residual_block": "s4",
}

residual_block_s4_backbone_smallv2 = {
    "input_dim": 1,
    "hidden_dim": 512,
    "output_dim": 1,
    "step_emb": 128,
    "num_residual_blocks": 3,
    "residual_block": "s4",
}

residual_block_s4_backbone_small = {
    "input_dim": 1,
    "hidden_dim": 64,
    "output_dim": 1,
    "step_emb": 128,
    "num_residual_blocks": 3,
    "residual_block": "s4",
}

residual_block_s4_backbone_small_dropout01 = {
    "input_dim": 1,
    "hidden_dim": 64,
    "output_dim": 1,
    "step_emb": 128,
    "num_residual_blocks": 3,
    "dropout": 0.1,
    "residual_block": "s4",
}

residual_block_s4_backbone_small_dropout02 = {
    "input_dim": 1,
    "hidden_dim": 64,
    "output_dim": 1,
    "step_emb": 128,
    "num_residual_blocks": 3,
    "dropout": 0.2,
    "residual_block": "s4",
}

residual_block_s4_backbone_small_dropout03 = {
    "input_dim": 1,
    "hidden_dim": 64,
    "output_dim": 1,
    "step_emb": 128,
    "num_residual_blocks": 3,
    "dropout": 0.3,
    "residual_block": "s4",
}

residual_block_s4_backbone_large = {
    "input_dim": 1,
    "hidden_dim": 128,
    "output_dim": 1,
    "step_emb": 128,
    "num_residual_blocks": 18,
    "residual_block": "s4",
}


diffusion_config = {
    "backbone_parameters": residual_block_s4_backbone,
    "timesteps": 15,
    "diffusion_scheduler": linear_beta_schedule,
}
diffusion_small_config = {
    "backbone_parameters": residual_block_s4_backbone_small,
    "timesteps": 15,
    "diffusion_scheduler": linear_beta_schedule,
}

diffusion_small_configv2 = {
    "backbone_parameters": residual_block_s4_backbone_smallv2,
    "timesteps": 15,
    "diffusion_scheduler": linear_beta_schedule,
}


diffusion_small_config_auto = {
    "backbone_parameters": residual_block_s4_backbone_smallv2,
    "timesteps": 8,
    "diffusion_scheduler": linear_beta_schedule,
}


diffusion_small_config_dropout = {
    "backbone_parameters": residual_block_s4_backbone_small_dropout01,
    "timesteps": 15,
    "diffusion_scheduler": linear_beta_schedule,
}

diffusion_small_config_dropout02 = {
    "backbone_parameters": residual_block_s4_backbone_small_dropout02,
    "timesteps": 15,
    "diffusion_scheduler": linear_beta_schedule,
}

diffusion_small_config_dropout03 = {
    "backbone_parameters": residual_block_s4_backbone_small_dropout03,
    "timesteps": 15,
    "diffusion_scheduler": linear_beta_schedule,
}

diffusion_large_config = {
    "backbone_parameters": residual_block_s4_backbone_large,
    "timesteps": 15,
    "diffusion_scheduler": linear_beta_schedule,
}




backbone_s4_default = {
    "input_dim": 1,
    "hidden_dim": 128,
    "output_dim": 1,
    "step_emb": 128,
    "num_residual_blocks": 6,
    "residual_block": "s4",
    "dropout": 0.0,
}

backbone_s4_smallv2 = {
    **backbone_s4_default,
    "hidden_dim": 512,
    "num_residual_blocks": 3,
}

backbone_s4_small = {
    **backbone_s4_default,
    "hidden_dim": 128,
    "num_residual_blocks": 3,
}

backbone_s4_small_dropout01 = {
    **backbone_s4_small,
    "dropout": 0.1,
}

backbone_s4_gaussian = {
    # reuse the small S4 config with dropout
    **backbone_s4_small_dropout01,
    # but override to use the same latent_dim name that GaussianEncoder expects:
    "latent_dim": 128,           # size of μ, logvar, z
    "step_emb": 32,             # time‐embedding dimension
    "num_features": 10,         # e.g. number of time covariates
    # you can leave residual_block/dropout/init_skip from backbone_s4_small_dropout01
}
# ─── TRANSFORMER “BACKBONE” (i.e. your pure‐Transformer encoder) ────────────────

backbone_transformer = {
    # these keys match the __init__ signature of TransformerEncoder,
    # not the S4‐backbone one:
    "input_dim": 1,
    "d_model": 128,
    "num_layers": 3,
    "nhead": 4,
    "dim_feedforward": 156,
    "latent_dim": 32,
    "dropout": 0.1,
}


# ─── MAP `encoder_type` → WHICH BACKBONE TO USE ────────────────────────────────

backbone_map = {
    "mixture":     backbone_s4_default,
    "dpvae":       backbone_s4_small,
    "transformer": backbone_transformer,
    "gaussian":    backbone_s4_gaussian,    # ← new

}

# ─── DEFAULT `encoder_kwargs` BY TYPE───

encoder_default_kwargs = {
    "mixture": {
        "num_components": 5,
    },
    "dpvae": {
        "num_components": 7,
        "stick_alpha":    1.0,
    },
    "transformer": {
        # we duplicate the same keys as in backbone_transformer above,
        # because TransformerEncoder.__init__ expects them:
        "d_model":          128,
        "num_layers":       3,
        "nhead":            4,
        "dim_feedforward":  156,
        "latent_dim":       32,
        "dropout":          0.1,
    },
    "gaussian": {
        # no extra args: GaussianEncoder will only use its backbone args
    },
}