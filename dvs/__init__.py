from .smolmamba import VisionSmolMamba


def _smolmamba_config(config):
    if hasattr(config.MODEL, "SMOLMAMBA"):
        return config.MODEL.SMOLMAMBA
    return config.MODEL.VSSM


def build_smolmamba_model(config, **kwargs):
    model_type = config.MODEL.TYPE.lower()
    if model_type not in ["smolmamba", "vssm"]:
        raise ValueError(f"Unsupported model type: {config.MODEL.TYPE}")

    model_cfg = _smolmamba_config(config)
    return VisionSmolMamba(
        patch_size=model_cfg.PATCH_SIZE,
        in_chans=model_cfg.IN_CHANS,
        num_classes=config.MODEL.NUM_CLASSES,
        depths=model_cfg.DEPTHS,
        dims=model_cfg.EMBED_DIM,
        ssm_d_state=model_cfg.SSM_D_STATE,
        ssm_ratio=model_cfg.SSM_RATIO,
        ssm_rank_ratio=model_cfg.SSM_RANK_RATIO,
        ssm_dt_rank=("auto" if model_cfg.SSM_DT_RANK == "auto" else int(model_cfg.SSM_DT_RANK)),
        ssm_act_layer=model_cfg.SSM_ACT_LAYER,
        ssm_conv=model_cfg.SSM_CONV,
        ssm_conv_bias=model_cfg.SSM_CONV_BIAS,
        ssm_drop_rate=model_cfg.SSM_DROP_RATE,
        ssm_init=model_cfg.SSM_INIT,
        forward_type=model_cfg.SSM_FORWARDTYPE,
        mlp_ratio=model_cfg.MLP_RATIO,
        mlp_act_layer=model_cfg.MLP_ACT_LAYER,
        mlp_drop_rate=model_cfg.MLP_DROP_RATE,
        drop_path_rate=config.MODEL.DROP_PATH_RATE,
        patch_norm=model_cfg.PATCH_NORM,
        norm_layer=model_cfg.NORM_LAYER,
        downsample_version=model_cfg.DOWNSAMPLE,
        patchembed_version=model_cfg.PATCHEMBED,
        gmlp=model_cfg.GMLP,
        use_checkpoint=config.TRAIN.USE_CHECKPOINT,
        posembed=model_cfg.POSEMBED,
        imgsize=config.DATA.IMG_SIZE,
        T=model_cfg.T,
        **kwargs,
    )


def build_model(config, is_pretrain=False):
    return build_smolmamba_model(config)
