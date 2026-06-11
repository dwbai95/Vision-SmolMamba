# --------------------------------------------------------
# Modified by $@#Anonymous#@$
# --------------------------------------------------------
# SmolMamba
# Copyright (c) 2021 Microsoft
# Licensed under The MIT License [see LICENSE for details]
# Written by Ze Liu
# --------------------------------------------------------

from functools import partial
from torch import optim as optim


def build_optimizer(config, model, logger, simmim=False, is_pretrain=False, use_sam=False, sam_rho=0.05, sam_adaptive=False, **kwargs):
    """
    Build optimizer, set weight decay of normalization to 0 by default.
    Optionally wraps the base optimizer with SAM.
    """
    logger.info(f"==============> building optimizer {config.TRAIN.OPTIMIZER.NAME}....................")
    skip = {}
    skip_keywords = {}
    if hasattr(model, 'no_weight_decay'):
        skip = model.no_weight_decay()
    if hasattr(model, 'no_weight_decay_keywords'):
        skip_keywords = model.no_weight_decay_keywords()
        
    # --- Parameter Grouping Logic (Keep as is) ---
    if simmim:
        # Your SimMIM specific parameter grouping
        if is_pretrain:
            parameters = get_pretrain_param_groups(model, skip, skip_keywords)
        else:
            # Your fine-tuning parameter grouping
            depths = config.MODEL.SWIN.DEPTHS if config.MODEL.TYPE == 'swin' else config.MODEL.SWINV2.DEPTHS
            num_layers = sum(depths)
            get_layer_func = partial(get_swin_layer, num_layers=num_layers + 2, depths=depths)
            scales = list(config.TRAIN.LAYER_DECAY ** i for i in reversed(range(num_layers + 2)))
            parameters = get_finetune_param_groups(model, config.TRAIN.BASE_LR, config.TRAIN.WEIGHT_DECAY, get_layer_func, scales, skip, skip_keywords)
    else:
        # Standard parameter grouping with weight decay separation
        parameters, no_decay_names = set_weight_decay(model, skip, skip_keywords)
        logger.info(f"No weight decay list: {no_decay_names}")
    # --- End Parameter Grouping ---

    # --- Determine Base Optimizer Class and Arguments ---
    opt_lower = config.TRAIN.OPTIMIZER.NAME.lower()
    base_optimizer_class = None
    optimizer_kwargs = {} # Arguments specific to the base optimizer

    if opt_lower == 'sgd':
        base_optimizer_class = optim.SGD
        optimizer_kwargs = dict(
            lr=config.TRAIN.BASE_LR, 
            momentum=config.TRAIN.OPTIMIZER.MOMENTUM, 
            nesterov=True,
            weight_decay=config.TRAIN.WEIGHT_DECAY # Note: set_weight_decay overrides this for specific groups
        )
    elif opt_lower == 'adamw':
        base_optimizer_class = optim.AdamW
        optimizer_kwargs = dict(
            lr=config.TRAIN.BASE_LR, 
            eps=config.TRAIN.OPTIMIZER.EPS, 
            betas=config.TRAIN.OPTIMIZER.BETAS,
            weight_decay=config.TRAIN.WEIGHT_DECAY # Note: set_weight_decay overrides this for specific groups
        )
    else:
        raise NotImplementedError(f"Optimizer {config.TRAIN.OPTIMIZER.NAME} not implemented.")
    # --- End Base Optimizer Determination ---

    # --- Create the Final Optimizer (Potentially Wrapped by SAM) ---
    if use_sam:
        from sam import SAM

        logger.info(f"Using SAM optimizer with rho={sam_rho}, adaptive={sam_adaptive}")
        # Pass parameters, the base class, SAM args, and base optimizer args
        optimizer = SAM(
            params=parameters, 
            base_optimizer=base_optimizer_class, 
            rho=sam_rho,
            adaptive=sam_adaptive,
            **optimizer_kwargs # Pass base optimizer args like lr, betas, etc.
        )
    else:
        # Create the base optimizer directly if not using SAM
        optimizer = base_optimizer_class(parameters, **optimizer_kwargs)
    # --- End Optimizer Creation ---

    return optimizer


def set_weight_decay(model, skip_list=(), skip_keywords=()):
    has_decay = []
    no_decay = []
    no_decay_names = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue  # frozen weights
        if len(param.shape) == 1 or name.endswith(".bias") or (name in skip_list) or \
                check_keywords_in_name(name, skip_keywords):
            no_decay.append(param)
            no_decay_names.append(name)
            # print(f"{name} has no weight decay")
        else:
            has_decay.append(param)
    return [{'params': has_decay},
            {'params': no_decay, 'weight_decay': 0.}], no_decay_names 


def check_keywords_in_name(name, keywords=()):
    isin = False
    for keyword in keywords:
        if keyword in name:
            isin = True
    return isin


# ==========================
# for mim, currently not used, and may have bugs...

def build_optimizer_swimmim(config, model, logger, simmim=True, is_pretrain=False):
    """
    Build optimizer, set weight decay of normalization to 0 by default.
    """
    skip = {}
    skip_keywords = {}
    if hasattr(model, 'no_weight_decay'):
        skip = model.no_weight_decay()
    if hasattr(model, 'no_weight_decay_keywords'):
        skip_keywords = model.no_weight_decay_keywords()
    if is_pretrain:
        parameters = get_pretrain_param_groups(model, skip, skip_keywords)
    else:
        depths = config.MODEL.SWIN.DEPTHS if config.MODEL.TYPE == 'swin' else config.MODEL.SWINV2.DEPTHS
        num_layers = sum(depths)
        get_layer_func = partial(get_swin_layer, num_layers=num_layers + 2, depths=depths)
        scales = list(config.TRAIN.LAYER_DECAY ** i for i in reversed(range(num_layers + 2)))
        parameters = get_finetune_param_groups(model, config.TRAIN.BASE_LR, config.TRAIN.WEIGHT_DECAY, get_layer_func, scales, skip, skip_keywords)

    opt_lower = config.TRAIN.OPTIMIZER.NAME.lower()
    optimizer = None
    if opt_lower == 'sgd':
        optimizer = optim.SGD(parameters, momentum=config.TRAIN.OPTIMIZER.MOMENTUM, nesterov=True,
                              lr=config.TRAIN.BASE_LR, weight_decay=config.TRAIN.WEIGHT_DECAY)
    elif opt_lower == 'adamw':
        optimizer = optim.AdamW(parameters, eps=config.TRAIN.OPTIMIZER.EPS, betas=config.TRAIN.OPTIMIZER.BETAS,
                                lr=config.TRAIN.BASE_LR, weight_decay=config.TRAIN.WEIGHT_DECAY)
    else:
        raise NotImplementedError

    return optimizer


def get_pretrain_param_groups(model, skip_list=(), skip_keywords=()):
    has_decay = []
    no_decay = []
    has_decay_name = []
    no_decay_name = []
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if len(param.shape) == 1 or name.endswith(".bias") or (name in skip_list) or \
                check_keywords_in_name(name, skip_keywords):
            no_decay.append(param)
            no_decay_name.append(name)
        else:
            has_decay.append(param)
            has_decay_name.append(name)
    return [{'params': has_decay},
            {'params': no_decay, 'weight_decay': 0.}]


def get_swin_layer(name, num_layers, depths):
    if name in ("mask_token"):
        return 0
    elif name.startswith("patch_embed"):
        return 0
    elif name.startswith("layers"):
        layer_id = int(name.split('.')[1])
        block_id = name.split('.')[3]
        if block_id == 'reduction' or block_id == 'norm':
            return sum(depths[:layer_id + 1])
        layer_id = sum(depths[:layer_id]) + int(block_id)
        return layer_id + 1
    else:
        return num_layers - 1


def get_finetune_param_groups(model, lr, weight_decay, get_layer_func, scales, skip_list=(), skip_keywords=()):
    parameter_group_names = {}
    parameter_group_vars = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if len(param.shape) == 1 or name.endswith(".bias") or (name in skip_list) or \
                check_keywords_in_name(name, skip_keywords):
            group_name = "no_decay"
            this_weight_decay = 0.
        else:
            group_name = "decay"
            this_weight_decay = weight_decay
        if get_layer_func is not None:
            layer_id = get_layer_func(name)
            group_name = "layer_%d_%s" % (layer_id, group_name)
        else:
            layer_id = None

        if group_name not in parameter_group_names:
            if scales is not None:
                scale = scales[layer_id]
            else:
                scale = 1.

            parameter_group_names[group_name] = {
                "group_name": group_name,
                "weight_decay": this_weight_decay,
                "params": [],
                "lr": lr * scale,
                "lr_scale": scale,
            }
            parameter_group_vars[group_name] = {
                "group_name": group_name,
                "weight_decay": this_weight_decay,
                "params": [],
                "lr": lr * scale,
                "lr_scale": scale
            }

        parameter_group_vars[group_name]["params"].append(param)
        parameter_group_names[group_name]["params"].append(name)
    return list(parameter_group_vars.values())
