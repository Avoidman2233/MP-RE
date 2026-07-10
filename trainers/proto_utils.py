import torch
import json

TEMPLATE_FILES = {
    "OxfordPets": "pets_prompts_full.json", "OxfordFlowers": "flower_prompts_full.json",
    "FGVCAircraft": "airplane_prompts_full.json", "StanfordCars": "cars_prompts_full.json",
    "Food101": "food_prompts_full.json", "SUN397": "sun_prompts_full.json",
    "DescribableTextures": "texture_prompts_full.json", "EuroSAT": "eurosat_prompts_full.json",
    "UCF101": "ucf_prompts_full.json", "Caltech101": "cal_prompts_full.json",
    "ImageNet": "imagenet_prompts_full.json",
}


def _load_clip_to_cpu(cfg):
    from clip import clip
    backbone_name = cfg.MODEL.BACKBONE.NAME
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)
    try:
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None
    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu", weights_only=False)
    design_details = {"trainer": 'CoOp', "vision_depth": 0,
                      "language_depth": 0, "vision_ctx": 0, "language_ctx": 0}
    model = clip.build_model(state_dict or model.state_dict(), design_details)
    return model


def _load_gpt_descriptions(cfg, classnames, clip_model, ctx_dim, dtype):
    from clip import clip
    mp = cfg.TRAINER.MP_RE
    ds = cfg.DATASET.NAME
    tf = TEMPLATE_FILES.get(ds)
    if tf is None:
        return None

    with open(f"templates/{tf}", "r") as f:
        gpt_dict = json.load(f)

    classnames_fmt = [name.replace("_", " ") for name in classnames]
    tmp_clip = _load_clip_to_cpu(cfg).cuda()

    all_desc_features = []
    max_len = 0
    for name in classnames_fmt:
        descs = gpt_dict.get(name, [name])
        descs = descs[:mp.N_PROTO]
        tokens = clip.tokenize(descs).cuda()
        with torch.no_grad():
            feats = tmp_clip.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        all_desc_features.append(feats)
        max_len = max(max_len, feats.shape[0])

    del tmp_clip
    torch.cuda.empty_cache()

    padded = torch.zeros(len(classnames), max_len, ctx_dim, dtype=dtype)
    mask = torch.zeros(len(classnames), max_len, dtype=torch.bool)
    for i, feats in enumerate(all_desc_features):
        n = feats.shape[0]
        padded[i, :n] = feats
        mask[i, :n] = True

    return padded, mask
