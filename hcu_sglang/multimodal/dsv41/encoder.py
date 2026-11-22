from __future__ import annotations

from functools import partial


def num_image_tokens(height, width):
    if int(height) != height or int(width) != width or height <= 0 or width <= 0:
        raise ValueError("V4.1 image grids require positive integer height and width")
    return int(height) * (int(width) + 1) + 2


def supports_mm(config):
    return (
        config.model_type == "deepseek_v41"
        and not getattr(config, "language_model_only", False)
        and (config.vision_n_layers > 0 or getattr(config, "language_only", False))
    )


def validate_roles(config):
    encoder = bool(getattr(config, "encoder_only", False))
    language = bool(getattr(config, "language_only", False))
    if encoder and language:
        raise ValueError("Cannot combine encoder-only and language-only")
    if encoder or language:
        if config.model_type != "deepseek_v41" or getattr(config, "language_model_only", False):
            raise ValueError("V4.1 EPD requires a multimodal deepseek_v41 checkpoint")
        if encoder and config.vision_n_layers <= 0:
            raise ValueError("V4.1 encoder-only requires vision_n_layers > 0")
    return encoder, language


def patchify_image(image, config, use_gpu_preprocessing=False):
    from sglang.srt.multimodal import deepseek_v41_image_processing as native
    from sglang.srt.runtime_context import get_mm

    policy = get_mm()
    if (
        policy.image_processor_backend != "pil"
        and not policy.disable_fast_image_processor
        and use_gpu_preprocessing
    ):
        feature, plan, height, width = native.prepare_image_gpu(image, config)
        return feature, {
            "n_vit_h": plan["height"] // plan["patch_size"],
            "n_vit_w": plan["width"] // plan["patch_size"],
            native.GPU_PLAN_KEY: plan,
        }, height, width
    processor = native.patchify_image
    if policy.image_processor_backend == "auto" and not policy.disable_fast_image_processor:
        from sglang.srt.rust_extensions import load_rust_extension

        try:
            extension = load_rust_extension("sglang.srt.rust_extensions._multimodal")
            processor = partial(native.patchify_image_rust, resize_patchify=extension.dsv41.resize_patchify)
        except (ImportError, OSError, RuntimeError, AttributeError):
            processor = native.patchify_image
    feature, h, w, height, width = processor(image, config)
    return feature, {"n_vit_h": int(h), "n_vit_w": int(w)}, height, width


def preprocess_mm_for_encoder(
    self, mm_data, modality, mm_process_config, *, image_processor=None,
    use_gpu_preprocessing=False,
):
    import torch
    from sglang.srt.managers.schedule_batch import Modality, MultimodalDataItem
    from sglang.srt.multimodal.encoder_preprocessing import EncoderPreprocessOutput, hash_raw_encoder_item

    if modality != Modality.IMAGE:
        raise ValueError("V4.1 encoder supports images only")
    items, grids, sizes = [], [], []
    for image in mm_data:
        feature, metadata, h, w = patchify_image(image, self.config, use_gpu_preprocessing)
        num_image_tokens(h, w)
        item = MultimodalDataItem(modality=Modality.IMAGE, feature=feature, model_specific_data=metadata)
        item.set_hash(hash_raw_encoder_item(image))
        items.append(item)
        grids.append((int(h), int(w)))
        sizes.append(metadata["n_vit_h"] * metadata["n_vit_w"])
    return EncoderPreprocessOutput(
        {"pixel_values": [item.feature for item in items], "grid_thws": torch.tensor(grids, dtype=torch.int64)},
        mm_items=items, item_sizes=sizes,
    )


def get_image_feature(self, items):
    import torch
    from sglang.srt.multimodal.deepseek_v41_image_processing import GPU_PLAN_KEY, materialize_image_gpu

    spans = []
    for item in items:
        precomputed = getattr(item, "precomputed_embeddings", None)
        if precomputed is not None:
            spans.append(precomputed)
            continue
        if self.vision is None:
            raise ValueError("V4.1 language-only image input requires encoder embeddings")
        device, dtype = self.image_start.device, self.image_start.dtype
        item.reconstruct(device.index)
        h, w = int(item.n_vit_h), int(item.n_vit_w)
        pixels = torch.as_tensor(item.feature, device=device)
        plan = item.model_specific_data.get(GPU_PLAN_KEY)
        patches = materialize_image_gpu(pixels, plan).to(dtype) if plan is not None else pixels.to(dtype)
        features = self.aligner(self.vision(patches, h, w), h, w)
        ratio = self.config.vision_downsample_ratio
        height, width = (h + ratio - 1) // ratio, (w + ratio - 1) // ratio
        rows = features.to(dtype).reshape(height, width, self.config.hidden_size)
        newline = self.image_newline.expand(height, 1, -1)
        span = torch.cat((self.image_start[None], torch.cat((rows, newline), dim=1).flatten(0, 1), self.image_end[None]))
        if span.shape[0] != num_image_tokens(height, width):
            raise ValueError("V4.1 image span shape mismatch")
        spans.append(span)
    if getattr(self, "encoder_only", False):
        if not spans:
            return self.image_start.new_empty((0, self.config.hidden_size))
        return torch.cat(spans, dim=0)
    return spans


def load_encoder_weights(self, weights):
    from sglang.srt.model_loader.weight_utils import default_weight_loader

    params = dict(self.named_parameters())
    loaded = set()
    for name, value in weights:
        name = self.remap_weight_name_to_dpsk_hf_format(name, is_nextn=False, num_hidden_layers=self.config.num_hidden_layers)
        if not name.startswith(("vision.", "aligner.", "image_")):
            continue
        if name not in params:
            raise ValueError(f"Unexpected V4.1 encoder weight: {name}")
        parameter = params[name]
        getattr(parameter, "weight_loader", default_weight_loader)(parameter, value)
        loaded.add(name)
    missing = set(params) - loaded
    if missing:
        raise ValueError(f"Missing V4.1 encoder weights: {sorted(missing)}")


def prepare_mm_embeddings(self, input_ids, forward_batch):
    from sglang.srt.managers.mm_utils import _embed_mm_inputs_with_split
    from hcu_sglang.disagg.encoder_pool import release_consumed_pool_slots

    inputs = [item for item in forward_batch.mm_inputs if item is not None]
    prefixes = [prefix for prefix, item in zip(forward_batch.extend_prefix_lens_cpu, forward_batch.mm_inputs) if item is not None]
    lengths = [length for length, item in zip(forward_batch.extend_seq_lens_cpu, forward_batch.mm_inputs) if item is not None]
    succeeded = False
    try:
        result, _ = _embed_mm_inputs_with_split(
            mm_inputs_list=inputs, extend_prefix_lens=prefixes,
            extend_seq_lens=lengths, input_ids=input_ids.clone(),
            forward_batch=forward_batch, input_embedding=self.get_input_embeddings(), multimodal_model=self,
        )
        succeeded = True
    finally:
        release_consumed_pool_slots(inputs, prefixes, lengths, allow_release=succeeded)
    forward_batch.mm_input_embeds = result
    return result
