from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
import torch
from torch.optim import AdamW

from src.audio import CLIP_SECONDS, load_audio
from src.deep_learning.beats.beats_classifier import BEATsClassifier, FullBEATsClassifier
from src.deep_learning.beats.beats_encoder import CHECKPOINT_NAME, UPSTREAM_REVISION, BEATsEncoder, waveform_input
from src.deep_learning.common import (
    best_epoch, cache_signature, class_ids, evaluate, fit, load_model, loader,
    measure_latency, output_curve, reset_peak, resources, save_model, sync,
    write_json, write_predictions,
)


def waveform_batches(root, rows, labels, args, device, *, shuffle=False):
    def decode(row):
        return waveform_input(load_audio(root / row["path"]))

    with ThreadPoolExecutor(max_workers=args.audio_workers) as pool:
        waveforms, masks = zip(*pool.map(decode, rows))
    values = torch.from_numpy(np.stack(waveforms)), torch.from_numpy(np.stack(masks))
    return loader(values, class_ids(rows, labels), args.full_batch_size, device,
                  args.seed if shuffle else None)


def run_full(root, args, device, rows):
    """Compare end-to-end encoder updates with the existing final-block experiment."""
    use_amp = args.amp
    if use_amp and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("全参数微调的 --amp 要求支持 BF16 的 CUDA 显卡。")
    directory = root / "models" / "beats"
    labels = sorted({row["label"] for row in rows["train"]})
    split_signature = cache_signature(root, "beats-splits-v1")
    encoder = BEATsEncoder(directory / CHECKPOINT_NAME)
    frozen_head = load_model(directory / "beats_frozen.pth")
    if (frozen_head["labels"] != labels or frozen_head.get("split_signature") != split_signature
            or frozen_head.get("source_sha256") != encoder.checkpoint_sha256):
        raise ValueError("冻结分类头的标签、数据划分或预训练权重与全参数实验不一致。")
    head = BEATsClassifier(encoder.embedding_dim, len(labels))
    head.load_state_dict(frozen_head["model"])
    # Keep every encoder layer active on each optimizer update.
    encoder.backbone.encoder.layerdrop = 0.0
    model = FullBEATsClassifier(encoder.backbone, head).requires_grad_(True).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    optimizer = AdamW([
        {"params": model.backbone.parameters(), "lr": args.backbone_learning_rate},
        {"params": head.parameters(), "lr": args.partial_head_learning_rate},
    ], weight_decay=1e-3)
    parameters_with_gradients = 0

    def check_gradients(_optimizer, _args, _kwargs):
        nonlocal parameters_with_gradients
        if not parameters_with_gradients:
            parameters_with_gradients = sum(
                parameter.numel() for parameter in model.parameters() if parameter.grad is not None
            )
            if parameters_with_gradients != parameter_count:
                raise RuntimeError("全参数微调首个更新未覆盖全部模型参数。")

    optimizer.register_step_pre_hook(check_gradients)
    print(
        f"beats_full: device={device} input={CLIP_SECONDS}s batch={args.full_batch_size} "
        f"precision={'bf16' if use_amp else 'fp32'} parameters={parameter_count} seed={args.seed}",
        flush=True,
    )
    started = perf_counter()
    train = waveform_batches(root, rows["train"], labels, args, device, shuffle=True)
    validation = waveform_batches(root, rows["val"], labels, args, device)
    preparation_seconds = perf_counter() - started
    reset_peak(device)
    state, curve, training_seconds = fit(
        model, train, validation, device, len(labels), optimizer,
        epochs=args.full_epochs, patience=args.full_patience, amp=use_amp,
        accumulation=args.accumulation, clip_grad=3.0,
    )
    if parameters_with_gradients != parameter_count:
        raise RuntimeError("未完成覆盖全部模型参数的优化器更新。")
    training_resources = resources(device)
    choice = best_epoch(curve)
    model.load_state_dict(state)
    del optimizer, train, validation
    # Open the held-out waveforms only after the validation checkpoint is selected.
    test_batches = waveform_batches(root, rows["test"], labels, args, device)
    sync(device)
    started = perf_counter()
    test = evaluate(model, test_batches, device, len(labels))
    sync(device)
    test_seconds = perf_counter() - started
    output = directory / "beats_full.pth"
    save_model(output, {
        "model": state,
        "labels": labels,
        "encoder_config": vars(encoder.backbone.cfg),
        "source_sha256": encoder.checkpoint_sha256,
        "split_signature": split_signature,
    })
    output_curve(root, "beats", "beats_full", curve)
    write_predictions(root, "beats_full", rows["test"], labels, test["predicted"], test["scores"])

    @torch.inference_mode()
    def predict(waveform):
        wave, mask = waveform_input(waveform)
        return model(torch.from_numpy(wave[None]).to(device),
                     torch.from_numpy(mask[None]).to(device)).softmax(dim=-1).max()

    waveforms = [load_audio(root / row["path"]) for row in rows["val"][:args.latency_samples]]
    latency = measure_latency(predict, waveforms, device)
    size = output.stat().st_size
    write_json(root / "results" / "experiments" / "beats_full.json", {
        "model": "beats_full",
        "strategy": "all_transformer_layers_and_head",
        "code_revision": UPSTREAM_REVISION,
        "checkpoint_sha256": encoder.checkpoint_sha256,
        "classification_head_initialization": "same_frozen_head_as_partial",
        "split_signature": split_signature,
        "input_seconds": CLIP_SECONDS,
        "layerdrop": 0.0,
        "seed": args.seed,
        "batch_size": args.full_batch_size,
        "effective_batch_size": args.full_batch_size * args.accumulation,
        "amp": use_amp,
        "precision": "bf16" if use_amp else "fp32",
        "epochs_completed": len(curve),
        "epochs_requested": args.full_epochs,
        "patience": args.full_patience,
        "learning_rates": [args.backbone_learning_rate, args.partial_head_learning_rate],
        "feature_preparation_seconds": preparation_seconds,
        "feature_preparation_scope": "decode_train_and_validation_waveforms",
        "training_seconds": training_seconds,
        "test_batch_seconds": test_seconds,
        "model_bytes": size,
        "task_weights_bytes": size,
        "trainable_parameters": parameter_count,
        "parameters_with_gradients": parameters_with_gradients,
        "test_accuracy": test["accuracy"],
        "test_macro_f1": test["macro_f1"],
        "test_loss": test["loss"],
        "inference_scope": "batch size 1, decoded validation waveform to class score",
        "best_epoch": choice,
        **training_resources,
        **latency,
    })
    print(f"beats_full: test_accuracy={test['accuracy']:.4f} "
          f"test_macro_f1={test['macro_f1']:.4f}", flush=True)
    return choice
