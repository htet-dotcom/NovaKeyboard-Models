#!/usr/bin/env python3
"""
Export freococo/MyanmarTranslator-210M-Pro (Apache-2.0) to INT8 ONNX artifacts
for Nova Keyboard's offline Android translator (`OfflineMyanmarTranslator`).

Outputs (written to --output-dir):
  - encoder_int8.onnx       (input_ids [1, S] int64 -> encoder_hidden_states [1, S, D] float32)
  - decoder_int8.onnx       (decoder_input_ids [1, T] int64, encoder_hidden_states [1, S, D] float32 -> logits [1, T, V] float32)
  - vocab.tsv               (SentencePiece unigram vocab: piece<TAB>score<TAB>type)
  - translator_meta.json    (model config, special token IDs, exact byte sizes & SHA-256 checksums)
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys

import torch
import torch.nn as nn
from huggingface_hub import snapshot_download
from onnxruntime.quantization import QuantType, quantize_dynamic
from safetensors.torch import load_file as load_safetensors
import sentencepiece as spm
from transformers import AutoModel, AutoModelForSeq2SeqLM


MODEL_ID = "freococo/MyanmarTranslator-210M-Pro"


class EncoderWrapper(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if hasattr(self.model, "encode"):
            out = self.model.encode(input_ids)
            if isinstance(out, (tuple, list)):
                out = out[0]
            return out.last_hidden_state if hasattr(out, "last_hidden_state") else out
        enc = self.model.get_encoder()
        out = enc(input_ids=input_ids)
        return out.last_hidden_state if hasattr(out, "last_hidden_state") else out


class DecoderWrapper(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self._decode_takes_mask = (
            hasattr(model, "decode") and len(inspect.signature(model.decode).parameters) >= 3
        )

    def forward(self, decoder_input_ids: torch.Tensor, encoder_hidden_states: torch.Tensor) -> torch.Tensor:
        if hasattr(self.model, "decode"):
            if self._decode_takes_mask:
                # Unpadded batch=1 inference: attend to all encoder positions.
                out = self.model.decode(decoder_input_ids, encoder_hidden_states, None)
            else:
                out = self.model.decode(decoder_input_ids, encoder_hidden_states)
            if isinstance(out, (tuple, list)):
                out = out[0]
            if hasattr(out, "logits"):
                return out.logits
            if hasattr(self.model, "lm_head") and out.shape[-1] == getattr(self.model, "d_model", out.shape[-1]):
                return self.model.lm_head(out)
            return out
        out = self.model(
            decoder_input_ids=decoder_input_ids,
            encoder_outputs=(encoder_hidden_states,),
            use_cache=False,
        )
        return out.logits


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def export_vocab(sp_model_path: Path, out_path: Path) -> None:
    sp = spm.SentencePieceProcessor(model_file=str(sp_model_path))
    vocab_size = sp.get_piece_size()
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for i in range(vocab_size):
            piece = sp.id_to_piece(i).replace("\t", "\\t").replace("\n", "\\n")
            score = sp.get_score(i)
            # Types: 1=NORMAL, 2=UNKNOWN, 3=CONTROL, 4=USER_DEFINED, 5=UNUSED, 6=BYTE
            if sp.is_unknown(i):
                ptype = 2
            elif sp.is_control(i):
                ptype = 3
            elif sp.is_byte(i):
                ptype = 6
            elif sp.is_unused(i):
                ptype = 5
            else:
                ptype = 1
            f.write(f"{piece}\t{score:.6f}\t{ptype}\n")


def patch_and_load_model(model_dir: Path, config_dict: dict) -> nn.Module:
    import re
    config_file = model_dir / "config.json"
    orig_config_text = config_file.read_text(encoding="utf-8") if config_file.is_file() else None
    patched = dict(config_dict)
    for k in ("is_encoder_decoder", "tie_word_embeddings"):
        patched.pop(k, None)
    try:
        for _ in range(10):
            if orig_config_text is not None:
                config_file.write_text(json.dumps(patched, indent=2), encoding="utf-8")
            last_exc: Exception | None = None
            for cls in (AutoModelForSeq2SeqLM, AutoModel):
                try:
                    print(f"Trying {cls.__name__}.from_pretrained...")
                    return cls.from_pretrained(
                        str(model_dir),
                        trust_remote_code=True,
                        dtype=torch.float32,
                    ).eval()
                except Exception as exc:
                    print(f"{cls.__name__} failed: {exc}")
                    last_exc = exc
            if last_exc is not None:
                m = re.search(r"multiple values for keyword argument '([^']+)'", str(last_exc))
                if m and m.group(1) in patched:
                    print(f"Removing colliding config key: {m.group(1)}")
                    patched.pop(m.group(1), None)
                    continue
            break
    finally:
        if orig_config_text is not None:
            config_file.write_text(orig_config_text, encoding="utf-8")

    # Fallback: directly import configuration_myanmartranslator.py & modeling_myanmartranslator.py
    cfg_py = model_dir / "configuration_myanmartranslator.py"
    mod_py = model_dir / "modeling_myanmartranslator.py"
    if cfg_py.is_file() and mod_py.is_file():
        print("Falling back to direct module import...")
        sys.path.insert(0, str(model_dir))
        cfg_mod = importlib.import_module("configuration_myanmartranslator")
        mdl_mod = importlib.import_module("modeling_myanmartranslator")
        cfg_cls = next(
            v for k, v in vars(cfg_mod).items()
            if isinstance(v, type) and k.endswith("Config") and k != "PretrainedConfig"
        )
        mdl_cls = next(
            v for k, v in vars(mdl_mod).items()
            if isinstance(v, type) and issubclass(v, nn.Module) and "For" in k or (isinstance(v, type) and k.endswith("Model") and k != "PreTrainedModel")
        )
        patched = dict(config_dict)
        patched.pop("is_encoder_decoder", None)
        cfg = cfg_cls(**patched)
        model = mdl_cls(cfg)
        state = load_safetensors(str(model_dir / "model.safetensors"))
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"Loaded safetensors: missing={len(missing)}, unexpected={len(unexpected)}")
        return model.float().eval()

    raise RuntimeError("Could not load model")


def onnx_export_kwargs(opset: int) -> dict:
    kw: dict = {"opset_version": opset}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kw["dynamo"] = False
    return kw


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--model-dir", type=Path, default=None, help="Optional local model directory")
    parser.add_argument("--output-dir", type=Path, default=Path("dist/myanmar_translator"))
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    model_dir = args.model_dir
    if model_dir is None:
        print(f"Downloading {args.model_id}...")
        model_dir = Path(snapshot_download(repo_id=args.model_id, ignore_patterns=["checkpoint-*"]))

    config_path = model_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    print("config.json:", json.dumps(config, indent=2))

    # Print modeling method signatures for quick diagnostics if export fails.
    mod_py = model_dir / "modeling_myanmartranslator.py"
    if mod_py.is_file():
        print("--- modeling_myanmartranslator.py ---")
        print(mod_py.read_text(encoding="utf-8")[:6000])
        print("--- end snippet ---")

    model = patch_and_load_model(model_dir, config)
    print(f"Loaded model class: {type(model).__name__}")
    for m in ("encode", "decode", "forward", "get_encoder"):
        if hasattr(model, m):
            print(f"  {m}{inspect.signature(getattr(model, m))}")

    d_model = int(config.get("d_model", 768))
    vocab_size = int(config.get("vocab_size", 65664))
    bos_id = int(config.get("bos_token_id", 1))
    eos_id = int(config.get("eos_token_id", 2))
    pad_id = int(config.get("pad_token_id", 3))
    unk_id = int(config.get("unk_token_id", 0))
    tok_2my = int(config.get("tok_2my", 65536))
    tok_2en = int(config.get("tok_2en", 65537))

    enc_fp32 = out_dir / "encoder_fp32.onnx"
    dec_fp32 = out_dir / "decoder_fp32.onnx"
    enc_int8 = out_dir / "encoder_int8.onnx"
    dec_int8 = out_dir / "decoder_int8.onnx"
    vocab_tsv = out_dir / "vocab.tsv"

    dummy_src = torch.tensor([[bos_id, tok_2en, 10, 20, eos_id]], dtype=torch.long)
    dummy_tgt = torch.tensor([[bos_id, 10]], dtype=torch.long)
    dummy_hidden = torch.zeros((1, dummy_src.shape[1], d_model), dtype=torch.float32)

    ek = onnx_export_kwargs(args.opset)

    # Replace F.rms_norm (aten::rms_norm, unsupported in ONNX opset 17) with
    # equivalent opset-17-compatible math so Android ORT executes it everywhere.
    import torch.nn.functional as F

    def _onnx_rms_norm(x: torch.Tensor, normalized_shape, weight=None, eps=None) -> torch.Tensor:
        e = float(eps) if eps is not None else 1e-6
        dims = tuple(range(-len(normalized_shape), 0))
        y = x * torch.rsqrt(x.pow(2).mean(dim=dims, keepdim=True) + e)
        return y * weight if weight is not None else y

    if hasattr(F, "rms_norm"):
        F.rms_norm = _onnx_rms_norm

    # Smoke test wrapper outputs before tracing.
    with torch.no_grad():
        enc_test = EncoderWrapper(model)(dummy_src)
        print(f"Encoder output shape: {tuple(enc_test.shape)}, dtype: {enc_test.dtype}")
        dec_test = DecoderWrapper(model)(dummy_tgt, enc_test)
        print(f"Decoder output shape: {tuple(dec_test.shape)}, dtype: {dec_test.dtype}")
        dummy_hidden = enc_test

    print("Exporting encoder ONNX...")
    torch.onnx.export(
        EncoderWrapper(model),
        (dummy_src,),
        str(enc_fp32),
        input_names=["input_ids"],
        output_names=["encoder_hidden_states"],
        dynamic_axes={
            "input_ids": {1: "src_len"},
            "encoder_hidden_states": {1: "src_len"},
        },
        **ek,
    )

    print("Exporting decoder ONNX...")
    torch.onnx.export(
        DecoderWrapper(model),
        (dummy_tgt, dummy_hidden),
        str(dec_fp32),
        input_names=["decoder_input_ids", "encoder_hidden_states"],
        output_names=["logits"],
        dynamic_axes={
            "decoder_input_ids": {1: "tgt_len"},
            "encoder_hidden_states": {1: "src_len"},
            "logits": {1: "tgt_len"},
        },
        **ek,
    )

    print("Quantizing encoder & decoder to INT8...")
    quantize_dynamic(str(enc_fp32), str(enc_int8), weight_type=QuantType.QInt8)
    quantize_dynamic(str(dec_fp32), str(dec_int8), weight_type=QuantType.QInt8)

    enc_fp32.unlink(missing_ok=True)
    dec_fp32.unlink(missing_ok=True)

    sp_candidates = list(model_dir.rglob("*.model"))
    if not sp_candidates:
        raise FileNotFoundError(f"No SentencePiece .model file found in {model_dir}")
    sp_path = model_dir / "tokenizer.model"
    if not sp_path.is_file():
        sp_path = sp_candidates[0]
    print(f"Exporting vocab.tsv from {sp_path.name}...")
    export_vocab(sp_path, vocab_tsv)

    files_meta = {}
    for p in (enc_int8, dec_int8, vocab_tsv):
        files_meta[p.name] = {
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }

    meta = {
        "format": 1,
        "model": args.model_id,
        "dModel": d_model,
        "vocabSize": vocab_size,
        "unkId": unk_id,
        "bosId": bos_id,
        "eosId": eos_id,
        "padId": pad_id,
        "tok2my": tok_2my,
        "tok2en": tok_2en,
        "maxNewTokens": 128,
        "files": files_meta,
    }
    meta_path = out_dir / "translator_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\nDone!")
    for name in ("encoder_int8.onnx", "decoder_int8.onnx", "vocab.tsv", "translator_meta.json"):
        p = out_dir / name
        print(f"  - {name}: {p.stat().st_size / (1024 * 1024):.2f} MB")


if __name__ == "__main__":
    main()
