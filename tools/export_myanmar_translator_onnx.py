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
import inspect
import json
from pathlib import Path

import torch
import torch.nn as nn
from huggingface_hub import snapshot_download
from onnxruntime.quantization import QuantType, quantize_dynamic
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
            return out.last_hidden_state if hasattr(out, "last_hidden_state") else out
        enc = self.model.get_encoder()
        out = enc(input_ids=input_ids)
        return out.last_hidden_state if hasattr(out, "last_hidden_state") else out


class DecoderWrapper(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, decoder_input_ids: torch.Tensor, encoder_hidden_states: torch.Tensor) -> torch.Tensor:
        if hasattr(self.model, "decode"):
            out = self.model.decode(decoder_input_ids, encoder_hidden_states)
            return out.logits if hasattr(out, "logits") else out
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


def load_model(model_dir: Path) -> nn.Module:
    for cls in (AutoModelForSeq2SeqLM, AutoModel):
        try:
            print(f"Trying {cls.__name__}.from_pretrained...")
            return cls.from_pretrained(
                str(model_dir),
                trust_remote_code=True,
                torch_dtype=torch.float32,
            ).eval()
        except Exception as exc:
            print(f"{cls.__name__} failed: {exc}")
    raise RuntimeError("Could not load model with AutoModelForSeq2SeqLM or AutoModel")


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
        model_dir = Path(snapshot_download(repo_id=args.model_id))

    print(f"Files in {model_dir}:")
    for p in sorted(model_dir.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(model_dir)} ({p.stat().st_size} bytes)")

    model = load_model(model_dir)
    print(f"Loaded model class: {type(model).__name__}")

    config_path = model_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    print(f"Config keys: {sorted(config.keys())}")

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
