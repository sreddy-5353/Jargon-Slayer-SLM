---
title: Jargon Slayer
emoji: 🧵
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 5.0.0
app_file: app.py
pinned: false
---

# Jargon Slayer

A Gradio demo for extracting five structured fields from textile-business WhatsApp messages:
`item`, `quantity`, `unit`, `color`, and `intent`.

## Model
- Base model: `Qwen/Qwen2.5-1.5B-Instruct`
- Fine-tuning: LoRA adapter included in `lora_adapter/`
- Inference: 4-bit NF4 quantization

## Deployment
This Space is designed for Hugging Face ZeroGPU. Select ZeroGPU hardware in the Space Settings.
The application loads the base model and the included adapter, then requests GPU allocation for inference.

## Important
- This Space is public. Its source code and adapter files are visible to visitors.
- The base model remains hosted by its original publisher; this repository contains the LoRA adapter, not a copy of the base model.
- GPU usage is subject to Hugging Face ZeroGPU quotas and availability.
- Review the base model's current license and terms before public deployment or redistribution.
- This is a demonstration project. Model predictions may be incorrect and should be checked before operational use.
