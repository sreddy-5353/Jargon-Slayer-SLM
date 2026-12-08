import spaces
import gc
import json
import re

import gradio as gr
import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

BASE_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_DIR = "lora_adapter"

FIELDS = ["item", "quantity", "unit", "color", "intent"]

UNIT_LABELS = ["kg", "meter", "piece"]
INTENT_LABELS = [
    "availability_inquiry",
    "colour_inquiry",
    "delivery_inquiry",
    "discount_request",
    "material_inquiry",
    "moq_inquiry",
    "order_status_inquiry",
    "place_order",
    "price_inquiry",
    "product_inquiry",
    "quantity_inquiry",
    "sample_request",
    "stock_check",
]

SYSTEM_PROMPT = f"""You are Jargon Slayer, an information-extraction assistant for a textile distributor. Customers send short WhatsApp messages in English, Hindi (Devanagari), Hinglish or noisy mixed text. Read ONE message and reply with ONLY one JSON object that has exactly these five keys: item, quantity, unit, color, intent.

Rules:
- item: the textile product or fabric named in the message, in English (for example "cotton fabric"). null if none is named.
- quantity: the amount as a STRING using Western digits (for example "500"); keep a range as written (for example "2-3"). null if none.
- unit: the unit of the quantity, normalised to one of: {", ".join(UNIT_LABELS)}. null if none.
- color: the colour or shade named, in English lower case. null if none.
- intent: exactly one of: {", ".join(INTENT_LABELS)}.
- Use JSON null for anything not stated in the message. Never guess or invent information.
- Output the JSON object only, with no explanation."""

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16,
)

# ZeroGPU emulates CUDA during module initialization. Load the model at module scope,
# as recommended by Hugging Face, then acquire the real GPU only for inference.
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID,
    quantization_config=bnb_config,
    device_map="cuda",
    torch_dtype=torch.float16,
)
model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
model.eval()
model.config.use_cache = True

def parse_json_object(text):
    if not isinstance(text, str):
        return None
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None

def build_prompt(message):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": message},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

@spaces.GPU(duration=120)
def extract_info(message: str):
    """Extract the five structured textile fields from one customer message."""
    if message is None or not str(message).strip():
        return {"error": "Please type a WhatsApp message first."}

    try:
        prompt = build_prompt(str(message).strip())
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=False,
        ).to("cuda")

        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=100,
                do_sample=False,
                repetition_penalty=1.0,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=[
                    tokenizer.convert_tokens_to_ids("<|im_end|>"),
                    tokenizer.eos_token_id,
                ],
            )

        generated_tokens = output[0, inputs["input_ids"].shape[1]:]
        raw = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        parsed = parse_json_object(raw)

        if parsed is None:
            return {
                "error": "The model did not return valid JSON.",
                "raw_output": raw,
            }

        if set(parsed.keys()) != set(FIELDS):
            return {
                "warning": "The response does not contain exactly the five expected keys.",
                "parsed": parsed,
                "raw_output": raw,
            }

        return {key: parsed[key] for key in FIELDS}

    except torch.cuda.OutOfMemoryError:
        gc.collect()
        return {"error": "GPU memory was exhausted. Try a shorter message."}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}

EXAMPLES = [
    ["bhai 500m poly cotton blue chahiye kal tak, rate kya hai?"],
    ["भैया cotton fabric का रेट क्या चल रहा है अभी?"],
    ["200 mtr red chiffon urgent chahiye mujhe, order laga do"],
    ["pls pack 120 kg teal knitted fabric asap"],
    ["is this curtain material 100% cotton or blend?"],
    ["bulk me le raha hoon to extra discount milega kya?"],
    ["nxt week tak delivery ho payegi kya?"],
]

with gr.Blocks(title="Jargon Slayer") as demo:
    gr.Markdown(
        "# Jargon Slayer – Textile Business Information Extraction\n"
        "Paste a WhatsApp message in English, Hindi or Hinglish. "
        "The fine-tuned model returns `item`, `quantity`, `unit`, `color` "
        "and `intent` as JSON. A JSON `null` means the information was not stated."
    )
    message_input = gr.Textbox(
        label="WhatsApp message",
        lines=3,
        placeholder="e.g. bhai 500m poly cotton blue chahiye kal tak, rate kya hai?",
    )
    with gr.Row():
        extract_button = gr.Button("Extract", variant="primary")
        clear_button = gr.Button("Clear")
    output = gr.JSON(label="Extracted JSON")
    gr.Examples(examples=EXAMPLES, inputs=message_input, label="Example textile messages")
    extract_button.click(extract_info, inputs=message_input, outputs=output)
    message_input.submit(extract_info, inputs=message_input, outputs=output)
    clear_button.click(lambda: ("", None), inputs=None, outputs=[message_input, output])

demo.queue()
demo.launch()
