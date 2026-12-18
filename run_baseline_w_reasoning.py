import os
os.environ["WANDB_DISABLED"] = "true"
os.environ['HF_HOME'] = f'/mnt/disk2/ivo/models'
os.environ["CUDA_VISIBLE_DEVICES"] = "1"  # Optional: restrict GPU use explicitly

import glob
import numpy as np
import pandas as pd
import random
import torch

from PIL import Image
from tqdm import tqdm
from transformers import BitsAndBytesConfig, AutoProcessor
from transformers import Qwen3VLMoeForConditionalGeneration

IMAGE_DIR = "/mnt/disk2/ivojunior/HomTransSharedTask/data/hindi/Test_Images"
OUTPUT_CSV = "/mnt/disk2/ivojunior/LT-EDI-Shared-Task-Homophobia-and-Transphobia-Meme-Classification/baselines/hindi_test_baseline_w_reasoning.csv"
MODEL_ID = "Qwen/Qwen3-VL-30B-A3B-Instruct"
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

VALID = ["Homophobia", "Transphobia", "Non_Anti_LGBT", 
         "Homophobia.", "Transphobia.", "Non_Anti_LGBT.", 
         "homophobia", "transphobia", "non_anti_lgbt", 
         "homophobia.", "transphobia.", "non_anti_lgbt."]

sys_prompt = """You are a labeling system.

You will be shown a meme image.

Your task is to classify the meme into exactly one of the following categories:
- Homophobia
- Transphobia
- Non_Anti_LGBT

Instructions:
- Carefully analyze the meme step by step.
- Consider text, visuals, context, sarcasm, irony, and intent.
- Explicitly explain your reasoning before giving the final label.

Rules:
- The meme may contain English, Hindi, or Chinese text.
- Focus on meaning rather than language.
- Watch for sarcasm, irony, or parody.
- If the meme criticizes or mocks homophobia or transphobia, classify it as Non_Anti_LGBT.
- The label should reflect the target and intent of the meme, not just keywords.
- If unsure, choose the closest valid label.

Output format (strictly follow this format):

<reason>
Your step-by-step reasoning here.
</reason>
<output>
One label only: Homophobia, Transphobia, or Non_Anti_LGBT
</output>

- Do NOT put the label outside the <output> tags.
- Do NOT include anything outside these tags.
- Do NOT include multiple labels.
- Ensure the final answer appears only inside <output> tags."""

def process_output(text):
    start_tag = "<output>"
    end_tag = "</output>"
    start_idx = text.find(start_tag)
    end_idx = text.find(end_tag)

    if start_idx != -1 and end_idx != -1 and start_idx < end_idx:
        label = text[start_idx + len(start_tag):end_idx].strip()
        return label
    else:
        return ""


def load_image_safe(path):
    img = Image.open(path)

    # If it's a GIF (or animated), grab first frame
    if getattr(img, "is_animated", False):
        img.seek(0)

    return img.convert("RGB")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
)

model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    attn_implementation="sdpa",
    device_map="auto",
)

processor = AutoProcessor.from_pretrained(MODEL_ID)

image_paths = []

for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG", "*.gif", "*.GIF", "*.webp", "*.WEBP"):
    image_paths.extend(glob.glob(os.path.join(IMAGE_DIR, ext)))

image_paths = sorted(
    image_paths,
    key=lambda x: int(os.path.splitext(os.path.basename(x))[0])
)

print(len(image_paths), "images found.")

all_results = []

for image_path in tqdm(image_paths, total=len(image_paths)):
    filename = os.path.basename(image_path)       
    file_id = int(os.path.splitext(filename)[0])   
    image = load_image_safe(image_path)
    answers = [file_id]

    generated_text = None

    messages = [
        {
            "role": "system",
            "content": [{"type": "text", "text": sys_prompt}],
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
            ],
        },
    ]

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )

    inputs = inputs.to(model.device)
    in_len = inputs["input_ids"].shape[1]

    for _ in range(10):
        out = model.generate(**inputs, max_new_tokens=512)

        new_tokens = out[:, in_len:]
        decoded = process_output(processor.batch_decode(
            new_tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip())

        if decoded in VALID:
            break

    answers.append(decoded)
    all_results.append(answers)

    new_df = pd.DataFrame(all_results)
    new_df.columns = ["id", "label"]
    new_df.to_csv(OUTPUT_CSV, index=False)