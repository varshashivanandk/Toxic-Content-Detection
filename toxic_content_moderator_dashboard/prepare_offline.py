"""Run ONCE with internet. Saves tokenizer + config so the demo works offline."""
from transformers import AutoConfig, AutoTokenizer
for cls in (AutoTokenizer, AutoConfig):
    cls.from_pretrained("GroNLP/hateBERT").save_pretrained("hatebert_local")
print("Saved to ./hatebert_local")
