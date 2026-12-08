# Model cards

Templates for the Hugging Face model cards. `tools/hf_upload.py` (the tokenizer),
`tools/hf_upload_tiger.py` (`tiger.md`) and `tools/hf_upload_generator.py` (`generator.md`, the
pretrained generator) fill one in for each checkpoint they upload.

Each card covers the training data and its licences, intended use, limits (not
a drop-in production model; any revenue metric uses synthetic bids),
recall against latency at each precision, and code to load the model.
