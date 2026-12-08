"""Gradio demo: pick products someone bought, and see what the model thinks they buy next.

Written for people new to recommendation: products are shown by name, and each answer comes with a
step-by-step account of what the model read, how beam search ranked its guesses, and how a
product code narrows 3.9M products down to one.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import gradio as gr
import torch
from huggingface_hub import snapshot_download
from recommender import LEVELS, MAX_HISTORY, REPO, Catalog, Result, recommend
from transformers import AutoModelForCausalLM

HERE = Path(__file__).resolve().parent
TOKENIZER = "sartajbhuvaji/prism-ads-semantic-id-tokenizer"
ANY = "Any category"
SHOWN = 10
# Example histories, oldest first. The first is the model card's example.
EXAMPLES = {
    "Coffee at home": ["B095SSSRBX", "B0C64GQ6TL"],
    "New baby": ["B0C3NLGSDB", "B00ECHYTBI"],
    "Dog owner": ["B07KYL7MFN", "B0C3J5D1HJ"],
    "Camping trip": ["B0BWQ74LCL", "B089DFRQVD", "B07H9LRH2X"],
    "Home workout": ["B0C5RBPW2Y", "B09MJKJYLQ", "B09LWFFRRG"],
    "Retro gaming": ["B001G60JHQ", "B07CBNNSQ4", "B0BYPDQN2W"],
}

torch.set_num_threads(int(os.environ.get("THREADS", os.cpu_count() or 2)))
model_dir = snapshot_download(REPO)
model = AutoModelForCausalLM.from_pretrained(model_dir).eval()
catalog = Catalog.load(model_dir, os.environ.get("TITLES_DIR", HERE))
category_names = [c.replace("_", " ") for c in catalog.categories]
ITEMS = len(catalog)


def title(item: int, limit: int = 90) -> str:
    text = catalog.title(item) or f"(untitled product {catalog.asin(item)})"
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def product_link(item: int) -> str:
    text = title(item).replace("[", "(").replace("]", ")").replace("|", "/")
    return f"[{text}](https://www.amazon.com/dp/{catalog.asin(item)})"


def category_of(item: int) -> str:
    return category_names[int(catalog.item_category[item])]


def code_text(item: int) -> str:
    return " · ".join(str(int(c)) for c in catalog.sids[item])


def percent(p: float) -> str:
    if p != p:  # nan
        return ""
    return f"{p:.1%}" if p >= 0.001 else "under 0.1%"


def were(n: int) -> str:
    return f"{n} was" if n == 1 else f"{n} were"


def rounded(x: float) -> str:
    """Two significant figures, for plain-language comparisons: 12,925 -> 13,000."""
    return f"{float(f'{x:.2g}'):,.0f}"


def history_rows(history: list[int]) -> list[list[Any]]:
    return [[n + 1, product_link(i), category_of(i)] for n, i in enumerate(history)]


def category_index(name: str) -> int | None:
    return None if name == ANY else category_names.index(name)


def search(query: str, category: str) -> gr.Dropdown:
    items = catalog.search(query, category_index(category))
    choices = [
        (f"{title(i)}  ({category_of(i)}, {int(catalog.ratings[i]):,} ratings)", i) for i in items
    ]
    if not query.strip():
        label = "Search results"
    elif items:
        label = f"{len(items)} results, most rated first: pick one, then press Add"
    else:
        label = "Nothing found: try fewer or shorter words"
    return gr.Dropdown(choices=choices, value=items[0] if items else None, label=label)


def add(item: int | None, history: list[int]) -> tuple[list[int], list[list[Any]]]:
    if item is not None and item not in history:
        history = [*history, int(item)][-MAX_HISTORY:]
    return history, history_rows(history)


def remove_last(history: list[int]) -> tuple[list[int], list[list[Any]]]:
    history = history[:-1]
    return history, history_rows(history)


def clear() -> tuple[list[int], list[list[Any]], list[list[Any]], str]:
    return [], [], [], ""


def load_example(name: str) -> tuple[list[int], list[list[Any]], list[list[Any]], str]:
    found = (catalog.find(a) for a in EXAMPLES[name])
    history = [i for i in found if i is not None]
    return history, history_rows(history), [], ""


def explain(history: list[int], result: Result, seconds: float, category: str) -> str:
    """A step-by-step account of one request, in plain words."""
    used = history[-MAX_HISTORY:]
    inputs = "\n".join(f"| {title(i, 70)} | `{code_text(i)}` |" for i in used)
    shown = len(result.recommendations)
    left_out = []
    if result.in_history:
        left_out.append(f"{were(result.in_history)} products already in the history")
    if result.outside:
        left_out.append(f"{were(result.outside)} outside {category}")
    left_out_text = (
        f" Of those, {' and '.join(left_out)}, so they were left out." if left_out else ""
    )
    if result.recommendations:
        top = result.recommendations[0].probability
        chance = (
            f" For the top suggestion that is {percent(top)}. Picking one product at random "
            f"would be a 1 in {ITEMS:,} chance, so the model's guess is about "
            f"{rounded(top * ITEMS)} times better than chance."
            if top == top
            else ""
        )
    else:
        chance = ""
    parts = [
        "### How the model got there",
        "**1. What the model reads.** The model never sees product names. Every product has a "
        f"*product code* of {LEVELS} numbers, given to it by the "
        f"[Prism tokenizer]({'https://huggingface.co/' + TOKENIZER}) from its title and "
        "description, so that similar products get similar codes: two game controllers share "
        "their first numbers, while a controller and a frying pan share none. "
        f"Your {len(used)} product{'s' if len(used) != 1 else ''} became:",
        "",
        "| Product | Product code |\n| --- | --- |\n" + inputs,
        "",
        f"The model reads these {len(used) * LEVELS} numbers in order, oldest purchase first.",
        "",
        "**2. Writing the next code, one number at a time.** The model writes the code of the "
        "product it expects next, number by number, the way a text model writes a sentence word "
        f"by word. Rather than keep only its single best guess, it keeps the {result.beams} most "
        "likely half-written codes at every step and extends each of them (this is called "
        f"*beam search*). At the end it has {result.beams} complete codes, ranked by how likely "
        "the model thinks each one is.",
        "",
        f"**3. From codes back to products.** Each code is looked up in the catalog of "
        f"{ITEMS:,} products: {result.valid} of the {result.beams} codes belong to a real "
        f"product.{left_out_text} The best {shown} are shown, most likely first. This took "
        f"{seconds:.1f} seconds on a CPU.",
        "",
        "**The model's estimate** is its probability that this exact product is the next "
        f"purchase.{chance}",
    ]
    if result.recommendations:
        top = result.recommendations[0].item
        rows = []
        for step in catalog.funnel(catalog.sids[top]):
            picked = "start" if step.code is None else f"number {step.level}: **{step.code}**"
            mostly = f"{category_names[step.top_category]} ({step.top_share:.0%})"
            rows.append(f"| {picked} | {step.count:,} | {mostly} | {title(step.example, 60)} |")
        parts += [
            "",
            f"**How the code of the top suggestion narrows {ITEMS:,} products down to one.** "
            "Each number the model picks keeps only the products whose code starts the same "
            "way:",
            "",
            "| Picked | Products left | Mostly | Most rated of them |\n| --- | --- | --- | --- |\n"
            + "\n".join(rows),
            "",
            "The first numbers sort products into broad groups and the later ones into finer "
            "ones; the last number only tells apart products whose first four are the same.",
        ]
    return "\n".join(parts)


def run(history: list[int], category: str) -> tuple[list[list[Any]], str]:
    if not history:
        return [], "Add at least one product first, or load an example."
    start = time.perf_counter()
    result = recommend(model, catalog, history, SHOWN, category_index(category))
    seconds = time.perf_counter() - start
    rows = [
        [n + 1, product_link(r.item), category_of(r.item), percent(r.probability)]
        for n, r in enumerate(result.recommendations)
    ]
    note = ""
    if category != ANY and len(rows) < SHOWN:
        note = (
            f"**Only {len(rows)} of the model's guesses were in {category}.** It keeps close to "
            "what the history is about, so pick a category the history points to.\n\n"
        )
    return rows, note + explain(history, result, seconds, category)


INTRO = f"""
# What will they buy next?

Pick a few products someone bought on Amazon, in the order they bought them. A small AI model
suggests what they are likely to buy next, out of {ITEMS:,} products.

**Try it:** press an example below, or search for products and add them. Then press **Suggest**.
Under the suggestions, the page explains step by step how the model got there.
"""

ABOUT = f"""
**About.** The model, [{REPO.split("/")[1]}](https://huggingface.co/{REPO}), has 104M parameters
and learned from 125 million purchases in 21 Amazon categories. It suggests products by writing
their codes rather than by searching a list. In research this is called *generative retrieval with
semantic IDs*; ad and shopping systems use the same idea to pick candidates from huge catalogs.

**For educational use only.** The model and the product titles come from the
[Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) data
(Hou et al., 2024), which states no licence. Purchases run to 2023, so newer products are missing,
and a product's rating count stands in for its popularity.
"""

with gr.Blocks(title="What will they buy next? Prism demo") as demo:
    gr.Markdown(INTRO)
    history_state = gr.State([])
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 1. What they bought")
            with gr.Row():
                example_buttons = [gr.Button(f"Example: {name}", size="sm") for name in EXAMPLES]
            with gr.Row():
                query = gr.Textbox(
                    label="Search for a product",
                    placeholder="e.g. switch controller, coffee grinder, tent",
                    scale=3,
                )
                search_category = gr.Dropdown([ANY, *category_names], value=ANY, label="In")
            search_button = gr.Button("Search", size="sm")
            matches = gr.Dropdown(choices=[], label="Search results", interactive=True)
            with gr.Row():
                add_button = gr.Button("Add", variant="secondary")
                undo_button = gr.Button("Remove last")
                clear_button = gr.Button("Start over")
            history_table = gr.Dataframe(
                headers=["#", "Product", "Category"],
                datatype=["number", "markdown", "str"],
                label=f"Their purchases, oldest first (up to {MAX_HISTORY})",
                interactive=False,
                wrap=True,
            )
        with gr.Column(scale=1):
            gr.Markdown("### 2. What the model suggests next")
            with gr.Row():
                target = gr.Dropdown(
                    [ANY, *category_names],
                    value=ANY,
                    label="Only suggest from",
                    info="Optional. Works best for a category the purchases point to.",
                    scale=3,
                )
                go = gr.Button("Suggest", variant="primary", scale=1)
            results = gr.Dataframe(
                headers=["Rank", "Product", "Category", "Model's estimate"],
                datatype=["number", "markdown", "str", "str"],
                label="Suggestions, most likely first",
                interactive=False,
                wrap=True,
            )
    explanation = gr.Markdown()
    gr.Markdown(ABOUT)

    query.submit(search, [query, search_category], matches)
    search_button.click(search, [query, search_category], matches)
    add_button.click(add, [matches, history_state], [history_state, history_table])
    undo_button.click(remove_last, history_state, [history_state, history_table])
    clear_button.click(clear, None, [history_state, history_table, results, explanation])
    for button, name in zip(example_buttons, EXAMPLES, strict=True):
        button.click(
            lambda n=name: load_example(n),
            None,
            [history_state, history_table, results, explanation],
        ).then(run, [history_state, target], [results, explanation])
    go.click(run, [history_state, target], [results, explanation])

if __name__ == "__main__":
    demo.launch()
