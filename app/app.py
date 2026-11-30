"""StyleSense Gradio app.  Run from the project folder:  python app/app.py

Set STYLESENSE_SHARE=0 to skip the public share link (local only).
Hugging Face Spaces: point `app_file: app/app.py` in the Space README (future work).
Model results and plots live in docs/README.md and docs/report.md, not in the shopper-facing UI.
"""
import base64
import html
import io
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import gradio as gr  # noqa: E402
from PIL import Image  # noqa: E402

from src.complete_look import group_of  # noqa: E402
from src.pipeline import StyleSense  # noqa: E402

print("Loading StyleSense ...", flush=True)
SS = StyleSense()
META = SS.gallery.meta
print(f"Ready: {len(META)} products in the catalogue.", flush=True)

EXAMPLES = sorted(str(p) for p in (SS.out_dir / "examples").glob("*.jpg"))
CHOICES = {c: ["Auto"] + sorted(v for v in META[c].unique() if v != "Unknown") for c in ["gender", "usage", "season"]}
esc = html.escape

# Shop-style names (singular, plain English) for the internal category labels.
NICE_TYPE = {"Backpacks": "Backpack", "Belts": "Belt", "Casual Shoes": "Casual Shoes", "Flats": "Flats",
             "Flip Flops": "Flip-Flops", "Formal Shoes": "Formal Shoes", "Handbags": "Handbag", "Heels": "Heels",
             "Jeans": "Jeans", "Kurtas": "Kurta", "Sandals": "Sandals", "Shirts": "Shirt", "Shorts": "Shorts",
             "Sports Shoes": "Sports Shoes", "Sunglasses": "Sunglasses", "Tops": "Top", "Trousers": "Trousers",
             "Tshirts": "T-Shirt", "Wallets": "Wallet", "Watches": "Watch"}
NICE_GROUP = {"Topwear": "Tops", "Bottomwear": "Bottoms", "Dress": "Dresses", "Footwear": "Shoes",
              "Bags": "Bags", "Accessories": "Accessories"}
def nice(t): return NICE_TYPE.get(t, t)


# ----------------------------------------------------------------- image helpers
def uri_from_pil(img: Image.Image, max_side: int = 440) -> str:
    img = img.convert("RGB")
    img.thumbnail((max_side, max_side))          # only ever shrinks, never enlarges
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


_file_cache = {}
def uri_from_file(path) -> str:
    path = str(path)
    if path not in _file_cache:
        _file_cache[path] = "data:image/jpeg;base64," + base64.b64encode(Path(path).read_bytes()).decode()
    return _file_cache[path]


# ----------------------------------------------------------------- HTML builders
def product_card(img_uri, title, meta, foot="", foot_class="ss-match", badge=""):
    return (f'<div class="ss-card ss-product">'
            f'<div class="ss-thumb">{f"<span class=ss-badge>{esc(badge)}</span>" if badge else ""}'
            f'<img src="{img_uri}" alt=""></div>'
            f'<div class="ss-pbody"><div class="ss-name" title="{esc(title)}">{esc(title)}</div>'
            f'<div class="ss-meta">{esc(meta)}</div>'
            + (f'<div class="{foot_class}">{esc(foot)}</div>' if foot else "") + "</div></div>")


def gallery_card(i, score=None, foot=None):
    r = META.iloc[i]
    name = r.productDisplayName if r.productDisplayName != "Unknown" else nice(r.articleType)
    return product_card(uri_from_file(SS.gallery.image_path(i)), name, f"{nice(r.articleType)} · {r.baseColour}",
                        foot if foot is not None else f"{score * 100:.0f}% match",
                        "ss-match" if foot is None else "ss-tag")


def empty_state(text):
    return f'<div class="ss-empty">{esc(text)}</div>'


EMPTY_SUMMARY = ('<div class="ss-card ss-summary ss-summary-empty">'
                 '<div class="ss-empty-title">Find it by photo</div>'
                 '<div class="ss-empty-sub">Upload a picture of a clothing item, shoe or accessory, or pick one of '
                 'the examples. We will show you similar products and ideas to complete the outfit.</div></div>')
EMPTY_SIM = empty_state("Similar items will appear here.")
EMPTY_LOOK = empty_state("Outfit ideas will appear here.")


def summary_html(photo, focus, pred):
    title = f'{pred["colour"]} {nice(pred["type"])}'
    return (
        '<div class="ss-card ss-summary">'
        f'<div class="ss-photo"><img src="{uri_from_pil(photo)}" alt="Your photo"></div>'
        '<div class="ss-found">'
        '<div class="ss-eyebrow">We found</div>'
        f'<div class="ss-title">{esc(title)}</div>'
        '<div class="ss-tags">'
        f'<span class="ss-chip">{esc(nice(pred["type"]))}</span>'
        f'<span class="ss-chip">{esc(pred["colour"])}</span>'
        f'<span class="ss-chip">{esc(NICE_GROUP.get(group_of(pred["type"]), ""))}</span>'
        '</div>'
        '<p class="ss-lead">Scroll down for similar items and outfit ideas.</p>'
        '<details class="ss-details"><summary>See what caught our eye</summary>'
        f'<div class="ss-focus"><img src="{uri_from_pil(focus)}" alt="Highlighted area">'
        '<span>The warm colours show the part of your photo we paid most attention to.</span></div>'
        '</details>'
        '</div></div>')


# ----------------------------------------------------------------- main callback
def search(img, gender, usage, season):
    if img is None:
        return EMPTY_SUMMARY, "", EMPTY_SIM, EMPTY_LOOK
    img = img.convert("RGB")
    out = SS.analyse(img, overrides={"gender": gender, "usage": usage, "season": season})
    pred, ctx = out["pred"], out["context"]

    # The highlight map is computed on a square image; reshape it back to the photo's proportions.
    small = img.copy(); small.thumbnail((440, 440))
    w, h = small.size
    focus = Image.fromarray(out["heatmap"]).resize(
        (max(1, round(224 * w / h)), 224) if h >= w else (224, max(1, round(224 * h / w))))
    summary = summary_html(small, focus, pred)

    prefs = (f'<div class="ss-note">Outfit ideas are for <b>{esc(ctx["gender"])}</b>, '
             f'<b>{esc(ctx["usage"])}</b>, <b>{esc(ctx["season"])}</b>. '
             'Change any option below and press Search to get new ideas.</div>')

    sim = '<div class="ss-grid ss-grid-4">' + "".join(gallery_card(s["idx"], s["score"]) for s in out["similar"]) + "</div>"

    cards = [product_card(uri_from_pil(img, 300), f'{pred["colour"]} {nice(pred["type"])}',
                          "Your item", NICE_GROUP.get(group_of(pred["type"]), ""), "ss-tag", badge="Your item")]
    for s in out["look"]:
        r = META.iloc[s["idx"]]
        cards.append(gallery_card(s["idx"], foot=f'{NICE_GROUP.get(s["group"], s["group"])} · {r.usage} · {r.season}'))
    look = ('<div class="ss-grid ss-grid-4 ss-outfit">' + "".join(cards) + "</div>") if out["look"] else \
        empty_state("We could not find matching pieces for this item. Try different outfit options above.")
    return summary, prefs, sim, look


def search_click(img, g, u, s):
    if img is None:
        raise gr.Error("Please upload a photo or pick an example first.")
    return search(img, g, u, s)


# ----------------------------------------------------------------- styling
CSS = """
:root { --ss-accent:#1f2a44; --ss-accent-2:#2d3b5e; --ss-text:#111827; --ss-muted:#6b7280;
        --ss-line:#e5e7eb; --ss-bg:#f6f7f9; --ss-soft:#eef1f6; }
body, .gradio-container { background: var(--ss-bg) !important; }
.gradio-container { max-width: 1200px !important; margin: 0 auto !important;
  font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif !important; color: var(--ss-text); }
.ss-header { display: flex; align-items: baseline; gap: 14px; flex-wrap: wrap; padding: 6px 2px 14px;
  border-bottom: 1px solid var(--ss-line); margin-bottom: 8px; }
.ss-brand { font-size: 26px; font-weight: 700; letter-spacing: -0.02em; color: var(--ss-accent); }
.ss-tagline { font-size: 15px; color: var(--ss-muted); }
.ss-card { background: #fff; border: 1px solid var(--ss-line); border-radius: 12px;
  box-shadow: 0 1px 2px rgba(16,24,40,.04), 0 2px 8px rgba(16,24,40,.05); }
.ss-h2 { font-size: 20px; font-weight: 650; margin: 26px 2px 2px; color: var(--ss-text); }
.ss-h2-caption { font-size: 14px; color: var(--ss-muted); margin: 0 2px 14px; }

/* result summary */
.ss-summary { padding: 20px; display: grid; grid-template-columns: 220px 1fr; gap: 24px; align-items: start; }
.ss-photo { height: 240px; border: 1px solid var(--ss-line); border-radius: 10px; background: #fff;
  display: flex; align-items: center; justify-content: center; }
.ss-photo img, .ss-thumb img { height: 180px !important; width: auto !important; max-width: 100% !important;
  object-fit: contain; margin: 0 !important; border-radius: 0 !important; }
.ss-eyebrow { font-size: 12px; font-weight: 600; text-transform: uppercase; letter-spacing: .08em; color: var(--ss-muted); }
.ss-title { font-size: 28px; font-weight: 700; letter-spacing: -0.02em; margin: 4px 0 12px; color: var(--ss-text); }
.ss-tags { display: flex; flex-wrap: wrap; gap: 8px; }
.ss-chip { padding: 5px 12px; border-radius: 999px; background: var(--ss-soft); color: var(--ss-text) !important;
  font-size: 13px; font-weight: 600; }
.ss-chip:empty { display: none; }
.ss-lead { font-size: 14px; color: var(--ss-muted); margin: 16px 0 0 !important; }
.ss-details { margin-top: 14px; font-size: 14px; }
.ss-details summary { cursor: pointer; color: var(--ss-accent); font-weight: 600; list-style: none; }
.ss-details summary::-webkit-details-marker { display: none; }
.ss-details summary::after { content: ' +'; }
.ss-details[open] summary::after { content: ' \\2212'; }
.ss-focus { display: flex; gap: 14px; align-items: center; margin-top: 10px; }
.ss-focus img { height: 140px !important; width: auto !important; border-radius: 8px !important; margin: 0 !important; }
.ss-focus span { font-size: 13px; color: var(--ss-muted); max-width: 260px; }
.ss-summary-empty { display: flex; flex-direction: column; justify-content: center; align-items: center;
  text-align: center; min-height: 290px; padding: 32px; }
.ss-empty-title { font-size: 20px; font-weight: 650; }
.ss-empty-sub { font-size: 15px; color: var(--ss-muted); max-width: 420px; margin-top: 8px; line-height: 1.55; }
.ss-empty { padding: 28px; text-align: center; color: var(--ss-muted); font-size: 14px;
  border: 1px dashed #d1d5db; border-radius: 12px; background: #fff; }
.ss-note { font-size: 14px; color: var(--ss-muted); line-height: 1.5; }
.ss-note b { color: var(--ss-text); font-weight: 600; }
@media (max-width: 700px) { .ss-summary { grid-template-columns: 1fr; } }

/* product cards */
.ss-grid { display: grid; gap: 16px; }
.ss-grid-4 { grid-template-columns: repeat(4, minmax(0, 1fr)); }
@media (max-width: 860px) { .ss-grid-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.ss-product { overflow: hidden; display: flex; flex-direction: column; transition: box-shadow .15s, transform .15s; }
.ss-product:hover { box-shadow: 0 6px 18px rgba(16,24,40,.10); transform: translateY(-2px); }
.ss-thumb { position: relative; height: 200px; background: #fff; display: flex; align-items: center;
  justify-content: center; border-bottom: 1px solid var(--ss-line); padding: 10px; }
.ss-badge { position: absolute; top: 10px; left: 10px; background: var(--ss-accent); color: #fff !important;
  font-size: 11px; font-weight: 600; padding: 3px 9px; border-radius: 999px; }
.ss-pbody { padding: 12px 14px 14px; display: flex; flex-direction: column; gap: 4px; flex: 1; }
.ss-name { font-size: 14px; font-weight: 600; line-height: 1.35; color: var(--ss-text);
  display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; min-height: 2.7em; }
.ss-meta { font-size: 13px; color: var(--ss-muted); }
.ss-match { margin-top: auto; padding-top: 6px; font-size: 13px; font-weight: 600; color: var(--ss-accent) !important; }
.ss-tag { margin-top: auto; font-size: 12px; font-weight: 500; color: var(--ss-accent) !important;
  background: var(--ss-soft); border-radius: 6px; padding: 5px 9px; align-self: flex-start; }
.ss-outfit .ss-product:first-child { border: 1.5px solid var(--ss-accent); }

/* gradio chrome */
#ss-search { background: var(--ss-accent) !important; border: none !important; color: #fff !important; }
#ss-search:hover { background: var(--ss-accent-2) !important; }
#ss-upload img { max-height: 200px !important; height: 200px !important; width: auto !important; object-fit: contain; }
footer { display: none !important; }
"""

HEADER = ('<div class="ss-header"><div class="ss-brand">StyleSense</div>'
          '<div class="ss-tagline">Search the catalogue with a photo.</div></div>')

# Always use the light design, even if the visitor's computer is in dark mode.
HEAD = """<script>
(function(){ var u = new URL(window.location.href);
  if (u.searchParams.get('__theme') !== 'light') { u.searchParams.set('__theme','light'); window.location.replace(u.toString()); } })();
</script>"""

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.slate, neutral_hue=gr.themes.colors.gray, radius_size=gr.themes.sizes.radius_lg,
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
).set(
    body_background_fill="#f6f7f9", background_fill_primary="#ffffff", block_border_color="#e5e7eb",
    block_radius="12px", block_shadow="0 1px 2px rgba(16,24,40,.04), 0 2px 8px rgba(16,24,40,.05)",
    button_primary_background_fill="#1f2a44", button_primary_background_fill_hover="#2d3b5e",
    button_primary_text_color="#ffffff", button_primary_border_color="#1f2a44",
    color_accent="#1f2a44", color_accent_soft="#eef1f6", input_radius="10px",
)

# ----------------------------------------------------------------- layout
with gr.Blocks(title="StyleSense") as demo:
    gr.HTML(HEADER)
    with gr.Row(equal_height=False):
        with gr.Column(scale=4, min_width=300):
            inp = gr.Image(type="pil", label="Your photo", sources=["upload", "clipboard"],
                           height=300, buttons=[], elem_id="ss-upload")
            gr.Examples(EXAMPLES, inputs=inp, label="Or try one of these", examples_per_page=8)
            btn = gr.Button("Search", variant="primary", size="lg", elem_id="ss-search")
        with gr.Column(scale=7):
            summary = gr.HTML(EMPTY_SUMMARY)
            with gr.Accordion("Outfit options", open=False):
                prefs = gr.HTML("")
                with gr.Row():
                    g_dd = gr.Dropdown(CHOICES["gender"], value="Auto", label="For")
                    u_dd = gr.Dropdown(CHOICES["usage"], value="Auto", label="Occasion")
                    s_dd = gr.Dropdown(CHOICES["season"], value="Auto", label="Season")
    gr.HTML('<h2 class="ss-h2">Similar items</h2><p class="ss-h2-caption">Products that look like yours.</p>')
    sim_out = gr.HTML(EMPTY_SIM)
    gr.HTML('<h2 class="ss-h2">Complete the look</h2><p class="ss-h2-caption">Pieces that go well with your item.</p>')
    look_out = gr.HTML(EMPTY_LOOK)

    ins = [inp, g_dd, u_dd, s_dd]
    outs = [summary, prefs, sim_out, look_out]
    btn.click(search_click, ins, outs)
    inp.change(search, ins, outs)          # runs automatically on upload / example click

if __name__ == "__main__":
    share = os.environ.get("STYLESENSE_SHARE", "1") != "0"
    demo.launch(share=share, server_name="127.0.0.1", server_port=int(os.environ.get("PORT", 7860)),
                allowed_paths=[str(SS.out_dir)], theme=THEME, css=CSS, head=HEAD, footer_links=[])
