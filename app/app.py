"""StyleSense Gradio app.  Run from the project folder:  python app/app.py

Set STYLESENSE_SHARE=0 to skip the public share link (local only).
Hugging Face Spaces: point `app_file: app/app.py` in the Space README (future work).
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import gradio as gr  # noqa: E402

from src.pipeline import StyleSense  # noqa: E402

print("Loading model, gallery and FAISS index ...")
SS = StyleSense()
META = SS.gallery.meta
print(f"Ready: {len(META)} gallery products, {len(SS.clf.types)} article types.")

EXAMPLES = sorted(str(p) for p in (SS.out_dir / "examples").glob("*.jpg"))
CHOICES = {c: ["Auto"] + sorted(v for v in META[c].unique() if v != "Unknown") for c in ["gender", "usage", "season"]}


def caption(i, score=None, extra=""):
    r = META.iloc[i]
    s = f"{r.articleType} · {r.baseColour}"
    if score is not None:
        s += f" · sim {score:.2f}"
    return s + (f"\n{extra}" if extra else "")


def run(img, gender, usage, season):
    if img is None:
        raise gr.Error("Please upload an image (or click an example) first.")
    out = SS.analyse(img, overrides={"gender": gender, "usage": usage, "season": season})
    p, ctx = out["pred"], out["context"]
    top_types = dict(sorted(p["type_probs"].items(), key=lambda kv: -kv[1])[:5])
    top_cols = dict(sorted(p["colour_probs"].items(), key=lambda kv: -kv[1])[:5])
    summary = (f"### Predicted: **{p['type']}** ({p['type_probs'][p['type']]:.0%}) · "
               f"**{p['colour']}** ({p['colour_probs'][p['colour']]:.0%})\n"
               f"Outfit group: **{out['group']}** · Context used for outfit rules "
               f"(auto-inferred from nearest products unless overridden): "
               f"gender **{ctx['gender']}**, usage **{ctx['usage']}**, season **{ctx['season']}**")
    similar = [(SS.gallery.image_path(s["idx"]), caption(s["idx"], s["score"])) for s in out["similar"]]
    look = [(SS.gallery.image_path(s["idx"]), caption(s["idx"], extra=s["reason"])) for s in out["look"]]
    if not look:
        summary += "\n\n_No outfit items passed the rules for this item — try overriding the context._"
    return summary, top_types, top_cols, out["heatmap"], similar, look


with gr.Blocks(title="StyleSense") as demo:
    gr.Markdown("# 👗 StyleSense — Visual Search & Complete-the-Look\n"
                "Upload a product photo (single item on a plain background works best). "
                "The model was fine-tuned on Kaggle's cloud GPU; this app runs it on CPU.")
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(type="pil", label="Upload a product image", height=320)
            with gr.Accordion("Outfit context (optional overrides)", open=False):
                g_dd = gr.Dropdown(CHOICES["gender"], value="Auto", label="Gender")
                u_dd = gr.Dropdown(CHOICES["usage"], value="Auto", label="Usage / occasion")
                s_dd = gr.Dropdown(CHOICES["season"], value="Auto", label="Season")
            btn = gr.Button("Analyse", variant="primary")
            if EXAMPLES:
                gr.Examples(EXAMPLES, inputs=inp, label="Examples (test images the model never saw)")
        with gr.Column(scale=2):
            summary = gr.Markdown()
            with gr.Row():
                types_out = gr.Label(label="Article type (top 5)")
                cols_out = gr.Label(label="Colour (top 5)")
                cam_out = gr.Image(label="Grad-CAM: where the model looked", height=260)
    gr.Markdown("## 🔍 Top-8 visually similar products (FAISS cosine similarity)")
    sim_out = gr.Gallery(columns=8, height="auto", object_fit="contain")
    gr.Markdown("## ✨ Complete the Look (rule-based: gender, usage, season, colour harmony, ranked by embedding similarity)")
    look_out = gr.Gallery(columns=3, height="auto", object_fit="contain")

    outputs = [summary, types_out, cols_out, cam_out, sim_out, look_out]
    btn.click(run, [inp, g_dd, u_dd, s_dd], outputs)
    inp.upload(run, [inp, g_dd, u_dd, s_dd], outputs)

if __name__ == "__main__":
    share = os.environ.get("STYLESENSE_SHARE", "1") != "0"
    demo.launch(share=share, server_name="127.0.0.1", server_port=int(os.environ.get("PORT", 7860)),
                allowed_paths=[str(SS.out_dir)])  # let Gradio serve gallery/example images
