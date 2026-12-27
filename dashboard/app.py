"""Adversarial attack dashboard.

    .venv\\Scripts\\streamlit run dashboard\\app.py

Tabs:
  Live attack      pick a model and an attack, generate test sentences, watch them get attacked
  Model compare    one sentence, one attack, several models side by side
  Results          everything under results/ (model x attack heatmap, per-class, examples)
  Batch monitor    progress of a run.py batch that is running right now
"""

from __future__ import annotations

import random
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from advattack.config import RESULTS_DIR, load_config  # noqa: E402
from advattack.dashboard import (  # noqa: E402
    ATTACK_SPEED,
    LIVE_ATTACKS,
    active_runs,
    all_runs,
    diff_html,
    live_record,
    read_records,
    render_text,
)

st.set_page_config(page_title="TLINK Adversarial Attack Dashboard", page_icon="🛡️", layout="wide")

st.markdown(
    """
<style>
.block-container {padding-top: 3.2rem;}
.card {border:1px solid rgba(128,128,128,.25); border-radius:10px; padding:.75rem 1rem; margin:.5rem 0;}
.card.successful {border-left:6px solid #e5484d;}
.card.failed {border-left:6px solid #30a46c;}
.card.skipped {border-left:6px solid #8b8d98;}
.card.error {border-left:6px solid #f76b15;}
.badge {display:inline-block; padding:.08rem .5rem; border-radius:999px; font-size:.78rem; font-weight:600; margin-right:.4rem;}
.badge.successful {background:#e5484d22; color:#e5484d;}
.badge.failed {background:#30a46c22; color:#30a46c;}
.badge.skipped {background:#8b8d9822; color:#8b8d98;}
.badge.error {background:#f76b1522; color:#f76b15;}
.sent {font-size:1.02rem; line-height:1.75;}
.meta {font-size:.82rem; opacity:.75;}
del.rm {color:#e5484d; text-decoration:line-through; background:#e5484d14; padding:0 .15rem; border-radius:3px;}
ins.add {color:#30a46c; text-decoration:none; font-weight:700; background:#30a46c1f; padding:0 .15rem; border-radius:3px;}
.mk {border-radius:4px; padding:0 .25rem; font-weight:600;}
.mk sub {font-size:.6rem; opacity:.7; margin-left:.1rem;}
.mk-e {background:#3e63dd26; color:#3e63dd;}
.mk-t {background:#8e4ec626; color:#8e4ec6;}
</style>
""",
    unsafe_allow_html=True,
)

RESULT_LABEL = {
    "successful": "ATTACK SUCCEEDED",
    "failed": "MODEL HELD",
    "skipped": "SKIPPED (already wrong)",
    "error": "ERROR",
}


# ------------------------------------------------------------------ cached resources


@st.cache_resource(show_spinner=False)
def get_config():
    return load_config()


@st.cache_resource(show_spinner="Loading test split…")
def get_dataset():
    from advattack.data import load_split

    d = get_config()["dataset"]
    ds = load_split(d["name"], d["split"])
    texts = [str(x) for x in ds[d["text_field"]]]
    labels = [str(x) for x in ds[d["label_field"]]]
    return texts, labels


@st.cache_resource(show_spinner=False, max_entries=4)
def get_target(name: str, device: str):
    from advattack.data import fewshot_examples
    from advattack.targets import build_target

    cfg = get_config()
    spec = next(t for t in cfg["targets"] if t["name"] == name)
    runtime = {**cfg["runtime"], "device": device}
    fewshot = []
    if spec["type"] == "ollama" and int(spec.get("fewshot", 0)):
        d = cfg["dataset"]
        fewshot = fewshot_examples(d["name"], d["text_field"], d["label_field"], int(runtime["seed"]))
    _, labels = get_dataset()
    return build_target(spec, runtime, sorted(set(labels)), fewshot)


@st.cache_resource(show_spinner=False, max_entries=6)
def get_attack(target_name: str, device: str, attack_name: str, protect: bool, budget: int | None):
    from advattack.attacks import build_attack

    spec = next(t for t in get_config()["targets"] if t["name"] == target_name)
    budget = budget or spec.get("query_budget")
    return build_attack(attack_name, get_target(target_name, device), protect, budget)


@st.cache_data(ttl=20, show_spinner=False)
def cached_runs(_stamp: int):
    return all_runs(RESULTS_DIR)


def available_targets() -> list[dict]:
    out = []
    for t in get_config()["targets"]:
        if t["type"] == "hf":
            ckpt = ROOT / t["checkpoint"]
            if ckpt.exists():
                out.append(t)
        elif t["type"] == "ollama":
            out.append(t)
    return out


def target_label(t: dict) -> str:
    return f"{t['name']}  (LLM via Ollama, slow)" if t["type"] == "ollama" else t["name"]


# ------------------------------------------------------------------ rendering


def prob_chart(rec: dict, id2label: dict[int, str]) -> go.Figure:
    labels = [id2label[i] for i in sorted(id2label)]
    fig = go.Figure()
    fig.add_bar(name="before", x=labels, y=rec["original_probs"], marker_color="#3e63dd")
    if rec["result_type"] != "skipped":
        fig.add_bar(name="after", x=labels, y=rec["perturbed_probs"], marker_color="#e5484d")
    fig.update_layout(barmode="group", height=210, margin=dict(l=10, r=10, t=10, b=10),
                      yaxis=dict(range=[0, 1], title="probability"), legend=dict(orientation="h", y=1.15))
    return fig


def result_card(rec: dict, idx: int | None = None, id2label: dict[int, str] | None = None, show_probs=False):
    rt = rec["result_type"]
    head = f"#{idx} " if idx is not None else ""
    gold = rec.get("label") or rec.get("ground_truth_output")
    before = rec.get("original_output")
    after = rec.get("perturbed_output")
    pred = f"gold <b>{gold}</b> · model said <b>{before}</b>"
    if rt == "successful":
        pred += f" → <b style='color:#e5484d'>{after}</b>"
    extras = []
    if rec.get("pct_words_changed") is not None:
        extras.append(f"{rec['pct_words_changed']:.0f}% words changed")
    if rec.get("num_queries"):
        extras.append(f"{rec['num_queries']} queries")
    if rec.get("seconds") is not None:
        extras.append(f"{rec['seconds']:.1f}s")
    text = rec.get("text") or rec.get("original_text")
    body = diff_html(text, rec.get("perturbed_text")) if rt == "successful" else render_text(text)
    err = f"<div class='meta'>{rec.get('error', '')}</div>" if rt == "error" else ""
    st.markdown(
        f"<div class='card {rt}'><span class='badge {rt}'>{head}{RESULT_LABEL.get(rt, rt)}</span>"
        f"<span class='meta'>{pred} &nbsp;·&nbsp; {' · '.join(extras)}</span>"
        f"<div class='sent'>{body}</div>{err}</div>",
        unsafe_allow_html=True,
    )
    if show_probs and id2label and "original_probs" in rec:
        with st.expander("Class probabilities before / after"):
            st.plotly_chart(prob_chart(rec, id2label), width="stretch", key=f"p{idx}{time.time_ns()}")


def metric_row(slot, counts: dict, total: int):
    s, f, k, e = counts["successful"], counts["failed"], counts["skipped"], counts["error"]
    attacked = s + f
    with slot.container():
        c = st.columns(6)
        c[0].metric("Done", f"{s + f + k + e}/{total}")
        c[1].metric("Attack succeeded", s)
        c[2].metric("Model held", f)
        c[3].metric("Skipped", k, help="Model was already wrong before the attack, so there is nothing to flip.")
        c[4].metric("Attack success rate", f"{100 * s / attacked:.0f}%" if attacked else "–")
        done = s + f + k
        c[5].metric("Accuracy: clean → attacked",
                    f"{100 * attacked / done:.0f}% → {100 * f / done:.0f}%" if done else "–")


# ------------------------------------------------------------------ sidebar

cfg = get_config()
targets = available_targets()
st.sidebar.title("🛡️ Attack dashboard")
st.sidebar.caption(f"Dataset: `{cfg['dataset']['name'].split('/')[-1]}` · split `{cfg['dataset']['split']}`")
device = st.sidebar.radio("Device for live attacks", ["auto", "cpu"], horizontal=True,
                          help="'auto' uses the GPU. Pick 'cpu' if a long batch is using the GPU.")
protect = st.sidebar.checkbox("Protect entity markers", value=True,
                              help="Never edit <e1>/<e2>/<t1> tags or the words inside them.")
running = active_runs(RESULTS_DIR)
if running:
    st.sidebar.warning(f"A batch is running ({running[0]['attack']} / {running[0]['model']}). "
                       "Live attacks share the GPU with it and will slow it a little.")

texts, labels = get_dataset()
label_names = sorted(set(labels))

PAGES = ["⚔️ Live attack", "⚖️ Model compare", "📊 Results", "📡 Batch monitor"]
page = st.segmented_control("Page", PAGES, default=PAGES[0], key="page", label_visibility="collapsed") or PAGES[0]

# ------------------------------------------------------------------ live attack

if page == PAGES[0]:
    st.subheader("Live attack")
    c1, c2, c3, c4 = st.columns([2, 2, 1, 1])
    tnames = [t["name"] for t in targets]
    tname = c1.selectbox("Model", tnames, format_func=lambda n: target_label(next(t for t in targets if t["name"] == n)))
    aname = c2.selectbox("Attack", LIVE_ATTACKS, format_func=lambda a: f"{a} — {ATTACK_SPEED[a]}")
    n = c3.number_input("Sentences", 1, 50, 8)
    budget = c4.number_input("Query budget", 0, 5000, 0, step=100, help="0 = recipe default")

    src = st.radio("Input", ["Random test sentences", "Type my own sentence"], horizontal=True)
    if src == "Random test sentences":
        g1, g2 = st.columns([1, 3])
        balanced = g2.checkbox("Balance across relation types", value=True)
        if g1.button("🎲 Generate sentences", width="stretch") or "live_examples" not in st.session_state:
            from advattack.data import sample_indices

            idx = sample_indices(labels, int(n), random.randrange(10**9), stratify=balanced)
            random.shuffle(idx)
            st.session_state.live_examples = [{"text": texts[i], "label": labels[i]} for i in idx]
            st.session_state.pop("live_results", None)
        examples = st.session_state.live_examples
        st.dataframe(pd.DataFrame(examples).rename(columns={"text": "sentence", "label": "gold relation"}),
                     width="stretch", hide_index=True, height=min(38 * (len(examples) + 1), 320))
    else:
        own = st.text_area("Sentence (mark the two items with <e1>…</e1> and <e2>…</e2> or <t1>…</t1>)",
                           "The company <e1>announced</e1> the merger two days after the board <e2>approved</e2> it.")
        gold = st.selectbox("Correct relation of e1 to the other item", label_names,
                            index=label_names.index("AFTER") if "AFTER" in label_names else 0)
        examples = [{"text": own, "label": gold}]

    go_btn = st.button("⚔️ Start attack", type="primary", width="stretch")
    metrics_slot = st.empty()
    progress_slot = st.empty()
    results_area = st.container()

    if go_btn:
        from textattack.shared import AttackedText

        with st.spinner(f"Loading {tname} and {aname} (first time only)…"):
            try:
                target = get_target(tname, device)
                attack = get_attack(tname, device, aname, protect, int(budget) or None)
            except Exception as e:  # noqa: BLE001
                st.error(f"Could not load: {e}")
                st.stop()
        label2id = {v: k for k, v in target.id2label.items()}
        counts = {"successful": 0, "failed": 0, "skipped": 0, "error": 0}
        recs = []
        metric_row(metrics_slot, counts, len(examples))
        bar = progress_slot.progress(0.0, text="Starting…")
        for i, ex in enumerate(examples, 1):
            bar.progress((i - 1) / len(examples), text=f"Attacking sentence {i}/{len(examples)}…")
            t0 = time.time()
            try:
                res = attack.attack(AttackedText(ex["text"]), label2id[ex["label"]])
                rec = live_record(ex["text"], ex["label"], res, target.id2label, time.time() - t0)
            except Exception as e:  # noqa: BLE001
                rec = {"text": ex["text"], "label": ex["label"], "result_type": "error",
                       "error": f"{type(e).__name__}: {e}", "seconds": time.time() - t0}
            counts[rec["result_type"]] += 1
            recs.append(rec)
            metric_row(metrics_slot, counts, len(examples))
            with results_area:
                result_card(rec, i, target.id2label, show_probs=True)
        bar.progress(1.0, text=f"Done: {len(examples)} sentences in {sum(r['seconds'] for r in recs):.0f}s")
        st.session_state.live_results = {"recs": recs, "counts": counts, "model": tname, "attack": aname,
                                         "id2label": target.id2label}
    elif st.session_state.get("live_results"):
        lr = st.session_state.live_results
        metric_row(metrics_slot, lr["counts"], len(lr["recs"]))
        progress_slot.caption(f"Last run: {lr['attack']} on {lr['model']}")
        with results_area:
            for i, rec in enumerate(lr["recs"], 1):
                result_card(rec, i, lr["id2label"], show_probs=True)
        st.download_button("⬇️ Download these results (CSV)", pd.DataFrame(lr["recs"]).to_csv(index=False),
                           file_name=f"live_{lr['attack']}_{lr['model']}.csv")

# ------------------------------------------------------------------ model compare

if page == PAGES[1]:
    st.subheader("Same sentence, same attack, different models")
    hf_names = [t["name"] for t in targets if t["type"] == "hf"]
    m1, m2 = st.columns([3, 2])
    chosen = m1.multiselect("Models", hf_names, default=hf_names[:3])
    c_attack = m2.selectbox("Attack ", [a for a in LIVE_ATTACKS if "slow" not in ATTACK_SPEED[a]],
                            format_func=lambda a: f"{a} — {ATTACK_SPEED[a]}")
    if st.button("🎲 Pick a random test sentence") or "cmp_box" not in st.session_state:
        i = random.randrange(len(texts))
        st.session_state.cmp_box, st.session_state.cmp_gold = texts[i], labels[i]
    c_text = st.text_area("Sentence", key="cmp_box", height=140)
    c_gold = st.selectbox("Correct relation", label_names, key="cmp_gold")
    if st.button("⚔️ Attack all selected models", type="primary") and chosen:
        from textattack.shared import AttackedText

        cols = st.columns(len(chosen))
        for col, name in zip(cols, chosen):
            with col:
                st.markdown(f"#### {name}")
                with st.spinner("Attacking…"):
                    try:
                        tgt = get_target(name, device)
                        att = get_attack(name, device, c_attack, protect, None)
                        t0 = time.time()
                        res = att.attack(AttackedText(c_text), {v: k for k, v in tgt.id2label.items()}[c_gold])
                        rec = live_record(c_text, c_gold, res, tgt.id2label, time.time() - t0)
                    except Exception as e:  # noqa: BLE001
                        st.error(f"{type(e).__name__}: {e}")
                        continue
                result_card(rec, None, tgt.id2label)
                st.plotly_chart(prob_chart(rec, tgt.id2label), width="stretch", key=f"cmp-{name}")

# ------------------------------------------------------------------ results explorer

if page == PAGES[2]:
    st.subheader("Saved results")
    runs = [r for r in cached_runs(int(time.time() // 20)) if r["valid"] and r.get("N", 0)]
    if not runs:
        st.info("No results yet. Run: python run.py --attack pwws")
    else:
        df = pd.DataFrame(runs)
        df["ASR %"] = (100 * df["attack_success_rate"]).round(1)
        df["clean acc %"] = (100 * df["original_accuracy"]).round(1)
        df["acc under attack %"] = (100 * df["accuracy_under_attack"]).round(1)
        df["status"] = df.apply(lambda r: "complete" if r["complete"] else f"running {r['done']}/{r['expected']}", axis=1)
        show_unprot = st.checkbox("Include the unprotected-marker ablation (pwws_unprotected)", value=False)
        view = df if show_unprot else df[~df["attack"].str.endswith("_unprotected")]

        k = st.columns(4)
        k[0].metric("Runs", len(view))
        k[1].metric("Examples attacked", int(view["done"].sum()))
        by_attack = view.groupby("attack")["ASR %"].mean()
        by_model = view.groupby("model")["ASR %"].mean()
        k[2].metric(f"Strongest attack · mean ASR {by_attack.max():.1f}%", by_attack.idxmax())
        k[3].metric(f"Most robust model · mean ASR {by_model.min():.1f}%", by_model.idxmin())

        order = view.groupby("attack")["ASR %"].mean().sort_values(ascending=False).index.tolist()
        piv = view.pivot_table(index="attack", columns="model", values="ASR %").reindex(order)
        fig = px.imshow(piv, text_auto=".1f", color_continuous_scale="Reds", aspect="auto",
                        labels=dict(color="ASR %"), title="Attack success rate (%) — higher means the model is easier to fool")
        fig.update_layout(height=90 + 42 * len(piv), plot_bgcolor="rgba(128,128,128,0.15)")
        fig.update_xaxes(side="top", title=None)
        st.caption("Empty cell = run not finished or not valid yet.")
        st.plotly_chart(fig, width="stretch")

        st.markdown("##### Accuracy before and under each attack")
        sel_model = st.selectbox("Model", sorted(view["model"].unique()))
        mv = view[view["model"] == sel_model].set_index("attack").reindex(order).dropna(subset=["ASR %"]).reset_index()
        bar = go.Figure()
        bar.add_bar(name="clean accuracy", x=mv["attack"], y=mv["clean acc %"], marker_color="#3e63dd")
        bar.add_bar(name="accuracy under attack", x=mv["attack"], y=mv["acc under attack %"], marker_color="#e5484d")
        bar.update_layout(barmode="group", height=340, yaxis_title="%", margin=dict(t=20))
        st.plotly_chart(bar, width="stretch")

        st.markdown("##### Which relation types break most?")
        sel_attack = st.selectbox("Attack", order)
        rows = []
        for r in runs:
            if r["attack"] == sel_attack:
                for lab, pc in r.get("per_class", {}).items():
                    if pc.get("attack_success_rate") is not None:
                        rows.append({"model": r["model"], "relation": lab, "ASR %": 100 * pc["attack_success_rate"],
                                     "n": pc["n"]})
        if rows:
            pc = pd.DataFrame(rows).pivot_table(index="relation", columns="model", values="ASR %")
            st.plotly_chart(px.imshow(pc, text_auto=".0f", color_continuous_scale="Reds", aspect="auto",
                                      labels=dict(color="ASR %")).update_layout(height=60 + 40 * len(pc)),
                            width="stretch")
            st.caption("Per-class numbers rest on few examples (200 sampled in total), so treat small classes loosely.")

        st.markdown("##### Browse adversarial examples")
        b1, b2, b3 = st.columns(3)
        bm = b1.selectbox("Model ", sorted(view["model"].unique()), key="bm")
        ba = b2.selectbox("Attack  ", order, key="ba")
        bt = b3.selectbox("Show", ["successful", "failed", "skipped"], key="bt")
        path = view[(view["model"] == bm) & (view["attack"] == ba)]["path"]
        if len(path):
            recs = [r for r in read_records(Path(path.iloc[0]) / "attacks.jsonl") if r.get("result_type") == bt]
            if bt == "successful":
                recs.sort(key=lambda r: r.get("pct_words_changed") or 100)
            st.caption(f"{len(recs)} {bt} examples" + (" (fewest words changed first)" if bt == "successful" else ""))
            for i, r in enumerate(recs[:15], 1):
                result_card(r, i)

        with st.expander("Full table"):
            cols = ["attack", "model", "status", "N", "clean acc %", "acc under attack %", "ASR %",
                    "avg_perturbed_word_pct", "avg_num_queries", "num_error"]
            st.dataframe(view[cols].sort_values(["attack", "model"]), width="stretch", hide_index=True)
            st.download_button("⬇️ Download CSV", view[cols].to_csv(index=False), file_name="attack_results.csv")

# ------------------------------------------------------------------ batch monitor

if page == PAGES[3]:
    st.subheader("Batch monitor")
    st.caption("Follows a `run.py` batch as it writes results. Refreshes every 10 seconds.")

    @st.fragment(run_every=10)
    def monitor():
        live = active_runs(RESULTS_DIR)
        if not live:
            st.info("No batch is running right now (no results file updated in the last 30 minutes).")
            return
        for r in live:
            recs = read_records(Path(r["path"]) / "attacks.jsonl")
            st.markdown(f"#### {r['attack']} → {r['model']}")
            st.progress(r["done"] / r["expected"], text=f"{r['done']} / {r['expected']} examples")
            secs = [x.get("seconds", 0) for x in recs[-20:]]
            rate = sum(secs) / len(secs) if secs else 0
            left = rate * (r["expected"] - r["done"])
            c = st.columns(5)
            c[0].metric("Attack succeeded", r.get("num_success", 0))
            c[1].metric("Model held", r.get("num_fail", 0))
            c[2].metric("Skipped", r.get("num_skip", 0))
            c[3].metric("Attack success rate so far", f"{100 * r.get('attack_success_rate', 0):.1f}%")
            c[4].metric("Time left (est.)", f"{left / 3600:.1f} h" if left > 3600 else f"{left / 60:.0f} min")
            st.caption(f"~{rate:.0f}s per example (last 20) · last update {datetime.fromtimestamp(r['updated']):%H:%M:%S}")
            st.markdown("**Latest examples**")
            for i, rec in enumerate(reversed(recs[-5:])):
                result_card(rec, r["done"] - i)

    monitor()
