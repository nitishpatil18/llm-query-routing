import json
import os

import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

load_dotenv(".env")

MODELS = {"small": "openai/gpt-oss-20b", "large": "openai/gpt-oss-120b"}
PRICE = {  # USD per token (prompt, completion), from the provider's listing
    "small": (0.000000075, 0.0000003),
    "large": (0.00000015, 0.0000006),
}
CAP = 4096

st.set_page_config(page_title="Cost-aware LLM cascade", layout="wide")


@st.cache_resource
def get_client():
    return Groq(api_key=os.environ["GROQ_API_KEY"])


@st.cache_data
def load_bench():
    d = np.load("data/router_features_v2.npz", allow_pickle=True)
    tiers = [str(t) for t in d["tiers"]]
    S, L = tiers.index("small"), tiers.index("large")
    c = d["correct"]
    return (c[:, S].astype(float), c[:, L].astype(float),
            d["cost"][:, S], d["cost"][:, L], d["ctok"][:, S])


@st.cache_data
def load_trace():
    with open("data/benchmark_v2.json") as f:
        bench = {r["id"]: r for r in json.load(f)}
    latest = {}
    with open("results/run_results_v2.jsonl") as f:
        for line in f:
            r = json.loads(line)
            latest[(r["id"], r["tier"])] = r
    items = []
    for rid, row in bench.items():
        sm, lg = latest.get((rid, "small")), latest.get((rid, "large"))
        if sm and lg and "error" not in sm and "error" not in lg:
            items.append({"row": row, "small": sm, "large": lg})
    return items


def call(tier, question, cap=CAP):
    r = get_client().chat.completions.create(
        model=MODELS[tier],
        messages=[{"role": "user", "content": question}],
        max_completion_tokens=cap,
    )
    pp, cp = PRICE[tier]
    ch = r.choices[0]
    return {
        "text": ch.message.content or "",
        "finish": ch.finish_reason,
        "ptok": r.usage.prompt_tokens,
        "ctok": r.usage.completion_tokens,
        "cost": r.usage.prompt_tokens * pp + r.usage.completion_tokens * cp,
    }


st.title("Adaptive cost-aware LLM query routing")
st.caption("Cascade: call the small model first; escalate to the large model only if the small one runs out of its token budget without answering.")

with st.sidebar:
    st.header("Settings")
    mult = st.slider("Hypothetical large-model price multiplier", 1, 20, 1,
                     help="Scales the large model's price to show how the saving changes if the big model were costlier. 1 = real Groq prices.")
    compare = st.checkbox("Also run the large model on every question (measured baseline, uses quota)")
    demo_cap = st.slider("Small model token cap (demo only)", 128, CAP, CAP, step=128,
                         help="The frozen rule uses 4096. Lower it to force the small model to run out of budget and watch the escalation.")
    st.write("Small: openai/gpt-oss-20b")
    st.write("Large: openai/gpt-oss-120b")

tab1, tab2, tab3, tab4 = st.tabs(["Live cascade", "Benchmark evidence", "Question trace", "Gemini pool"])

with tab1:
    q = st.text_area("Question", height=120, placeholder="Ask anything, e.g. a math word problem or a knowledge question")
    if st.button("Run cascade", type="primary") and q.strip():
        try:
            with st.spinner("Calling the small model..."):
                s = call("small", q, demo_cap)
            escalate = s["finish"] == "length"
            big = None
            if escalate or compare:
                with st.spinner("Calling the large model..."):
                    big = call("large", q)
        except Exception as e:
            code = getattr(e, "status_code", None)
            if code == 429:
                st.error("Rate limit reached (429): the daily token quota for one model is used up. Wait and retry.")
            else:
                st.error(f"API call failed ({type(e).__name__}, status {code}).")
            st.stop()

        if escalate:
            st.warning(f"The small model hit the {demo_cap}-token cap without finishing, so the rule escalates to the large model.")
        else:
            st.success("The small model finished within the cap, so its answer is kept.")

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Small model")
            st.write(f"{s['ctok']} completion tokens | finish: {s['finish']} | cost ${s['cost']:.6f}")
            st.write(s["text"] or "(no final answer: the token budget ran out while reasoning)")
        with c2:
            st.subheader("Large model")
            if big is None:
                st.write("Not called.")
            else:
                tag = "used for the final answer" if escalate else "reference only"
                st.write(f"{big['ctok']} completion tokens | finish: {big['finish']} | cost ${big['cost']:.6f} ({tag})")
                st.write(big["text"] or "(no final answer: the token budget ran out while reasoning)")

        casc = s["cost"] + (mult * big["cost"] if escalate else 0.0)
        m1, m2, m3 = st.columns(3)
        m1.metric("Cascade cost", f"${casc:.6f}")
        if big is not None:
            always_large = mult * big["cost"]
            m2.metric("Always-large cost (measured)", f"${always_large:.6f}")
            m3.metric("Saved vs always-large", f"{(1 - casc / always_large) * 100:.1f}%")
        st.caption(f"Large-model price multiplier in use: x{mult}" + (" (hypothetical)" if mult != 1 else " (real prices)"))

with tab2:
    cs, cl, ps, pl, cts = load_bench()
    n = len(cs)
    trunc = cts >= CAP
    st.caption(f"{n} benchmark questions answered by both models (MMLU, MMLU-Pro, GSM8K, MATH-500 numeric). Truncated answers count as wrong.")
    acc_c = np.where(trunc, cl, cs).mean()

    def policy_costs(m):
        return {
            "always-small": ps.sum(),
            "always-large": m * pl.sum(),
            "cascade (escalate if capped)": ps.sum() + m * pl[trunc].sum(),
        }

    costs = policy_costs(mult)
    accs = {"always-small": cs.mean(), "always-large": cl.mean(), "cascade (escalate if capped)": acc_c}
    rows = [{"policy": k, "accuracy": f"{accs[k]:.3f}", "cost (USD)": f"{costs[k]:.4f}",
             "saved vs always-large": f"{(1 - costs[k] / costs['always-large']) * 100:.1f}%"} for k in costs]
    st.subheader(f"Results at large-model price x{mult}")
    st.dataframe(pd.DataFrame(rows), hide_index=True)

    a, b, c = st.columns(3)
    a.metric("Small truncated", f"{trunc.sum()} of {n}", f"{trunc.mean() * 100:.1f}%", delta_color="off")
    b.metric("Large correct on those", f"{cl[trunc].mean() * 100:.0f}%" if trunc.any() else "n/a")
    c.metric("Cost ratio large/small", f"{mult * pl.sum() / ps.sum():.1f}x")

    grid = list(range(1, 21))
    chart = pd.DataFrame({k: [policy_costs(m)[k] for m in grid] for k in costs}, index=pd.Index(grid, name="large price multiplier"))
    st.subheader("Total cost vs large-model price (hypothetical multiplier)")
    st.line_chart(chart)
    st.info("At real prices the large model is only about 1.3x the cost of the small one, so the saving is small. As the price gap grows, the cascade's saving grows. The multiplier is hypothetical; accuracy and token counts are the measured values.")


with tab3:
    items = load_trace()
    st.caption("Replays one benchmark question from the recorded runs. No API calls are made.")
    sources = sorted({it["row"]["source"] for it in items})
    f1, f2, f3 = st.columns(3)
    src = f1.selectbox("Source", ["all"] + sources)
    only_esc = f2.checkbox("Only questions where the cap rule escalates")
    only_gap = f3.checkbox("Only questions where small is wrong and large is right")
    view = [it for it in items
            if (src == "all" or it["row"]["source"] == src)
            and (not only_esc or it["small"]["completion_tokens"] >= CAP)
            and (not only_gap or (not it["small"]["correct"] and it["large"]["correct"]))]
    if not view:
        st.warning("No questions match these filters.")
    else:
        labels = [f"{i + 1}. [{it['row']['source']}] {it['row']['question'][:70]}".replace("\n", " ")
                  for i, it in enumerate(view)]
        pick = st.selectbox(f"Question ({len(view)} match)", range(len(view)), format_func=lambda i: labels[i])
        it = view[pick]
        row, sm, lg = it["row"], it["small"], it["large"]
        st.markdown(f"**Question ({row['source']})**")
        st.write(row["question"])
        if row.get("choices"):
            for i, ch in enumerate(row["choices"]):
                st.write(f"{'ABCDEFGHIJ'[i]}. {ch}")
        st.write(f"Reference answer: {row['answer']}")

        def price(rec, tier):
            pp, cp = PRICE[tier]
            return rec["prompt_tokens"] * pp + rec["completion_tokens"] * cp

        def call_row(step, tier, rec, called):
            return {"step": step, "model": MODELS[tier], "called in cascade": called,
                    "finish": rec.get("finish_reason", "n/a"), "prompt tok": rec["prompt_tokens"],
                    "completion tok": rec["completion_tokens"], "latency (s)": rec.get("latency_s"),
                    "cost (USD)": f"{price(rec, tier):.6f}", "answer": str(rec.get("parsed_answer")),
                    "correct": "yes" if rec["correct"] else "no"}

        esc = sm["completion_tokens"] >= CAP
        st.subheader("Trace")
        st.dataframe(pd.DataFrame([
            call_row("1. small call", "small", sm, "yes"),
            call_row("3. large call (only if escalated)", "large", lg, "yes" if esc else "no, recorded for reference"),
        ]), hide_index=True)
        if esc:
            st.warning(f"Step 2, cap rule: the small model used {sm['completion_tokens']} tokens (cap {CAP}) without finishing, so the cascade escalates to the large model.")
        else:
            st.success(f"Step 2, cap rule: the small model finished with {sm['completion_tokens']} tokens (cap {CAP}), so its answer is kept and the large model is not called.")

        final = lg if esc else sm
        casc = price(sm, "small") + (mult * price(lg, "large") if esc else 0.0)
        always_l = mult * price(lg, "large")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Final answer from", "large" if esc else "small")
        m2.metric("Final answer correct", "yes" if final["correct"] else "no")
        m3.metric("Cascade cost", f"${casc:.6f}")
        m4.metric("Always-large cost", f"${always_l:.6f}", f"{(1 - casc / always_l) * 100:.1f}% saved", delta_color="off")
        st.caption(f"Recorded benchmark run. Large-model price multiplier in use: x{mult}" + (" (hypothetical)" if mult != 1 else " (real prices)") + ". Truncated answers count as wrong.")


# ---------- Gemini pool tab (recorded runs, no API calls) ----------
GPRICE = {"small": (0.25, 1.50), "large": (1.50, 9.00)}  # USD per 1M tokens (input, output incl. thinking), list prices


def gcost(tier, rec):
    pi, po = GPRICE[tier]
    return (rec["prompt_tokens"] * pi + rec["completion_tokens"] * po) / 1e6


@st.cache_data
def load_gemini():
    from collections import Counter
    with open("data/benchmark_v2.json") as f:
        bench = {r["id"]: r for r in json.load(f)}
    latest = {}
    with open("results/run_results_gemini.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if "error" not in r:
                latest[(r["id"], r["tier"])] = r
    samples = {}
    with open("results/run_samples_gemini.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if "error" not in r:
                samples.setdefault(r["id"], {})[r["k"]] = r
    items = []
    for rid, row in bench.items():
        if row["source"] not in ("mmlu", "mmlupro"):
            continue
        sm, lg, sp = latest.get((rid, "small")), latest.get((rid, "large")), samples.get(rid, {})
        if sm and lg and len(sp) == 4:
            smp = [sp[k] for k in sorted(sp)]
            answers = [sm.get("parsed_answer")] + [x.get("parsed_answer") for x in smp]
            share = Counter(answers).most_common(1)[0][1] / len(answers)
            items.append({"row": row, "small": sm, "large": lg, "samples": smp, "answers": answers, "share": share})
    return items


with tab4:
    gitems = load_gemini()
    ng = len(gitems)
    st.caption(f"Second model pool: gemini-3.1-flash-lite (small) vs gemini-3.5-flash (large) on {ng} multiple-choice questions (MMLU, MMLU-Pro). "
               "Replays recorded runs, no API calls. Costs are list price computed from token counts; the free tier billed $0. "
               "The sidebar settings apply to the Groq pool only.")
    gs = np.array([it["small"]["correct"] for it in gitems], dtype=float)
    gl = np.array([it["large"]["correct"] for it in gitems], dtype=float)
    cs_ = np.array([gcost("small", it["small"]) for it in gitems])
    cl_ = np.array([gcost("large", it["large"]) for it in gitems])
    srcn = np.array([it["row"]["source"] for it in gitems])
    share = np.array([it["share"] for it in gitems])

    grows = []
    for name in ["mmlu", "mmlupro", "all"]:
        m = np.ones(ng, dtype=bool) if name == "all" else srcn == name
        grows.append({"source": name, "n": int(m.sum()), "small acc": f"{gs[m].mean():.3f}", "large acc": f"{gl[m].mean():.3f}",
                      "small $/q": f"{cs_[m].mean():.5f}", "large $/q": f"{cl_[m].mean():.5f}",
                      "large/small cost": f"{cl_[m].sum() / cs_[m].sum():.1f}x"})
    st.subheader("Pool results")
    st.dataframe(pd.DataFrame(grows), hide_index=True)

    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Small wrong, large right", int(((gs == 0) & (gl == 1)).sum()))
    h2.metric("Small right, large wrong", int(((gs == 1) & (gl == 0)).sum()))
    h3.metric("Both right", int(((gs == 1) & (gl == 1)).sum()))
    h4.metric("Both wrong", int(((gs == 0) & (gl == 0)).sum()))
    orc_acc = ((gs == 1) | (gl == 1)).mean()
    orc_cost = np.where(gs == 1, cs_, np.where(gl == 1, cl_, cs_)).sum() / cl_.sum()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Oracle accuracy", f"{orc_acc:.3f}")
    k2.metric("Oracle cost vs always-large", f"{orc_cost:.3f}x")
    k3.metric("Unanimous (5 of 5 agree)", int((share == 1.0).sum()))
    k4.metric("Small answers disagree", int((share < 1.0).sum()))

    st.subheader("Learned router vs random mixing")
    st.caption("Reported results from src/gemini_eval.py: logistic regression on question embeddings, 5-fold out-of-fold scores averaged over 5 fold seeds. "
               "Gap = accuracy points above the random-mix line at equal cost, bootstrap 95% CI. Scores are cross-validated over all 275 questions, not frozen and tested on later data.")
    st.dataframe(pd.DataFrame([
        {"escalated": "10%", "cost (x always-large)": "0.15", "accuracy": "0.778", "random mix": "0.769", "gap [95% CI]": "+0.9 [-0.9, +2.7]"},
        {"escalated": "20%", "cost (x always-large)": "0.29", "accuracy": "0.822", "random mix": "0.790", "gap [95% CI]": "+3.2 [+0.8, +5.6]"},
        {"escalated": "30%", "cost (x always-large)": "0.38", "accuracy": "0.847", "random mix": "0.804", "gap [95% CI]": "+4.4 [+1.7, +6.9]"},
        {"escalated": "40%", "cost (x always-large)": "0.49", "accuracy": "0.869", "random mix": "0.820", "gap [95% CI]": "+4.9 [+2.3, +7.4]"},
        {"escalated": "50%", "cost (x always-large)": "0.60", "accuracy": "0.873", "random mix": "0.835", "gap [95% CI]": "+3.8 [+1.3, +6.2]"},
    ]), hide_index=True)

    st.subheader("Question trace (self-consistency rule)")
    st.caption("Rule shown: the small model answers 5 times (the original plus 4 samples); if the answers disagree, escalate to the large model. "
               "This rule was not confirmed on held-out questions (see README); it is shown to illustrate the signal, not as a recommendation.")
    gsrcs = sorted({it["row"]["source"] for it in gitems})
    g1, g2, g3 = st.columns(3)
    gsrc = g1.selectbox("Source", ["all"] + gsrcs, key="g_src")
    g_gap = g2.checkbox("Only questions where small is wrong and large is right", key="g_gap")
    g_dis = g3.checkbox("Only questions where the 5 small answers disagree", key="g_dis")
    gview = [it for it in gitems
             if (gsrc == "all" or it["row"]["source"] == gsrc)
             and (not g_gap or (not it["small"]["correct"] and it["large"]["correct"]))
             and (not g_dis or it["share"] < 1.0)]
    if not gview:
        st.warning("No questions match these filters.")
    else:
        glabels = [f"{i + 1}. [{it['row']['source']}] {it['row']['question'][:70]}".replace("\n", " ") for i, it in enumerate(gview)]
        gpick = st.selectbox(f"Question ({len(gview)} match)", range(len(gview)), format_func=lambda i: glabels[i], key="g_pick")
        it = gview[gpick]
        row, sm, lg, smp = it["row"], it["small"], it["large"], it["samples"]
        st.markdown(f"**Question ({row['source']})**")
        st.write(row["question"])
        if row.get("choices"):
            for i, ch in enumerate(row["choices"]):
                st.write(f"{'ABCDEFGHIJ'[i]}. {ch}")
        st.write(f"Reference answer: {row['answer']}")

        samp_cost = sum(gcost("small", x) for x in smp)
        st.dataframe(pd.DataFrame([
            {"step": "1. small call (original answer)", "model": "gemini-3.1-flash-lite", "prompt tok": sm["prompt_tokens"],
             "completion tok": str(sm["completion_tokens"]), "answer": str(sm.get("parsed_answer")),
             "correct": "yes" if sm["correct"] else "no", "cost (USD)": f"{gcost('small', sm):.6f}"},
            {"step": "2. four extra small samples", "model": "gemini-3.1-flash-lite", "prompt tok": sum(x["prompt_tokens"] for x in smp),
             "completion tok": str(sum(x["completion_tokens"] for x in smp)), "answer": ", ".join(str(x.get("parsed_answer")) for x in smp),
             "correct": "n/a", "cost (USD)": f"{samp_cost:.6f}"},
            {"step": "4. large call (only if escalated)", "model": "gemini-3.5-flash", "prompt tok": lg["prompt_tokens"],
             "completion tok": f"{lg['completion_tokens']} (thinking {lg['thinking_tokens']})", "answer": str(lg.get("parsed_answer")),
             "correct": "yes" if lg["correct"] else "no", "cost (USD)": f"{gcost('large', lg):.6f}"},
        ]), hide_index=True)

        esc_g = it["share"] < 1.0
        agree = round(it["share"] * len(it["answers"]))
        if esc_g:
            st.warning(f"Step 3, consistency rule: only {agree} of {len(it['answers'])} small answers agree, so the rule escalates to the large model.")
        else:
            st.success("Step 3, consistency rule: all 5 small answers agree, so the original small answer is kept and the large model is not called.")
        final_g = lg if esc_g else sm
        rule_cost = gcost("small", sm) + samp_cost + (gcost("large", lg) if esc_g else 0.0)
        always_g = gcost("large", lg)
        n1, n2, n3, n4 = st.columns(4)
        n1.metric("Final answer from", "large" if esc_g else "small")
        n2.metric("Final answer correct", "yes" if final_g["correct"] else "no")
        n3.metric("Rule cost (incl. sampling)", f"${rule_cost:.6f}")
        n4.metric("Always-large cost", f"${always_g:.6f}", f"{(1 - rule_cost / always_g) * 100:.1f}% saved", delta_color="off")
        st.caption("Recorded runs at list price. Sampling cost is charged on every question.")
