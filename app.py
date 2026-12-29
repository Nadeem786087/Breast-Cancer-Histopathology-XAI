"""Read-only, aggregate explorer. No medical images or patient uploads."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from ui.style import cards, header


@st.cache_data
def report():
    return json.loads(Path(__file__).with_name("metrics.json").read_text())


def main():
    header(
        "Breast histopathology",
        "BIOMEDICAL IMAGING",
        "Inspect case-level calibration and test whether masking highlighted patches changes the model score.",
    )
    d = report()
    choice = st.sidebar.selectbox("Pooling method", ["Attention", "Uniform"])
    st.sidebar.caption("Aggregate results only · BreaKHis 40× subset · No clinical use")
    s = d["scores"][choice]
    cards(
        [
            ("Case groups", d["cases"]),
            ("Images", d["images"]),
            ("ROC AUC", f"{s['auc']:.3f}"),
            ("Brier score", f"{s['brier']:.3f}"),
        ]
    )
    a, b, c = st.tabs(["Calibration", "Grad-CAM audit", "Model card"])
    with a:
        st.subheader(choice + " pooling")
        st.caption(
            f"Case bootstrap 95% AUC interval {s['ci'][0]:.3f} to {s['ci'][1]:.3f} · Expected calibration error {s['ece']:.3f}"
        )
        frame = pd.DataFrame(s["bins"])
        st.line_chart(frame, x="predicted", y="observed", color="#087A73")
        st.dataframe(frame, hide_index=True, width="stretch")
        st.caption(
            "Mean score and observed positive fraction per nonempty bin. Small bins make calibration estimates unstable."
        )
    with b:
        st.write(
            "The audit always refers to the attention model. The target is the malignant-class score. A useful ranking should lower deletion area and raise insertion area relative to random order."
        )
        for col, metric in zip(st.columns(2), ["deletion", "insertion"]):
            col.markdown("**" + metric.title() + " · fraction of patches changed**")
            col.line_chart(
                pd.DataFrame(
                    {k: d[k][metric] for k in ["Grad-CAM", "Random"]},
                    index=[0.0, 0.25, 0.5, 0.75, 1.0],
                )
            )
        st.write("Zero activation maps", d["flat_maps"])
    with c:
        st.write(
            "Five folds stratified by case label. Grouping uses filename year and numeric case stem. Patient identity was not independently verified. Predictions are averaged within each held-out group before scoring."
        )
        st.dataframe(pd.DataFrame(d["folds"]), hide_index=True, width="stretch")
        st.warning(
            "Small exploratory subset. No external evaluation, diagnostic recommendation or evidence of lesion localisation."
        )
        st.download_button(
            "Download aggregate results", json.dumps(d, indent=2), "metrics.json"
        )


if __name__ == "__main__":
    main()
