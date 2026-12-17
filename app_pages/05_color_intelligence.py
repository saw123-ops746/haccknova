"""Page 5: Colour Intelligence — dominant palette extraction, HEX codes, and colour theory."""

from __future__ import annotations

import json

import plotly.express as px
import streamlit as st

from src.color_engine import extract_dominant_colors, recommend_complementary_colors
from src.database import upsert_ai_feature
from src.trend_analytics import compute_category_distribution
from src.ui_helpers import (
    clear_all_app_caches,
    get_catalog_cached,
    get_square_thumbnail,
    render_color_swatches,
    style_plotly_fig,
)

df = get_catalog_cached()
st.caption("Analyze dataset colour distribution and extract live K-Means HEX palettes with complementary colour pairings.")

col_chart, col_tool = st.columns([1.2, 1.4])

with col_chart:
    with st.container(border=True):
        st.subheader("Catalog base colour distribution (Top 15)")
        c_df = compute_category_distribution(df, "baseColour", top_n=15)
        fig = px.bar(
            c_df.sort_values("count"),
            x="count",
            y="baseColour",
            orientation="h",
            text="share_pct",
            labels={"baseColour": "Base colour", "count": "Products", "share_pct": "Share (%)"},
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        st.plotly_chart(
            style_plotly_fig(fig, height=430),
            width="stretch",
            alt="Top 15 product base colours in catalog",
        )

with col_tool:
    with st.container(border=True):
        st.subheader("Live product palette & complementary theory")
        valid = df[(df["image_status"] == "valid") & df["local_path"].notna()]
        if valid.empty:
            st.warning("No validated local images found yet.")
        else:
            sel_id = st.selectbox(
                "Choose a product image",
                options=valid["id"].tolist(),
                format_func=lambda x: f"#{x} — {valid.loc[valid['id'] == x, 'productDisplayName'].iloc[0]} ({valid.loc[valid['id'] == x, 'baseColour'].iloc[0]})",
                key="color_intel_pid",
            )
            n_colors = st.slider("Palette colours (K)", min_value=3, max_value=7, value=5, key="color_intel_k")
            row = valid[valid["id"] == sel_id].iloc[0]

            c_img, c_pal = st.columns([1, 1.5])
            with c_img:
                thumb = get_square_thumbnail(row["local_path"], size=(240, 240), fallback_url=row.get("link"))
                if thumb is not None:
                    st.image(thumb, width="stretch", alt=str(row["productDisplayName"]))
            with c_pal:
                if st.button("Extract & save palette", type="primary", icon=":material/palette:", key="color_intel_extract"):
                    palette = extract_dominant_colors(str(row["local_path"]), n_colors=int(n_colors))
                    if palette:
                        comp = [p["hex"] for p in recommend_complementary_colors(palette[0]["hex"])["pairings"]]
                        upsert_ai_feature(
                            int(sel_id),
                            dominant_colors=palette,
                            primary_hex=palette[0]["hex"],
                            complementary_hex=comp,
                        )
                        clear_all_app_caches()
                        st.session_state["last_extracted_palette"] = (int(sel_id), palette)

                if (
                    "last_extracted_palette" in st.session_state
                    and st.session_state["last_extracted_palette"][0] == int(sel_id)
                ):
                    palette = st.session_state["last_extracted_palette"][1]
                elif row.get("dominant_colors_json"):
                    palette = json.loads(row["dominant_colors_json"])
                else:
                    palette = extract_dominant_colors(str(row["local_path"]), n_colors=int(n_colors))

                st.markdown("**Dominant HEX palette:**")
                render_color_swatches(palette)

                if palette:
                    theory = recommend_complementary_colors(palette[0]["hex"])
                    st.markdown(f"**Complementary & harmonious pairings for `{theory['source_hex']}` ({theory['source_name']}):**")
                    pair_chips = [
                        {"hex": p["hex"], "name": f"{p['role']} ({p['name']})", "share": None}
                        for p in theory["pairings"]
                    ]
                    render_color_swatches(pair_chips)
