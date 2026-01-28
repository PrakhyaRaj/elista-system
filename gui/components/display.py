"""
Display Component for GUI
Handles rendering of recommendations and items
"""

import streamlit as st
from typing import Dict, List


def display_product_card(product: Dict, rank: int = None, show_feedback: bool = True):
    """Display a single product card"""
    
    with st.container():
        # Header
        if rank:
            st.markdown(f"### {rank}. {product.get('title', product.get('item_id', 'Unknown Product'))}")
        else:
            st.markdown(f"### {product.get('title', product.get('item_id', 'Unknown Product'))}")
        
        col1, col2 = st.columns([3, 1])
        
        with col1:
            # Category
            if 'category' in product:
                st.markdown(f"**Category:** {product['category']}")
            
            # Description
            if 'description' in product and product['description']:
                description = str(product['description'])[:200]
                if len(str(product['description'])) > 200:
                    description += "..."
                st.markdown(f"**Description:** {description}")
            
            # Additional info
            if 'avg_rating' in product:
                st.markdown(f"**Average Rating:** {product['avg_rating']:.2f} ⭐")
            
            if 'num_ratings' in product:
                st.markdown(f"**Number of Reviews:** {product['num_ratings']}")
        
        with col2:
            # Score if available
            if 'score' in product:
                score_color = "#1f77b4" if product['score'] > 0.5 else "#ff7f0e"
                st.markdown(
                    f"<div style='background-color:{score_color};color:white;"
                    f"padding:10px;border-radius:10px;text-align:center;'>"
                    f"Score<br><b>{product['score']:.3f}</b></div>",
                    unsafe_allow_html=True
                )
            
            # Feedback buttons
            if show_feedback:
                if st.button("👍", key=f"like_{product.get('item_id')}_{rank}"):
                    st.success("Feedback recorded!")
                
                if st.button("👎", key=f"dislike_{product.get('item_id')}_{rank}"):
                    st.info("Feedback recorded!")
        
        st.markdown("---")


def display_recommendations_grid(recommendations: List[Dict], cols: int = 2):
    """Display recommendations in a grid layout"""
    
    columns = st.columns(cols)
    
    for i, rec in enumerate(recommendations):
        with columns[i % cols]:
            display_product_card(rec, rank=i+1, show_feedback=True)


def display_explanation_box(explanations: List[str]):
    """Display explanation box"""
    
    if not explanations:
        return
    
    st.markdown("**💡 Why this recommendation?**")
    
    for explanation in explanations:
        st.markdown(f"- {explanation}")


def display_metric_card(title: str, value: str, delta: str = None, icon: str = "📊"):
    """Display a metric card"""
    
    st.markdown(
        f"""
        <div style='background-color:white;padding:20px;border-radius:10px;
                    box-shadow:0 2px 4px rgba(0,0,0,0.1);text-align:center;'>
            <div style='font-size:2rem;'>{icon}</div>
            <div style='font-size:0.9rem;color:#666;margin-top:10px;'>{title}</div>
            <div style='font-size:2rem;font-weight:bold;color:#1f77b4;margin-top:5px;'>{value}</div>
            {f"<div style='font-size:0.8rem;color:#28a745;margin-top:5px;'>{delta}</div>" if delta else ""}
        </div>
        """,
        unsafe_allow_html=True
    )


def display_model_contribution(sources: List[str]):
    """Display which models contributed to recommendation"""
    
    icons = {
        'collaborative': '👥',
        'content': '📝',
        'visual': '🖼️'
    }
    
    st.markdown("**Model Contributions:**")
    
    cols = st.columns(len(sources))
    for col, source in zip(cols, sources):
        with col:
            icon = icons.get(source, '🤖')
            st.markdown(f"{icon} {source.title()}")
