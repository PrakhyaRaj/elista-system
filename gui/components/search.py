"""
Search Component for GUI
Handles product search functionality
"""

import streamlit as st
import pandas as pd
from typing import List, Dict


def search_products(query: str, metadata: pd.DataFrame, limit: int = 10) -> List[Dict]:
    """Search products by title or description"""
    if metadata is None or query == "":
        return []
    
    query = query.lower()
    
    # Search in title
    title_matches = metadata[
        metadata['title'].str.lower().str.contains(query, na=False)
    ]
    
    # Search in description if available
    if 'description' in metadata.columns:
        desc_matches = metadata[
            metadata['description'].str.lower().str.contains(query, na=False)
        ]
        
        # Combine results
        results = pd.concat([title_matches, desc_matches]).drop_duplicates()
    else:
        results = title_matches
    
    # Convert to list of dicts
    products = []
    for _, row in results.head(limit).iterrows():
        products.append(row.to_dict())
    
    return products


def render_search_bar():
    """Render search bar component"""
    col1, col2 = st.columns([4, 1])
    
    with col1:
        query = st.text_input(
            "Search Products",
            placeholder="Enter product name or keywords...",
            label_visibility="collapsed"
        )
    
    with col2:
        search_button = st.button("🔍 Search", type="primary")
    
    return query, search_button


def display_search_results(results: List[Dict]):
    """Display search results"""
    if not results:
        st.info("No products found")
        return
    
    st.markdown(f"### Found {len(results)} products")
    
    for product in results:
        with st.expander(f"📦 {product.get('title', 'Unknown Product')}"):
            col1, col2 = st.columns([3, 1])
            
            with col1:
                if 'category' in product:
                    st.markdown(f"**Category:** {product['category']}")
                
                if 'description' in product and product['description']:
                    description = str(product['description'])[:200] + "..."
                    st.markdown(f"**Description:** {description}")
                
                st.markdown(f"**Product ID:** {product['item_id']}")
            
            with col2:
                if st.button("View Similar", key=f"similar_{product['item_id']}"):
                    st.session_state['view_similar'] = product['item_id']
                    st.rerun()
