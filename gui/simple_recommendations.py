"""
Simplified Recommendation Functions for Search & Similar Tab
Clean implementation matching user's original design
"""

import pandas as pd
import numpy as np
import streamlit as st


def display_product_card(item_id, metadata, score=None, reason=None, rank=None):
    """Display a single product card with image and details"""
    item_data = metadata[metadata['item_id'] == item_id]
    
    if len(item_data) == 0:
        st.warning(f"Product {item_id} not found")
        return
    
    item = item_data.iloc[0]
    title = str(item.get('title', item_id))[:80]
    image_url = item.get('image', None)
    rating = item.get('overall', 'N/A')
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        # Display image - try real URL first, fallback to emoji icon
        image_displayed = False
        
        # Try to display real image if URL exists
        if pd.notna(image_url) and str(image_url) not in ['nan', 'None', '']:
            try:
                st.image(str(image_url), width=150)
                image_displayed = True
            except:
                pass
        
        # Fallback to emoji icon if no image
        if not image_displayed:
            try:
                # Assign icon based on product ID hash
                icons = ['📦', '📘', '🎧', '💿', '📱', '⌨️', '🖱️', '🎮', '📷', '🔌']
                icon = icons[hash(item_id) % len(icons)]
                
                # Create colored container with icon
                colors = ['#4CAF50', '#2196F3', '#FF9800', '#E91E63', '#9C27B0', '#00BCD4', '#FFC107', '#795548']
                color = colors[hash(item_id) % len(colors)]
                
                st.markdown(f"""
                    <div style='background-color: {color}; 
                                width: 150px; 
                                height: 150px; 
                                display: flex; 
                                align-items: center; 
                                justify-content: center; 
                                border-radius: 10px;
                                font-size: 60px;'>
                        {icon}
                    </div>
                """, unsafe_allow_html=True)
            except:
                # Ultimate fallback
                st.markdown("### 📦")
    
    with col2:
        if rank:
            st.markdown(f"### #{rank}. {title}")
        else:
            st.markdown(f"### {title}")
        
        st.write(f"**Product ID:** `{item_id}`")
        st.write(f"**Rating:** ⭐ {rating}")
        
        if score is not None:
            st.write(f"**Match Score:** {score:.3f}")
        
        if reason:
            st.info(f"💡 **Why?** {reason}")
    
    st.divider()


def content_based_recommend(product_id, content_model, metadata, top_k=5):
    """Get similar products using content-based filtering with specific explanations"""
    try:
        similar_items = content_model.get_similar_items(product_id, n=top_k)
        
        if similar_items and len(similar_items) > 0:
            # Get source product category for context
            source_category = 'Unknown'
            if metadata is not None:
                source_data = metadata[metadata['item_id'] == product_id]
                if len(source_data) > 0:
                    source_category = source_data.iloc[0].get('category', 'Unknown')
            
            # Add specific reasons with relative rankings (scores are typically 99.5-100%)
            results_with_reasons = []
            import random
            reason_templates = [
                "{strength} - {score_str} content match{category_match}",
                "{strength}: Similar features and attributes{category_match} ({score_str})",
                "{strength} based on text/category analysis - {score_str}{category_match}",
                "{strength}: Matching content profile ({score_str}){category_match}"
            ]
            
            for rank, (item_id, score) in enumerate(similar_items, 1):
                # Get target category
                target_category = 'Unknown'
                if metadata is not None:
                    target_data = metadata[metadata['item_id'] == item_id]
                    if len(target_data) > 0:
                        target_category = target_data.iloc[0].get('category', 'Unknown')
                
                # Use relative ranking since absolute scores don't vary much
                if rank == 1:
                    strength = "Best match"
                elif rank == 2:
                    strength = "2nd closest"
                elif rank == 3:
                    strength = "3rd match"
                else:
                    strength = f"#{rank} similar"
                
                # Show score with precision to reveal small differences
                score_pct = score * 100
                score_str = f"{score_pct:.3f}%" if score >= 0.999 else f"{score_pct:.2f}%"
                
                category_match = " (same format)" if source_category == target_category else " (different format)"
                
                # Use different template for each item
                template = reason_templates[rank % len(reason_templates)]
                reason = template.format(strength=strength, score_str=score_str, category_match=category_match)
                results_with_reasons.append((item_id, score, reason))
            
            strategy = f"Content-based from '{source_category}' (ranked by text+feature similarity)"
            return results_with_reasons, strategy
        else:
            return [], "No similar products found"
    except Exception as e:
        st.error(f"Content-based error: {e}")
        return [], str(e)


def popular_recommend(train_df, metadata, top_k=10, category=None, min_reviews=5, min_rating=3.0, 
                     popularity_weight=0.6, rating_weight=0.4):
    """Get popular items with demographic filtering and weighted scoring"""
    try:
        # Calculate item statistics with demographics
        popularity = train_df.groupby('item_id').agg(
            avg_rating=('rating', 'mean'),
            review_count=('rating', 'count'),
            rating_std=('rating', 'std')
        ).reset_index()
        
        # Apply demographic filters (min reviews and rating thresholds)
        popularity = popularity[
            (popularity['review_count'] >= min_reviews) &
            (popularity['avg_rating'] >= min_rating)
        ]
        
        if len(popularity) == 0:
            return [], "No items match demographic criteria", pd.DataFrame()
        
        # Merge with metadata
        result = metadata.merge(popularity, on='item_id', how='inner')
        
        # Filter by category if specified
        if category and category != 'All':
            result = result[result['category'] == category]
        
        if len(result) == 0:
            return [], f"No items in category '{category}'", pd.DataFrame()
        
        # Normalize for weighted demographic score (using MIN-MAX normalization)
        min_reviews = result['review_count'].min()
        max_reviews = result['review_count'].max()
        min_rating = result['avg_rating'].min()
        max_rating = result['avg_rating'].max()
        
        # Avoid division by zero
        if max_reviews > min_reviews:
            result['norm_popularity'] = (result['review_count'] - min_reviews) / (max_reviews - min_reviews)
        else:
            result['norm_popularity'] = 0.5
        
        if max_rating > min_rating:
            result['norm_rating'] = (result['avg_rating'] - min_rating) / (max_rating - min_rating)
        else:
            result['norm_rating'] = 0.5
        
        # Combined demographic score with actual variation
        result['demographic_score'] = (
            popularity_weight * result['norm_popularity'] +
            rating_weight * result['norm_rating']
        )
        
        # Ensure unique items before sorting (in case of duplicates)
        result = result.drop_duplicates(subset=['item_id'], keep='first')
        
        # Sort and get top K
        top_items = result.nlargest(min(top_k, len(result)), 'demographic_score')
        
        # Build results with specific reasons for each item
        results_with_reasons = []
        for idx, item in enumerate(top_items.iterrows(), 1):
            _, item = item
            score = item['demographic_score']
            # Vary the explanation format
            if idx % 3 == 0:
                reason = f"Quality + Popularity: {item['avg_rating']:.1f}⭐ ({int(item['review_count'])} reviews) - Score: {score:.3f}"
            elif idx % 3 == 1:
                reason = f"{item['avg_rating']:.1f}⭐ rating | {int(item['review_count'])} reviews | Demographic score: {score:.3f}"
            else:
                reason = f"Rating {item['avg_rating']:.1f}/5.0 with {int(item['review_count'])} reviews (demographic: {score:.3f})"
            results_with_reasons.append((item['item_id'], score, reason))
        
        # Build strategy description
        strategy = f"Demographics: {popularity_weight*100:.0f}% popularity + {rating_weight*100:.0f}% rating"
        if category and category != 'All':
            strategy += f" | Category: {category}"
        strategy += f" | Filters: {min_reviews}+ reviews, {min_rating:.1f}+ rating"
        
        return results_with_reasons, strategy, top_items
    except Exception as e:
        st.error(f"Popularity error: {e}")
        return [], str(e), pd.DataFrame()


def category_recommend(category, train_df, metadata, top_k=10):
    """Get popular items in a specific category"""
    try:
        # Get items in category
        cat_items = metadata[metadata['category'] == category]
        
        if len(cat_items) == 0:
            return [], f"No items found in category: {category}", pd.DataFrame()
        
        # Get popularity stats
        popularity = train_df.groupby('item_id').agg(
            avg_rating=('rating', 'mean'),
            review_count=('rating', 'count')
        ).reset_index()
        
        # Merge
        result = cat_items.merge(popularity, on='item_id', how='left')
        result['avg_rating'].fillna(0, inplace=True)
        result['review_count'].fillna(0, inplace=True)
        result['score'] = result['avg_rating'] * np.log1p(result['review_count'])
        
        # Get top items
        top_items = result.nlargest(top_k, 'score')[['item_id', 'avg_rating', 'review_count', 'score']]
        
        reason = f"Top products in {category} category sorted by rating and popularity"
        
        return list(top_items[['item_id', 'score']].itertuples(index=False, name=None)), reason, top_items
    except Exception as e:
        st.error(f"Category error: {e}")
        return [], str(e), pd.DataFrame()


def hybrid_recommend(ensemble, metadata, train_df, product_id=None, category=None, 
                    top_k=10, min_reviews=5, min_rating=3.0):
    """Hybrid recommendation dispatcher"""
    
    if product_id:
        # Content-based
        return content_based_recommend(product_id, ensemble.content_model, metadata, top_k)
    
    elif category and category != 'All':
        # Category-based
        return category_recommend(category, train_df, metadata, top_k)
    
    else:
        # Cold-start (popular)
        return popular_recommend(train_df, metadata, top_k, category, min_reviews, min_rating)
