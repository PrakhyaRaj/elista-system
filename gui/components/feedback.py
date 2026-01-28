"""
Feedback Component for GUI
Handles user feedback collection and storage
"""

import streamlit as st
import pandas as pd
from pathlib import Path
from datetime import datetime
import json


class FeedbackCollector:
    """Collects and stores user feedback"""
    
    def __init__(self, feedback_file: str = "data/feedback.csv"):
        """Initialize feedback collector"""
        self.feedback_file = Path(feedback_file)
        self.feedback_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Initialize feedback file if not exists
        if not self.feedback_file.exists():
            df = pd.DataFrame(columns=[
                'timestamp', 'user_id', 'item_id', 'feedback_type', 
                'recommendation_score', 'session_id'
            ])
            df.to_csv(self.feedback_file, index=False)
    
    def record_feedback(self, user_id: str, item_id: str, 
                       feedback_type: str, score: float = None):
        """Record user feedback"""
        
        # Create feedback entry
        feedback = {
            'timestamp': datetime.now().isoformat(),
            'user_id': user_id,
            'item_id': item_id,
            'feedback_type': feedback_type,  # 'like', 'dislike', 'click', 'purchase'
            'recommendation_score': score,
            'session_id': st.session_state.get('session_id', 'unknown')
        }
        
        # Append to file
        df = pd.read_csv(self.feedback_file)
        df = pd.concat([df, pd.DataFrame([feedback])], ignore_index=True)
        df.to_csv(self.feedback_file, index=False)
        
        return True
    
    def get_user_feedback(self, user_id: str) -> pd.DataFrame:
        """Get all feedback for a user"""
        df = pd.read_csv(self.feedback_file)
        return df[df['user_id'] == user_id]
    
    def get_item_feedback(self, item_id: str) -> pd.DataFrame:
        """Get all feedback for an item"""
        df = pd.read_csv(self.feedback_file)
        return df[df['item_id'] == item_id]
    
    def get_feedback_stats(self) -> dict:
        """Get overall feedback statistics"""
        df = pd.read_csv(self.feedback_file)
        
        if len(df) == 0:
            return {
                'total_feedback': 0,
                'likes': 0,
                'dislikes': 0,
                'like_ratio': 0.0
            }
        
        stats = {
            'total_feedback': len(df),
            'likes': len(df[df['feedback_type'] == 'like']),
            'dislikes': len(df[df['feedback_type'] == 'dislike']),
        }
        
        total = stats['likes'] + stats['dislikes']
        stats['like_ratio'] = stats['likes'] / total if total > 0 else 0.0
        
        return stats


def render_feedback_buttons(item_id: str, user_id: str = None, 
                            score: float = None, key_prefix: str = ""):
    """Render feedback buttons for an item"""
    
    col1, col2 = st.columns(2)
    
    feedback_collector = FeedbackCollector()
    
    with col1:
        if st.button("👍 Like", key=f"{key_prefix}_like_{item_id}"):
            feedback_collector.record_feedback(
                user_id or "anonymous",
                item_id,
                "like",
                score
            )
            st.success("Thanks for your feedback!")
            return "like"
    
    with col2:
        if st.button("👎 Dislike", key=f"{key_prefix}_dislike_{item_id}"):
            feedback_collector.record_feedback(
                user_id or "anonymous",
                item_id,
                "dislike",
                score
            )
            st.info("Thanks for your feedback!")
            return "dislike"
    
    return None


def display_feedback_stats():
    """Display feedback statistics"""
    
    feedback_collector = FeedbackCollector()
    stats = feedback_collector.get_feedback_stats()
    
    st.markdown("### 📊 User Feedback Statistics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Feedback", stats['total_feedback'])
    
    with col2:
        st.metric("👍 Likes", stats['likes'])
    
    with col3:
        st.metric("👎 Dislikes", stats['dislikes'])
    
    with col4:
        st.metric("Like Ratio", f"{stats['like_ratio']*100:.1f}%")


def export_feedback(output_file: str = "feedback_export.json"):
    """Export feedback data"""
    
    feedback_collector = FeedbackCollector()
    df = pd.read_csv(feedback_collector.feedback_file)
    
    # Convert to JSON
    feedback_data = df.to_dict(orient='records')
    
    with open(output_file, 'w') as f:
        json.dump(feedback_data, f, indent=2)
    
    return output_file
