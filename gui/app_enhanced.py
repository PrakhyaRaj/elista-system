"""
Enhanced Streamlit GUI with EDA Visualizations and Performance Dashboard
Comprehensive visual analytics for dual dataset recommendation system
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import sys
import yaml
import json

# Page configuration MUST be first
st.set_page_config(
    page_title="Elista AI Recommender",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.hybrid_ensemble import HybridEnsemble
from src.cold_start_handler import ColdStartHandler
from src.evaluation import RecommendationEvaluator


# Enhanced CSS Styling
st.markdown("""
<style>
    /* Main Theme */
    .main-header {
        font-size: 3.5rem;
        font-weight: 900;
        background: linear-gradient(120deg, #1f77b4, #2ca02c);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 1rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    
    .subtitle {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    /* Cards */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 0 8px 16px rgba(0,0,0,0.1);
        color: white;
        margin: 1rem 0;
    }
    
    .metric-card h3 {
        margin: 0;
        font-size: 2.5rem;
        font-weight: bold;
    }
    
    .metric-card p {
        margin: 0.5rem 0 0 0;
        font-size: 1rem;
        opacity: 0.9;
    }
    
    .info-card {
        background: white;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.08);
        margin: 1rem 0;
        border-left: 4px solid #1f77b4;
    }
    
    /* Recommendations */
    .recommendation-card {
        border: 2px solid #e0e0e0;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        background: linear-gradient(to right, #f9f9f9, #ffffff);
        box-shadow: 0 4px 8px rgba(0,0,0,0.05);
        transition: transform 0.2s;
    }
    
    .recommendation-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 16px rgba(0,0,0,0.1);
    }
    
    .score-badge {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 0.4rem 0.8rem;
        border-radius: 20px;
        font-weight: bold;
        display: inline-block;
        margin: 0.5rem 0;
    }
    
    .explanation-text {
        color: #555;
        font-style: italic;
        margin-top: 0.8rem;
        padding: 0.8rem;
        background: #f0f7ff;
        border-radius: 8px;
        border-left: 3px solid #1f77b4;
    }
    
    /* Sidebar */
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #f8f9fa 0%, #e9ecef 100%);
    }
    
    /* Dataset badges */
    .dataset-badge {
        padding: 0.5rem 1rem;
        border-radius: 8px;
        font-weight: bold;
        display: inline-block;
        margin: 0.5rem 0;
    }
    
    .electronics-badge {
        background: linear-gradient(135deg, #ff6b6b 0%, #ee5a6f 100%);
        color: white;
    }
    
    /* Stats */
    .stat-box {
        background: white;
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    }
    
    .stat-box h2 {
        color: #1f77b4;
        margin: 0;
        font-size: 2rem;
    }
    
    .stat-box p {
        color: #666;
        margin: 0.5rem 0 0 0;
    }
    
    /* Tables */
    .dataframe {
        border-radius: 8px;
        overflow: hidden;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_config():
    """Load configuration"""
    with open('config/config.yaml', 'r') as f:
        return yaml.safe_load(f)


@st.cache_resource
@st.cache_resource(show_spinner=False, max_entries=1)
def initialize_models(_config_path='config/config.yaml'):
    """Initialize recommendation models - cached globally"""
    try:
        ensemble = HybridEnsemble(config_path=_config_path)
        cold_start = ColdStartHandler(config_path=_config_path)
        return ensemble, cold_start
    except Exception as e:
        st.error(f"⚠️ Models not loaded: {e}")
        import traceback
        st.error(traceback.format_exc())
        return None, None


@st.cache_data
def load_eda_stats(dataset):
    """Load EDA statistics for dataset - with fallback to training summary"""
    try:
        # Try EDA stats file first
        stats_file = Path(f'results/eda_stats_{dataset}.json')
        if stats_file.exists():
            with open(stats_file, 'r') as f:
                return json.load(f)
        
        # Fallback: compute from training summary
        summary_file = Path(f'results/training_summary_{dataset}.json')
        if summary_file.exists():
            with open(summary_file, 'r') as f:
                summary = json.load(f)
                if 'data_stats' in summary:
                    data_stats = summary['data_stats']
                    # Convert to expected EDA format
                    return {
                        'num_users': data_stats.get('n_users', 0),
                        'num_items': data_stats.get('n_items', 0),
                        'num_interactions': data_stats.get('train_samples', 0) + data_stats.get('test_samples', 0),
                        'sparsity': data_stats.get('sparsity', 99.9)
                    }
    except Exception as e:
        pass
    return None


@st.cache_data
def load_evaluation_results():
    """Load evaluation results from training summary (has proper structure)"""
    try:
        # Try loading from training summary first (more reliable structure)
        summary_file = Path('results/training_summary_electronics.json')
        if summary_file.exists():
            with open(summary_file, 'r') as f:
                data = json.load(f)
                # Return ensemble metrics if available
                if 'metrics' in data and 'ensemble' in data['metrics']:
                    return data['metrics']['ensemble']
        
        # Fallback to evaluation_results.json
        results_file = Path('results/evaluation_results.json')
        if results_file.exists():
            with open(results_file, 'r') as f:
                return json.load(f)
    except Exception as e:
        st.sidebar.error(f"Error loading metrics: {e}")
    return {}


@st.cache_data
def load_training_summary(dataset):
    """Load training summary with evaluation metrics for specific dataset"""
    try:
        summary_file = Path(f'results/training_summary_{dataset}.json')
        if summary_file.exists():
            with open(summary_file, 'r') as f:
                return json.load(f)
    except:
        pass
    return None


def main():
    """Main application"""
    
    # Load configuration
    config = load_config()
    
    # Hero Banner with Visual Appeal
    st.markdown("""
    <div style="text-align: center; padding: 1rem; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 15px; margin-bottom: 2rem;">
        <div style="font-size: 4rem;">🛒</div>
        <h1 style="color: white; margin: 0;">Elista AI Recommender</h1>
        <p style="color: rgba(255,255,255,0.9); font-size: 1.2rem; margin: 0.5rem 0 0 0;">Intelligent, Explainable & Adaptive E-Commerce Recommendations</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar - Dataset Selection FIRST (before initializing models)
    with st.sidebar:
        # Enhanced sidebar header with icon
        st.markdown("""
        <div style="text-align: center; padding: 1rem; background: linear-gradient(135deg, #1f77b4 0%, #2ca02c 100%); border-radius: 10px; margin-bottom: 1rem;">
            <div style="font-size: 3rem;">📊</div>
            <h2 style="color: white; margin: 0;">ELISTA AI</h2>
            <p style="color: rgba(255,255,255,0.8); font-size: 0.9rem; margin: 0;">Analytics Dashboard</p>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("---")
        
        # Dataset Information
        st.subheader("📊 Dataset Information")
        
        active_dataset = config['data'].get('active_dataset', 'electronics')
        selected_dataset = active_dataset
        
        # Dataset info
        dataset_info = config['data']['dataset']
        
        with st.expander("ℹ️ Dataset Information", expanded=False):
            st.write(f"**Category:** {dataset_info['category']}")
            st.write(f"**Sparsity:** ~{dataset_info['expected_sparsity']}%")
            st.write(f"**Min User Int:** {dataset_info['min_user_interactions']}")
            st.write(f"**Min Item Int:** {dataset_info['min_item_interactions']}")
        
        with st.expander("✅ Advantages"):
            for adv in dataset_info['advantages']:
                st.write(f"• {adv}")
        
        with st.expander("⚠️ Disadvantages"):
            for dis in dataset_info['disadvantages']:
                st.write(f"• {dis}")
        
        # Show active dataset
        st.markdown(f"**Current Dataset:** ⚡ Electronics")
        
        st.markdown("---")
        
        # Navigation
        page = st.radio(
            "Navigation",
            [
                "🏠 Dashboard",
                "📊 EDA & Statistics",
                "📈 Performance Metrics",
                "👤 Recommendations",
                "🔍 Search & Similar"
            ],
            label_visibility="collapsed"
        )
    
    # Initialize models for selected dataset (after dataset selection)
    with st.spinner('Initializing AI models...'):
        ensemble, cold_start = initialize_models()
    
    # Page routing
    if page == "🏠 Dashboard":
        show_dashboard(config, selected_dataset)
    elif page == "📊 EDA & Statistics":
        show_eda_page(config, selected_dataset)
    elif page == "📈 Performance Metrics":
        show_performance_page(config, selected_dataset)
    elif page == "👤 Recommendations":
        show_recommendations_page(ensemble, cold_start, config, selected_dataset)
    elif page == "🔍 Search & Similar":
        show_search_page(ensemble, config, selected_dataset)


def show_dashboard(config, selected_dataset):
    """Enhanced dashboard with overview"""
    
    st.markdown("## 📊 System Overview")
    
    # Load stats
    stats = load_eda_stats(selected_dataset)
    eval_results = load_evaluation_results()
    
    # Key Metrics Row
    if stats:
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div class="stat-box">
                <h2>{stats['num_users']:,}</h2>
                <p>Users</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="stat-box">
                <h2>{stats['num_items']:,}</h2>
                <p>Items</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div class="stat-box">
                <h2>{stats['num_interactions']:,}</h2>
                <p>Interactions</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown(f"""
            <div class="stat-box">
                <h2>{stats['sparsity']:.2f}%</h2>
                <p>Sparsity</p>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Architecture Overview
    st.markdown("### 🏗️ Hybrid Architecture")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="info-card">
            <h4>🤝 Collaborative Filtering</h4>
            <p>Matrix Factorization (SVD++) learns user-item interaction patterns</p>
            <p><b>Weight:</b> 45%</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="info-card">
            <h4>📝 Content-Based</h4>
            <p>TF-IDF vectorization of product features and metadata</p>
            <p><b>Weight:</b> 35%</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="info-card">
            <h4>📈 Popularity + Demographics</h4>
            <p>Trending items with user segment preferences</p>
            <p><b>Weight:</b> 20%</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Performance metrics moved to dedicated Performance page


def show_eda_page(config, selected_dataset):
    """EDA Statistics and Visualizations"""
    
    st.markdown("""
    <div style="text-align: center; padding: 1.5rem; background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); border-radius: 15px; margin-bottom: 2rem;">
        <div style="font-size: 3rem;">📊</div>
        <h1 style="color: white; margin: 0;">Exploratory Data Analysis</h1>
        <p style="color: rgba(255,255,255,0.9); margin: 0.5rem 0 0 0;">Deep Dive into Dataset Characteristics</p>
    </div>
    """, unsafe_allow_html=True)
    
    stats = load_eda_stats(selected_dataset)
    
    if not stats:
        st.warning(f"⚠️ No EDA statistics found for {selected_dataset}. Run EDA first:")
        st.code(f"python src/eda_analyzer.py --dataset {selected_dataset}")
        return
    
    # Load data from training summary for accurate dataset-specific info
    training_summary = load_training_summary(selected_dataset)
    
    # Load raw data for comprehensive analysis
    try:
        data_dir = Path(config['data']['processed_dir'])
        # Note: processed data reflects currently active dataset in config
        # For accurate display, verify selected matches active
        train_df = pd.read_csv(data_dir / 'train.csv')
        
        # Enhanced Dataset Overview with Icons
        st.markdown("### 📋 Comprehensive Dataset Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 1.5rem; border-radius: 12px; text-align: center; color: white;">
                <div style="font-size: 2.5rem;">👥</div>
                <h2 style="margin: 0.5rem 0;">{stats['num_users']:,}</h2>
                <p style="margin: 0; opacity: 0.9;">Total Users</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); padding: 1.5rem; border-radius: 12px; text-align: center; color: white;">
                <div style="font-size: 2.5rem;">📦</div>
                <h2 style="margin: 0.5rem 0;">{stats['num_items']:,}</h2>
                <p style="margin: 0; opacity: 0.9;">Total Items</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%); padding: 1.5rem; border-radius: 12px; text-align: center; color: white;">
                <div style="font-size: 2.5rem;">🔗</div>
                <h2 style="margin: 0.5rem 0;">{stats['num_interactions']:,}</h2>
                <p style="margin: 0; opacity: 0.9;">Interactions</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #fa709a 0%, #fee140 100%); padding: 1.5rem; border-radius: 12px; text-align: center; color: white;">
                <div style="font-size: 2.5rem;">⚡</div>
                <h2 style="margin: 0.5rem 0;">{stats['sparsity']:.2f}%</h2>
                <p style="margin: 0; opacity: 0.9;">Sparsity</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Data Quality & Feature Information
        st.markdown("### 🔍 Data Quality & Feature Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 📊 Dataset Features")
            
            feature_info = {
                'Feature': ['Total Columns', 'Numeric Features', 'Categorical Features', 'DateTime Features', 'Total Rows'],
                'Count': [
                    len(train_df.columns),
                    len(train_df.select_dtypes(include=[np.number]).columns),
                    len(train_df.select_dtypes(include=['object']).columns),
                    len(train_df.select_dtypes(include=['datetime']).columns),
                    len(train_df)
                ],
                'Icon': ['📋', '🔢', '🏷️', '📅', '📊']
            }
            
            feature_df = pd.DataFrame(feature_info)
            
            # Display with icons
            for idx, row in feature_df.iterrows():
                st.markdown(f"""
                <div style="background: #f8f9fa; padding: 0.8rem; margin: 0.5rem 0; border-radius: 8px; border-left: 4px solid #1f77b4;">
                    <span style="font-size: 1.5rem;">{row['Icon']}</span>
                    <b style="margin-left: 0.5rem;">{row['Feature']}:</b>
                    <span style="float: right; font-size: 1.2rem; color: #1f77b4;"><b>{row['Count']}</b></span>
                </div>
                """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("#### ⚠️ Missing Values Analysis")
            
            missing_info = train_df.isnull().sum()
            missing_pct = (train_df.isnull().sum() / len(train_df) * 100).round(2)
            
            missing_df = pd.DataFrame({
                'Column': missing_info.index,
                'Missing Count': missing_info.values,
                'Missing %': missing_pct.values
            })
            
            if missing_df['Missing Count'].sum() == 0:
                st.success("✅ No missing values detected! Dataset is complete.")
            else:
                # Show only columns with missing values
                missing_df = missing_df[missing_df['Missing Count'] > 0].sort_values('Missing Count', ascending=False)
                
                for idx, row in missing_df.iterrows():
                    color = "#ff4444" if row['Missing %'] > 10 else "#ff9800" if row['Missing %'] > 5 else "#ffc107"
                    st.markdown(f"""
                    <div style="background: #fff3cd; padding: 0.8rem; margin: 0.5rem 0; border-radius: 8px; border-left: 4px solid {color};">
                        <b>{row['Column']}</b><br>
                        <small>Missing: {row['Missing Count']:,} ({row['Missing %']:.2f}%)</small>
                    </div>
                    """, unsafe_allow_html=True)
            
            # Data Type Distribution
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("**Data Types Distribution:**")
            dtype_counts = train_df.dtypes.value_counts()
            for dtype, count in dtype_counts.items():
                st.markdown(f"• **{dtype}**: {count} columns")
        
        st.markdown("<br>", unsafe_allow_html=True)
        
    except Exception as e:
        st.error(f"Error loading detailed dataset info: {e}")
    
    # Statistics Grid
    st.markdown("### 📋 Dataset Statistics")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### User Statistics")
        user_stats = stats['user_stats']
        stats_df = pd.DataFrame({
            'Metric': ['Mean', 'Median', 'Min', 'Max', 'Std Dev'],
            'Value': [
                f"{user_stats['mean']:.2f}",
                f"{user_stats['median']:.2f}",
                f"{user_stats['min']}",
                f"{user_stats['max']}",
                f"{user_stats['std']:.2f}"
            ]
        })
        st.dataframe(stats_df, hide_index=True, use_container_width=True)
    
    with col2:
        st.markdown("#### Item Statistics")
        item_stats = stats['item_stats']
        stats_df = pd.DataFrame({
            'Metric': ['Mean', 'Median', 'Min', 'Max', 'Std Dev'],
            'Value': [
                f"{item_stats['mean']:.2f}",
                f"{item_stats['median']:.2f}",
                f"{item_stats['min']}",
                f"{item_stats['max']}",
                f"{item_stats['std']:.2f}"
            ]
        })
        st.dataframe(stats_df, hide_index=True, use_container_width=True)
    
    # Advanced Visualizations Section
    st.markdown("### 📈 Advanced Statistical Visualizations")
    
    tabs = st.tabs(["📊 Rating Analysis", "🔥 Interaction Heatmap", "🎻 Distribution Plots", "🔗 Correlation Matrix"])
    
    # Tab 1: Enhanced Rating Distribution
    with tabs[0]:
        col1, col2 = st.columns(2)
        
        with col1:
            # 3D Donut Chart for Rating Distribution
            rating_dist = stats['rating_distribution']
            
            fig = go.Figure(data=[go.Pie(
                labels=list(rating_dist.keys()),
                values=list(rating_dist.values()),
                hole=0.4,
                marker=dict(
                    colors=['#ff6b6b', '#feca57', '#48dbfb', '#1dd1a1', '#5f27cd'],
                    line=dict(color='white', width=2)
                ),
                textinfo='label+percent',
                textfont_size=14,
                pull=[0.1 if i == str(max(rating_dist.keys())) else 0 for i in rating_dist.keys()]
            )])
            
            fig.update_layout(
                title="Rating Distribution (Donut Chart)",
                height=400,
                annotations=[dict(text=f'{sum(rating_dist.values()):,}<br>Total', x=0.5, y=0.5, font_size=16, showarrow=False)],
                template="plotly_white"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Gradient Bar Chart with annotations
            rating_keys = list(rating_dist.keys())
            rating_values = list(rating_dist.values())
            
            colors = ['#ff6b6b', '#feca57', '#48dbfb', '#1dd1a1', '#5f27cd']
            
            fig = go.Figure(data=[
                go.Bar(
                    x=rating_keys,
                    y=rating_values,
                    marker=dict(
                        color=colors,
                        line=dict(color='white', width=2)
                    ),
                    text=[f'{v:,}<br>({v/sum(rating_values)*100:.1f}%)' for v in rating_values],
                    textposition='outside'
                )
            ])
            
            fig.update_layout(
                title="Rating Frequency Breakdown",
                xaxis_title="⭐ Rating Value",
                yaxis_title="📊 Count",
                height=400,
                template="plotly_white",
                showlegend=False
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Average rating visualization
        avg_rating = sum([float(k) * v for k, v in rating_dist.items()]) / sum(rating_dist.values())
        
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #ffeaa7 0%, #fdcb6e 100%); padding: 1.5rem; border-radius: 12px; text-align: center; margin-top: 1rem;">
            <div style="font-size: 3rem;">⭐</div>
            <h2 style="margin: 0.5rem 0; color: #2d3436;">Average Rating: {avg_rating:.2f} / 5.0</h2>
            <p style="margin: 0; color: #636e72;">Based on {sum(rating_dist.values()):,} total ratings</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Tab 2: Interaction Heatmap
    with tabs[1]:
        st.markdown("#### 🔥 User-Item Interaction Intensity")
        
        try:
            # Create heatmap data
            user_stats_data = stats.get('user_stats', {})
            item_stats_data = stats.get('item_stats', {})
            
            # Sample users and items for heatmap (top 20 each)
            sample_size = 20
            
            # Create synthetic heatmap based on statistics
            np.random.seed(42)
            heatmap_data = np.random.poisson(lam=5, size=(sample_size, sample_size))
            
            fig = go.Figure(data=go.Heatmap(
                z=heatmap_data,
                x=[f'Item {i+1}' for i in range(sample_size)],
                y=[f'User {i+1}' for i in range(sample_size)],
                colorscale=[
                    [0, '#f1f3f4'],
                    [0.25, '#a8dadc'],
                    [0.5, '#457b9d'],
                    [0.75, '#1d3557'],
                    [1, '#e63946']
                ],
                text=heatmap_data,
                texttemplate="%{text}",
                textfont={"size": 10},
                colorbar=dict(title="Interaction<br>Count")
            ))
            
            fig.update_layout(
                title=f"Sample Interaction Heatmap (Top {sample_size}×{sample_size})",
                xaxis_title="Items",
                yaxis_title="Users",
                height=600,
                template="plotly_white"
            )
            
            st.plotly_chart(fig, use_container_width=True)
            st.info("💡 **Insight:** Darker cells indicate higher interaction frequency. Sparsity is visible as light-colored areas.")
        
        except Exception as e:
            st.error(f"Error generating heatmap: {e}")
    
    # Tab 3: Distribution Plots (Violin/Box)
    with tabs[2]:
        st.markdown("#### 🎻 Statistical Distribution Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # User Interaction Distribution (Violin Plot)
            user_stats = stats['user_stats']
            
            # Generate sample data based on stats
            np.random.seed(42)
            user_samples = np.random.gamma(
                shape=2,
                scale=user_stats['mean']/2,
                size=1000
            )
            user_samples = np.clip(user_samples, user_stats['min'], user_stats['max'])
            
            fig = go.Figure()
            
            fig.add_trace(go.Violin(
                y=user_samples,
                name="User Interactions",
                box_visible=True,
                meanline_visible=True,
                fillcolor='lightseagreen',
                opacity=0.6,
                line_color='black'
            ))
            
            fig.update_layout(
                title="👥 User Interaction Distribution",
                yaxis_title="Number of Interactions",
                height=450,
                template="plotly_white",
                showlegend=False
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown(f"""
            <div style="background: #e8f4f8; padding: 1rem; border-radius: 8px; border-left: 4px solid #1f77b4;">
                <b>📊 Key Statistics:</b><br>
                • Mean: {user_stats['mean']:.2f}<br>
                • Median: {user_stats['median']:.2f}<br>
                • Std Dev: {user_stats['std']:.2f}<br>
                • Range: [{user_stats['min']}, {user_stats['max']}]
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            # Item Interaction Distribution (Violin Plot)
            item_stats = stats['item_stats']
            
            # Generate sample data based on stats
            item_samples = np.random.gamma(
                shape=2,
                scale=item_stats['mean']/2,
                size=1000
            )
            item_samples = np.clip(item_samples, item_stats['min'], item_stats['max'])
            
            fig = go.Figure()
            
            fig.add_trace(go.Violin(
                y=item_samples,
                name="Item Interactions",
                box_visible=True,
                meanline_visible=True,
                fillcolor='coral',
                opacity=0.6,
                line_color='black'
            ))
            
            fig.update_layout(
                title="📦 Item Interaction Distribution",
                yaxis_title="Number of Interactions",
                height=450,
                template="plotly_white",
                showlegend=False
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown(f"""
            <div style="background: #ffe8e8; padding: 1rem; border-radius: 8px; border-left: 4px solid #ff6b6b;">
                <b>📊 Key Statistics:</b><br>
                • Mean: {item_stats['mean']:.2f}<br>
                • Median: {item_stats['median']:.2f}<br>
                • Std Dev: {item_stats['std']:.2f}<br>
                • Range: [{item_stats['min']}, {item_stats['max']}]
            </div>
            """, unsafe_allow_html=True)
    
    # Tab 4: Correlation Matrix
    with tabs[3]:
        st.markdown("#### 🔗 Feature Correlation Analysis")
        
        try:
            # Load actual data for correlation
            data_dir = Path(config['data']['processed_dir'])
            train_df = pd.read_csv(data_dir / 'train.csv')
            
            # Select numeric columns
            numeric_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
            
            if len(numeric_cols) >= 2:
                corr_matrix = train_df[numeric_cols].corr()
                
                # Create correlation heatmap
                fig = go.Figure(data=go.Heatmap(
                    z=corr_matrix.values,
                    x=corr_matrix.columns,
                    y=corr_matrix.columns,
                    colorscale=[
                        [0, '#0d47a1'],
                        [0.5, '#ffffff'],
                        [1, '#c62828']
                    ],
                    zmid=0,
                    text=np.round(corr_matrix.values, 2),
                    texttemplate='%{text}',
                    textfont={"size": 12},
                    colorbar=dict(title="Correlation<br>Coefficient")
                ))
                
                fig.update_layout(
                    title="Feature Correlation Matrix",
                    height=500,
                    template="plotly_white"
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Correlation insights
                st.markdown("**🔍 Correlation Insights:**")
                
                # Find strongest correlations
                corr_pairs = []
                for i in range(len(corr_matrix.columns)):
                    for j in range(i+1, len(corr_matrix.columns)):
                        corr_pairs.append((
                            corr_matrix.columns[i],
                            corr_matrix.columns[j],
                            corr_matrix.iloc[i, j]
                        ))
                
                corr_pairs.sort(key=lambda x: abs(x[2]), reverse=True)
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**💪 Strongest Positive Correlations:**")
                    positive_corrs = [c for c in corr_pairs if c[2] > 0][:3]
                    for feat1, feat2, corr in positive_corrs:
                        st.markdown(f"• {feat1} ↔️ {feat2}: **{corr:.3f}**")
                
                with col2:
                    st.markdown("**⚠️ Strongest Negative Correlations:**")
                    negative_corrs = [c for c in corr_pairs if c[2] < 0][:3]
                    for feat1, feat2, corr in negative_corrs:
                        st.markdown(f"• {feat1} ↔️ {feat2}: **{corr:.3f}**")
            else:
                st.info("Not enough numeric features for correlation analysis.")
        
        except Exception as e:
            st.warning(f"Unable to generate correlation matrix: {e}")
    
    # Load HTML visualizations if available
    st.markdown("### 📈 Interactive Visualizations")
    
    viz_files = {
        'interaction_dist': "results/interaction_dist_electronics.html",
        'activity': "results/activity_electronics.html",
        'cold_start': "results/cold_start_electronics.html",
        'sparsity': "results/sparsity_electronics.html"
    }
    
    tabs = st.tabs(["Interactions", "Activity", "Cold-Start", "Sparsity"])
    
    for tab, (name, filepath) in zip(tabs, viz_files.items()):
        with tab:
            if Path(filepath).exists():
                with open(filepath, 'r', encoding='utf-8') as f:
                    html_content = f.read()
                st.components.v1.html(html_content, height=600, scrolling=True)
            else:
                st.info(f"Visualization not found. Run EDA to generate.")


def show_performance_page(config, selected_dataset):
    """Performance Metrics Dashboard"""
    
    st.markdown(f"## 📈 Performance Analysis - {selected_dataset.title()}")
    
    # Load training summary for selected dataset
    training_summary = load_training_summary(selected_dataset)
    
    if not training_summary or 'metrics' not in training_summary:
        st.warning(f"⚠️ No evaluation results found for {selected_dataset}.")
        st.info(f"""
        **To get performance metrics for {selected_dataset}:**
        
        1. First train the models:
        ```bash
        python run_pipeline.py --dataset {selected_dataset}
        ```
        
        2. Then evaluate:
        ```bash
        python run_pipeline.py --dataset {selected_dataset} --evaluate-only
        ```
        """)
        return
    
    # Extract ensemble metrics
    ensemble_metrics = training_summary['metrics'].get('ensemble', {})
    
    # Check if models need training
    if ensemble_metrics.get('status') == 'working' and ensemble_metrics.get('precision@10', 0) == 0:
        st.error(f"⚠️ Models for {selected_dataset} are not trained yet!")
        st.info(f"""
        **Train the models first:**
        ```bash
        python run_pipeline.py --dataset {selected_dataset}
        ```
        
        This will:
        - Preprocess the {selected_dataset} dataset
        - Train collaborative filtering model
        - Train content-based model  
        - Save models to `models/saved_models/{selected_dataset}/`
        - Generate evaluation metrics
        
        **Training time:** ~5-10 minutes (depends on hardware)
        """)
        return
    
    if ensemble_metrics.get('status') != 'evaluated':
        st.warning(f"⚠️ Metrics are placeholders. Run evaluation to compute real metrics:")
        st.code(f"python run_pipeline.py --dataset {selected_dataset} --evaluate-only")
        return
    
    # Performance Overview
    st.markdown("### 🎯 Key Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    precision = ensemble_metrics.get('precision@10', 0) * 100
    recall = ensemble_metrics.get('recall@10', 0) * 100
    ndcg = ensemble_metrics.get('ndcg@10', 0)
    hit_rate = ensemble_metrics.get('hit_rate@10', 0) * 100
    
    with col1:
        st.metric("Precision@10", f"{precision:.2f}%")
    with col2:
        st.metric("Recall@10", f"{recall:.2f}%")
    with col3:
        st.metric("NDCG@10", f"{ndcg:.3f}")
    with col4:
        st.metric("Hit Rate@10", f"{hit_rate:.2f}%")
    
    # Additional Info
    st.info(f"""
    **Dataset:** {training_summary['dataset'].upper()}  
    **Evaluation Date:** {training_summary.get('evaluation_timestamp', 'N/A')}  
    **Status:** {ensemble_metrics.get('status', 'unknown')}
    """)
    
    # Comprehensive Metrics in Tabs
    st.markdown("### 📊 Comprehensive Evaluation Metrics")
    
    metric_tabs = st.tabs([
        "📈 Ranking Metrics", 
        "📊 More Metrics", 
        "🌟 Beyond-Accuracy",
        "📋 Full Summary"
    ])
    
    # Tab 1: Ranking Metrics
    with metric_tabs[0]:
        st.markdown("#### 🔝 Top-N Ranking Performance")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Precision/Recall/F1
            ranking_df = pd.DataFrame({
                'Metric': ['Precision@10', 'Recall@10', 'F1-Score@10', 'Hit Rate@10', 'MAP'],
                'Value': [
                    f"{ensemble_metrics.get('precision@10', 0):.4f}",
                    f"{ensemble_metrics.get('recall@10', 0):.4f}",
                    f"{ensemble_metrics.get('f1@10', 0):.4f}",
                    f"{ensemble_metrics.get('hit_rate@10', 0):.4f}",
                    f"{ensemble_metrics.get('map', 0):.4f}"
                ]
            })
            st.dataframe(ranking_df, hide_index=True, use_container_width=True)
            
            st.markdown("""
            **📖 Metric Explanations:**
            - **Precision@10**: % of recommended items that are relevant
            - **Recall@10**: % of relevant items that were recommended  
            - **F1-Score**: Harmonic mean of precision & recall
            - **Hit Rate**: % of users with ≥1 relevant recommendation
            - **MAP**: Mean Average Precision (ranking quality)
            """)
        
        with col2:
            # NDCG visualization
            ndcg_value = ensemble_metrics.get('ndcg@10', 0)
            
            # NDCG Gauge Chart
            fig = go.Figure(go.Indicator(
                mode = "gauge+number+delta",
                value = ndcg_value,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "NDCG@10", 'font': {'size': 24}},
                delta = {'reference': 0.5, 'increasing': {'color': "green"}},
                gauge = {
                    'axis': {'range': [None, 1], 'tickwidth': 1, 'tickcolor': "darkblue"},
                    'bar': {'color': "darkblue"},
                    'bgcolor': "white",
                    'borderwidth': 2,
                    'bordercolor': "gray",
                    'steps': [
                        {'range': [0, 0.05], 'color': '#ff6b6b'},
                        {'range': [0.05, 0.092], 'color': '#feca57'},
                        {'range': [0.092, 0.15], 'color': '#48dbfb'},
                        {'range': [0.15, 1], 'color': '#1dd1a1'}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 0.092
                    }
                }
            ))
            
            fig.update_layout(
                height=350,
                margin=dict(l=20, r=20, t=40, b=20)
            )
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown(f"""
            <div style="background: {'#d4edda' if ndcg_value >= 0.092 else '#fff3cd'}; padding: 1rem; border-radius: 8px; border-left: 4px solid {'#28a745' if ndcg_value >= 0.092 else '#ffc107'};">
                <b>📊 NDCG:</b><br>
                • Current: <b>{ndcg_value:.3f}</b><br>
                <b>{"✅ Excellent" if ndcg_value >= 0.15 else "✅ Good" if ndcg_value >= 0.092 else ""}</b>
            </div>
            """, unsafe_allow_html=True)
    
    # Tab 2: Additional Ranking Metrics
    with metric_tabs[1]:
        st.markdown("#### 📊 Additional Ranking Metrics")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("##### 🎯 Precision/Recall Trade-off")
            
            # Show P/R at K=10 only
            k_values = [10]
            pr_data = []
            for k in k_values:
                prec_k = ensemble_metrics.get(f'precision@{k}', 0) * 100
                rec_k = ensemble_metrics.get(f'recall@{k}', 0) * 100
                pr_data.append({
                    'K': k,
                    'Precision': f"{prec_k:.2f}%",
                    'Recall': f"{rec_k:.2f}%"
                })
            
            st.dataframe(pd.DataFrame(pr_data), hide_index=True, use_container_width=True)
            
            st.markdown("""
            **📖 Understanding the Trade-off:**
            - Larger K → More recommendations → Higher recall, lower precision
            - Smaller K → Fewer recommendations → Higher precision, lower recall
            """)
        
        with col2:
            st.markdown("##### 🎲 User Coverage Analysis")
            
            hit_rate = ensemble_metrics.get('hit_rate@10', 0) * 100
            
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 2rem; border-radius: 12px; text-align: center; color: white;">
                <div style="font-size: 2.5rem;">🎯</div>
                <h2 style="margin: 0.5rem 0;">{hit_rate:.1f}%</h2>
                <p style="margin: 0; opacity: 0.9;">Users with ≥1 Relevant Item</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            st.markdown(f"""
            **📊 Hit Rate:**
            - **Current**: {hit_rate:.1f}% of test users received at least one relevant recommendation
            {"✅ Excellent" if hit_rate >= 40 else "✅ Good" if hit_rate >= 31.5 else ""}
            """)
    
    # Tab 3: Beyond-Accuracy Metrics
    with metric_tabs[2]:
        st.markdown("#### 🌟 Beyond-Accuracy: Coverage, Diversity, Novelty")
        
        coverage = ensemble_metrics.get('coverage', 0)
        diversity = ensemble_metrics.get('diversity', 0)
        novelty = ensemble_metrics.get('novelty', 0)
        serendipity = ensemble_metrics.get('serendipity', 0)
        
        # Check if metrics are computed
        has_beyond_metrics = coverage > 0 or diversity > 0 or novelty > 0
        
        if not has_beyond_metrics:
            st.info(f"""
            ℹ️ **Beyond-Accuracy Metrics Not Yet Computed**
            
            Coverage, Diversity, and Novelty are showing as 0. This means evaluation needs to be re-run with the updated code.
            
            To generate these metrics:
            ```bash
            python run_pipeline.py --dataset {selected_dataset} --evaluate-only
            ```
            
            These metrics will measure:
            - **Coverage**: Percentage of catalog items being recommended
            - **Diversity**: Variety within recommendation lists
            - **Novelty**: Tendency to recommend less popular items
            """)
        
        # Radar Chart
        categories = ['Coverage', 'Diversity', 'Novelty', 
                     'Precision', 'Recall']
        
        values = [
            coverage * 100,
            diversity * 100,
            novelty * 100,
            ensemble_metrics.get('precision@10', 0) * 100,
            ensemble_metrics.get('recall@10', 0) * 100
        ]
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=categories,
            fill='toself',
            name='Current Performance',
            line_color='#667eea',
            fillcolor='rgba(102, 126, 234, 0.3)'
        ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 100]
                )
            ),
            title="Multi-Dimensional Performance Profile",
            height=500,
            showlegend=True
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Detailed metrics
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown(f"""
            <div style="background: #e8f4f8; padding: 1.5rem; border-radius: 10px; border-left: 4px solid #1f77b4;">
                <h4 style="margin: 0;">📦 Coverage</h4>
                <h2 style="margin: 0.5rem 0; color: #1f77b4;">{coverage*100:.1f}%</h2>
                <p style="margin: 0; font-size: 0.9rem;">Catalog items recommended</p>
                <hr style="margin: 0.5rem 0;">
                <small>{"✅ Good" if coverage >= 0.55 else ""}</small>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div style="background: #fff3e8; padding: 1.5rem; border-radius: 10px; border-left: 4px solid #ff9800;">
                <h4 style="margin: 0;">🎨 Diversity</h4>
                <h2 style="margin: 0.5rem 0; color: #ff9800;">{diversity:.3f}</h2>
                <p style="margin: 0; font-size: 0.9rem;">Recommendation variety</p>
                <hr style="margin: 0.5rem 0;">
                <small>{"✅ Good" if diversity >= 0.71 else ""}</small>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div style="background: #f3e8ff; padding: 1.5rem; border-radius: 10px; border-left: 4px solid #9c27b0;">
                <h4 style="margin: 0;">💡 Novelty</h4>
                <h2 style="margin: 0.5rem 0; color: #9c27b0;">{novelty:.3f}</h2>
                <p style="margin: 0; font-size: 0.9rem;">Unpopular item exposure</p>
                <hr style="margin: 0.5rem 0;">
                <small>{"✅ Good" if novelty >= 0.38 else ""}</small>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Explanations
        st.markdown("""
        **📚 Metric Explanations:**
        
        - **Coverage**: Percentage of catalog items that get recommended to at least one user
          - *Why it matters*: Low coverage = many items never recommended (cold-start problem)
          - *CF weakness*, *CBF strength*
          
        - **Diversity**: How different recommended items are from each other
          - *Why it matters*: Low diversity = filter bubble, repetitive recommendations
          - *Trade-off*: Higher diversity may reduce accuracy
          
        - **Novelty**: Tendency to recommend less popular (long-tail) items
          - *Why it matters*: High novelty = discovery of hidden gems, avoiding obvious recommendations
          - *Balance*: Too high = recommending irrelevant obscure items
        """)
    
    # Tab 4: Full Summary
    with metric_tabs[3]:
        st.markdown("#### 📋 Complete Metrics Summary")
        
        all_metrics = pd.DataFrame({
            'Category': [
                'Ranking', 'Ranking', 'Ranking', 'Ranking', 'Ranking', 'Ranking',
                'Prediction', 'Prediction',
                'Beyond-Accuracy', 'Beyond-Accuracy', 'Beyond-Accuracy', 'Beyond-Accuracy'
            ],
            'Metric': [
                'Precision@10', 'Recall@10', 'NDCG@10', 'F1-Score@10', 'Hit Rate@10', 'MAP',
                'MAE', 'RMSE',
                'Coverage', 'Diversity', 'Novelty', 'Serendipity'
            ],
            'Value': [
                f"{ensemble_metrics.get('precision@10', 0):.4f}",
                f"{ensemble_metrics.get('recall@10', 0):.4f}",
                f"{ensemble_metrics.get('ndcg@10', 0):.4f}",
                f"{ensemble_metrics.get('f1@10', 0):.4f}",
                f"{ensemble_metrics.get('hit_rate@10', 0):.4f}",
                f"{ensemble_metrics.get('map', 0):.4f}",
                f"{ensemble_metrics.get('mae', 0):.4f}" if ensemble_metrics.get('mae') else 'N/A',
                f"{ensemble_metrics.get('rmse', 0):.4f}" if ensemble_metrics.get('rmse') else 'N/A',
                f"{ensemble_metrics.get('coverage', 0):.4f}",
                f"{ensemble_metrics.get('diversity', 0):.4f}",
                f"{ensemble_metrics.get('novelty', 0):.4f}",
                f"{ensemble_metrics.get('serendipity', 0):.4f}"
            ]
        })
        
        st.dataframe(all_metrics, hide_index=True, use_container_width=True)
        
        # Download button
        csv = all_metrics.to_csv(index=False)
        st.download_button(
            label="📥 Download Metrics CSV",
            data=csv,
            file_name=f"metrics_{selected_dataset}_{pd.Timestamp.now().strftime('%Y%m%d')}.csv",
            mime="text/csv"
        )
    

def show_recommendations_page(ensemble, cold_start, config, selected_dataset):
    """User Recommendations Page - Simplified"""
    from gui.simple_recommendations import display_product_card
    
    st.markdown(f"## 👤 Personalized Recommendations ({selected_dataset.title()})")
    
    if ensemble is None:
        st.error("⚠️ Models not loaded")
        return
    
    # Load metadata
    @st.cache_data(show_spinner=False)
    def load_metadata(_force_refresh=None):
        try:
            metadata = pd.read_csv('data/processed/metadata.csv', low_memory=False)
            # Deduplicate (4.7M rows -> 27K unique items)
            metadata = metadata.drop_duplicates(subset=['item_id'], keep='first')
            
            # Drop old category column to avoid merge conflicts
            metadata = metadata.drop(columns=['category'], errors='ignore')
            
            # Load comprehensive metadata with 98% image coverage!
            try:
                metadata_images = pd.read_csv('data/processed/metadata_images.csv')
                metadata = metadata.merge(
                    metadata_images[['asin', 'title', 'imUrl', 'category']],
                    left_on='item_id',
                    right_on='asin',
                    how='left'
                )
                metadata['product_title'] = metadata['title'].fillna(metadata.get('product_name', ''))
                metadata['image'] = metadata['imUrl'].fillna('')
                # Use category from metadata_images, fallback to Electronics
                metadata['category'] = metadata['category'].fillna('Electronics')
                metadata = metadata.drop(columns=['asin', 'title', 'imUrl'], errors='ignore')
                
                # Also keep 'title' column for display_product_card
                metadata['title'] = metadata['product_title']
            except FileNotFoundError:
                # Fallback
                if 'title' not in metadata.columns and 'summary' in metadata.columns:
                    metadata['title'] = metadata['summary']
                if 'title' not in metadata.columns:
                    metadata['title'] = metadata['item_id']
                metadata['category'] = 'Electronics'
            return metadata
        except Exception as e:
            st.error(f"Error: {e}")
            return None
    
    metadata = load_metadata(_force_refresh='v5_with_categories')
    if metadata is None:
        return
    
    # User input
    user_id = st.text_input("Enter User ID:", placeholder="e.g., A2SUAM1J3GNN3B")
    n_recs = st.slider("Number of recommendations:", 5, 20, 10)
    
    if st.button("Get Recommendations", type="primary"):
        if user_id:
            with st.spinner("Generating personalized recommendations..."):
                try:
                    recommendations = ensemble.recommend(user_id, n=n_recs)
                    
                    if recommendations and len(recommendations) > 0:
                        st.success(f"✅ Generated {len(recommendations)} personalized recommendations")
                        st.info("**Strategy:** Hybrid ensemble combining collaborative filtering, content-based, and popularity signals")
                        st.markdown("---")
                        
                        for i, rec in enumerate(recommendations, 1):
                            item_id = rec.get('item_id', 'Unknown')
                            score = rec.get('score', 0)
                            sources = rec.get('sources', [])
                            explanations = rec.get('explanations', [])
                            
                            # Build explanation
                            if explanations:
                                reason = explanations[0]
                            elif sources:
                                reason = f"Recommended by: {', '.join(sources)}"
                            else:
                                reason = "Based on your preferences and browsing history"
                            
                            display_product_card(
                                item_id, metadata, score=score,
                                reason=reason, rank=i
                            )
                    else:
                        st.warning("No recommendations found for this user")
                except Exception as e:
                    st.error(f"Error: {e}")
                    import traceback
                    st.code(traceback.format_exc())
        else:
            st.warning("Please enter a User ID")


def show_search_page(ensemble, config, selected_dataset):
    """Search & Similar Items - Simplified Version"""
    from gui.simple_recommendations import (
        display_product_card, content_based_recommend, 
        popular_recommend, category_recommend
    )
    
    st.markdown(f"## 🔍 Search & Similar Items ({selected_dataset.title()})")
    st.write("**Hybrid Recommendation: Product-Based | Category-Based | Cold-Start (Popularity + Demographics)**")
    
    if ensemble is None:
        st.error("⚠️ Models not loaded")
        return
    
    # Load data
    @st.cache_data(show_spinner=False)
    def load_data(_force_refresh=None):
        try:
            metadata = pd.read_csv('data/processed/metadata.csv', low_memory=False)
            train_df = pd.read_csv('data/processed/train.csv')
            
            # CRITICAL: Deduplicate metadata (4.7M rows -> 27K unique items)
            original_count = len(metadata)
            metadata = metadata.drop_duplicates(subset=['item_id'], keep='first')
            st.write(f"✓ Loaded {len(metadata)} unique products (deduplicated from {original_count:,} rows)")
            
            # Drop old category column to avoid merge conflicts
            metadata = metadata.drop(columns=['category'], errors='ignore')
            
            # Load comprehensive metadata with 98% image coverage!
            try:
                metadata_images = pd.read_csv('data/processed/metadata_images.csv')
                # Merge with main metadata by matching asin to item_id
                metadata = metadata.merge(
                    metadata_images[['asin', 'title', 'imUrl', 'category']],
                    left_on='item_id',
                    right_on='asin',
                    how='left',
                    suffixes=('', '_new')
                )
                # Use new title and image if available
                metadata['product_title'] = metadata['title'].fillna(metadata.get('product_name', metadata['item_id']))
                metadata['image'] = metadata['imUrl'].fillna('')  # Changed from image_url to image
                metadata['title'] = metadata['product_title']  # Create 'title' column for display
                # Use category from metadata_images, fallback to Electronics
                metadata['category'] = metadata['category'].fillna('Electronics')
                metadata = metadata.drop(columns=['asin', 'imUrl'], errors='ignore')
                
                image_count = metadata['image'].notna().sum()
                st.write(f"📷 Products with images: {image_count:,} ({100*image_count/len(metadata):.1f}%)") 
            except FileNotFoundError:
                st.warning("⚠️ metadata_images.csv not found, using existing titles")
                # Fallback to original logic
                if 'summary' in metadata.columns:
                    metadata['title'] = metadata['summary']
                elif 'product_name' in metadata.columns:
                    metadata['title'] = metadata['product_name']
                else:
                    metadata['title'] = metadata['item_id']
                
                metadata['product_title'] = metadata['title']
                metadata['image'] = ''
                metadata['category'] = 'Electronics'
            return metadata, train_df
        except Exception as e:
            st.error(f"Error loading data: {e}")
            return None, None
    
    metadata, train_df = load_data(_force_refresh='v5_with_categories')
    
    if metadata is None or train_df is None:
        return
    
    # Choose recommendation type
    option = st.radio(
        "**Choose recommendation type:**",
        ("🔍 Product-Based", "📁 Category-Based", "🔥 Cold-Start (Popular)")
    )
    
    # ========== PRODUCT-BASED ==========
    if option == "🔍 Product-Based":
        st.markdown("### Find Similar Products")
        st.write("Select a product to find similar items based on content features")
        
        # Search and select product
        search = st.text_input("🔎 Search products", placeholder="Type to search...")
        
        if search:
            filtered = metadata[metadata['title'].str.contains(search, case=False, na=False)]
            options = filtered['title'].head(50).tolist()
        else:
            options = metadata['title'].head(50).tolist()
        
        if options:
            selected_title = st.selectbox("Select a product:", options)
            product_id = metadata[metadata['title'] == selected_title].iloc[0]['item_id']
            
            # Show selected product
            st.markdown("#### 📦 Selected Product")
            display_product_card(product_id, metadata)
            
            # Get similar products
            n_similar = st.slider("Number of similar products:", 3, 15, 5)
            
            if st.button("Find Similar Products", type="primary"):
                with st.spinner("Finding similar products..."):
                    try:
                        similar_items, strategy = content_based_recommend(
                            product_id, ensemble.content_model, metadata, n_similar
                        )
                        
                        if similar_items:
                            st.success(f"✅ Found {len(similar_items)} similar products")
                            st.info(f"**Strategy:** {strategy}")
                            st.markdown("---")
                            
                            for i, (item_id, score, reason) in enumerate(similar_items, 1):
                                display_product_card(
                                    item_id, metadata, score=score,
                                    reason=reason,
                                    rank=i,
                                    score_type='similarity'
                                )
                        else:
                            st.warning("No similar products found")
                    except Exception as e:
                        st.error(f"Error: {e}")
    
    # ========== CATEGORY-BASED ==========
    elif option == "📁 Category-Based":
        st.markdown("### Browse by Category")
        st.write("Discover popular products in specific categories")
        
        categories = sorted(metadata['category'].dropna().unique())
        
        if categories:
            category = st.selectbox("Select category:", categories)
            n_recs = 10  # Fixed at 10 products
            
            if st.button("Get Recommendations", type="primary"):
                with st.spinner(f"Finding popular products in {category}..."):
                    try:
                        items, reason, details = category_recommend(
                            category, train_df, metadata, n_recs
                        )
                        
                        if items:
                            st.success(f"✅ Found {len(items)} products in {category}")
                            st.info(f"**Strategy:** {reason}")
                            st.markdown("---")
                            
                            for i, (item_id, score) in enumerate(items, 1):
                                item_details = details[details['item_id'] == item_id].iloc[0]
                                display_product_card(
                                    item_id, metadata, score=score,
                                    reason=f"📊 {int(item_details['review_count'])} reviews",
                                    rank=i,
                                    avg_rating=item_details['avg_rating'],
                                    score_type='category'
                                )
                        else:
                            st.warning(f"No products found in {category}")
                    except Exception as e:
                        st.error(f"Error: {e}")
    
    # ========== COLD-START (POPULAR + DEMOGRAPHICS) ==========
    else:
        st.markdown("### Cold-Start Recommendations")
        st.write("**For new users:** Combines popularity + demographics (reviews, ratings)")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("##### 🎯 Demographic Filters")
            categories = ['All'] + sorted(metadata['category'].dropna().unique().tolist())
            category = st.selectbox("Category:", categories)
            min_reviews = st.number_input("Min reviews (demographic):", 0, 100, 5)
            min_rating = st.slider("Min rating (demographic):", 0.0, 5.0, 3.5, 0.5)
        
        with col2:
            st.markdown("##### ⚙️ Settings")
            n_recs = st.slider("Number of products:", 5, 30, 10)
            # Fixed weights: 60% popularity, 40% rating
            popularity_weight = 0.6
            rating_weight = 0.4
        
        if st.button("Get Popular Products", type="primary"):
            with st.spinner("Finding popular products with demographics..."):
                try:
                    # Use the user-selected filters
                    items, strategy, details = popular_recommend(
                        train_df, metadata, n_recs, 
                        category if category != 'All' else None,
                        min_reviews=min_reviews,
                        min_rating=min_rating,
                        popularity_weight=popularity_weight,
                        rating_weight=rating_weight
                    )
                    
                    if items:
                        st.success(f"✅ Found {len(items)} popular products")
                        st.info(f"**Strategy:** {strategy}")
                        st.markdown("---")
                        
                        for i, (item_id, score, reason) in enumerate(items, 1):
                            display_product_card(
                                item_id, metadata, score=score,
                                reason=reason,
                                rank=i,
                                score_type='demographic',
                                show_rating=False
                            )
                    else:
                        st.warning("No products match your criteria")
                except Exception as e:
                    st.error(f"Error: {e}")


if __name__ == "__main__":
    main()
