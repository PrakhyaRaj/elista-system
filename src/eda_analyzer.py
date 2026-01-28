"""
Exploratory Data Analysis Module for Dual Dataset Support
Generates comprehensive EDA visualizations for both Electronics and Books datasets
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import yaml
import logging
import json
from typing import Dict, Tuple

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EDAAnalyzer:
    """Performs comprehensive EDA for recommendation system datasets"""
    
    def __init__(self, config_path: str = "config/config.yaml", dataset: str = None):
        """Initialize EDA analyzer
        
        Args:
            config_path: Path to configuration file
            dataset: Dataset name ('electronics' or 'books'). If None, uses active_dataset
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.data_config = self.config['data']
        self.dataset_name = dataset or self.data_config.get('active_dataset', 'electronics')
        self.dataset_config = self.data_config['datasets'][self.dataset_name]
        
        logger.info(f"EDA Analyzer initialized for: {self.dataset_name.upper()}")
        
    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load processed data"""
        processed_dir = Path(self.data_config['processed_dir'])
        
        train = pd.read_csv(processed_dir / 'train.csv')
        test = pd.read_csv(processed_dir / 'test.csv')
        metadata = pd.read_csv(processed_dir / 'metadata.csv') if (processed_dir / 'metadata.csv').exists() else None
        
        logger.info(f"Loaded train: {train.shape}, test: {test.shape}")
        
        return train, test, metadata
    
    def calculate_statistics(self, df: pd.DataFrame) -> Dict:
        """Calculate comprehensive dataset statistics"""
        
        n_users = df['user_id'].nunique()
        n_items = df['item_id'].nunique()
        n_interactions = len(df)
        
        # Sparsity
        sparsity = 1 - (n_interactions / (n_users * n_items))
        
        # Interaction distribution
        user_interactions = df['user_id'].value_counts()
        item_interactions = df['item_id'].value_counts()
        
        # Rating distribution
        rating_dist = df['rating'].value_counts().sort_index()
        
        stats = {
            'dataset': self.dataset_name,
            'category': self.dataset_config['category'],
            'n_users': int(n_users),
            'n_items': int(n_items),
            'n_interactions': int(n_interactions),
            'sparsity': float(sparsity * 100),
            'density': float((1 - sparsity) * 100),
            'avg_rating': float(df['rating'].mean()),
            'std_rating': float(df['rating'].std()),
            'user_stats': {
                'mean': float(user_interactions.mean()),
                'median': float(user_interactions.median()),
                'min': int(user_interactions.min()),
                'max': int(user_interactions.max()),
                'std': float(user_interactions.std())
            },
            'item_stats': {
                'mean': float(item_interactions.mean()),
                'median': float(item_interactions.median()),
                'min': int(item_interactions.min()),
                'max': int(item_interactions.max()),
                'std': float(item_interactions.std())
            },
            'rating_distribution': {str(k): int(v) for k, v in rating_dist.items()},
            'expected_metrics': {
                'precision_at_10': self.get_expected_precision(),
                'recall_at_10': self.get_expected_recall(),
                'ndcg_at_10': self.get_expected_ndcg()
            }
        }
        
        return stats
    
    def get_expected_precision(self) -> str:
        """Get expected precision range based on dataset"""
        if self.dataset_name == 'electronics':
            return "20-35%"
        else:
            return "40-55%"
    
    def get_expected_recall(self) -> str:
        """Get expected recall range based on dataset"""
        if self.dataset_name == 'electronics':
            return "10-20%"
        else:
            return "20-30%"
    
    def get_expected_ndcg(self) -> str:
        """Get expected NDCG range based on dataset"""
        if self.dataset_name == 'electronics':
            return "0.40-0.55"
        else:
            return "0.55-0.70"
    
    def create_visualizations(self, df: pd.DataFrame, output_dir: str = "results"):
        """Create comprehensive visualizations"""
        
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        logger.info("Creating visualizations...")
        
        # 1. Interaction Distribution
        self._plot_interaction_distribution(df, output_path)
        
        # 2. Rating Distribution
        self._plot_rating_distribution(df, output_path)
        
        # 3. Sparsity Heatmap
        self._plot_sparsity_pattern(df, output_path)
        
        # 4. User/Item Activity
        self._plot_user_item_activity(df, output_path)
        
        # 5. Cold-start Analysis
        self._plot_cold_start_analysis(df, output_path)
        
        logger.info(f"Visualizations saved to {output_path}")
    
    def _plot_interaction_distribution(self, df: pd.DataFrame, output_path: Path):
        """Plot user and item interaction distributions"""
        
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('User Interaction Distribution', 'Item Interaction Distribution')
        )
        
        user_counts = df['user_id'].value_counts()
        item_counts = df['item_id'].value_counts()
        
        # User distribution
        fig.add_trace(
            go.Histogram(x=user_counts.values, nbinsx=50, name='Users'),
            row=1, col=1
        )
        
        # Item distribution
        fig.add_trace(
            go.Histogram(x=item_counts.values, nbinsx=50, name='Items'),
            row=1, col=2
        )
        
        fig.update_xaxes(title_text="Number of Interactions", row=1, col=1)
        fig.update_xaxes(title_text="Number of Interactions", row=1, col=2)
        fig.update_yaxes(title_text="Frequency", row=1, col=1)
        fig.update_yaxes(title_text="Frequency", row=1, col=2)
        
        fig.update_layout(
            title_text=f"{self.dataset_config['category']} Dataset - Interaction Distributions",
            showlegend=False,
            height=400
        )
        
        fig.write_html(output_path / f"interaction_dist_{self.dataset_name}.html")
        
    def _plot_rating_distribution(self, df: pd.DataFrame, output_path: Path):
        """Plot rating distribution"""
        
        rating_counts = df['rating'].value_counts().sort_index()
        
        fig = go.Figure(data=[
            go.Bar(
                x=rating_counts.index,
                y=rating_counts.values,
                marker_color='steelblue'
            )
        ])
        
        fig.update_layout(
            title=f"{self.dataset_config['category']} - Rating Distribution",
            xaxis_title="Rating",
            yaxis_title="Count",
            height=400
        )
        
        fig.write_html(output_path / f"rating_dist_{self.dataset_name}.html")
    
    def _plot_sparsity_pattern(self, df: pd.DataFrame, output_path: Path):
        """Visualize sparsity pattern"""
        
        # Sample for visualization (too large otherwise)
        sample_users = df['user_id'].unique()[:100]
        sample_items = df['item_id'].unique()[:100]
        
        df_sample = df[df['user_id'].isin(sample_users) & df['item_id'].isin(sample_items)]
        
        pivot = df_sample.pivot_table(
            index='user_id',
            columns='item_id',
            values='rating',
            fill_value=0
        )
        
        fig = px.imshow(
            pivot.values,
            labels=dict(x="Items (sample)", y="Users (sample)", color="Rating"),
            color_continuous_scale='Blues',
            title=f"{self.dataset_config['category']} - Sparsity Pattern (100x100 sample)"
        )
        
        fig.update_layout(height=500)
        fig.write_html(output_path / f"sparsity_{self.dataset_name}.html")
    
    def _plot_user_item_activity(self, df: pd.DataFrame, output_path: Path):
        """Plot user and item activity metrics"""
        
        user_counts = df['user_id'].value_counts()
        item_counts = df['item_id'].value_counts()
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=(
                'Top 20 Active Users',
                'Top 20 Popular Items',
                'User Activity Percentiles',
                'Item Popularity Percentiles'
            )
        )
        
        # Top users
        top_users = user_counts.head(20)
        fig.add_trace(
            go.Bar(x=list(range(20)), y=top_users.values, name='Top Users'),
            row=1, col=1
        )
        
        # Top items
        top_items = item_counts.head(20)
        fig.add_trace(
            go.Bar(x=list(range(20)), y=top_items.values, name='Top Items'),
            row=1, col=2
        )
        
        # User percentiles
        user_percentiles = [25, 50, 75, 90, 95, 99]
        user_values = [np.percentile(user_counts.values, p) for p in user_percentiles]
        fig.add_trace(
            go.Bar(x=[f"{p}%" for p in user_percentiles], y=user_values, name='User Percentiles'),
            row=2, col=1
        )
        
        # Item percentiles
        item_values = [np.percentile(item_counts.values, p) for p in user_percentiles]
        fig.add_trace(
            go.Bar(x=[f"{p}%" for p in user_percentiles], y=item_values, name='Item Percentiles'),
            row=2, col=2
        )
        
        fig.update_layout(
            title_text=f"{self.dataset_config['category']} - Activity Analysis",
            showlegend=False,
            height=700
        )
        
        fig.write_html(output_path / f"activity_{self.dataset_name}.html")
    
    def _plot_cold_start_analysis(self, df: pd.DataFrame, output_path: Path):
        """Analyze cold-start scenarios"""
        
        user_counts = df['user_id'].value_counts()
        item_counts = df['item_id'].value_counts()
        
        # Define cold-start thresholds
        thresholds = [1, 3, 5, 10, 20]
        
        cold_start_users = []
        cold_start_items = []
        
        for t in thresholds:
            cold_start_users.append(len(user_counts[user_counts <= t]))
            cold_start_items.append(len(item_counts[item_counts <= t]))
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=thresholds,
            y=cold_start_users,
            mode='lines+markers',
            name='Cold-Start Users',
            line=dict(width=3)
        ))
        
        fig.add_trace(go.Scatter(
            x=thresholds,
            y=cold_start_items,
            mode='lines+markers',
            name='Cold-Start Items',
            line=dict(width=3)
        ))
        
        fig.update_layout(
            title=f"{self.dataset_config['category']} - Cold-Start Analysis",
            xaxis_title="Interaction Threshold",
            yaxis_title="Number of Users/Items",
            height=400
        )
        
        fig.write_html(output_path / f"cold_start_{self.dataset_name}.html")
    
    def run_full_analysis(self):
        """Run complete EDA pipeline"""
        
        logger.info("=" * 60)
        logger.info(f"Running EDA for {self.dataset_config['category']}")
        logger.info("=" * 60)
        
        # Load data
        train, test, metadata = self.load_data()
        
        # Combine for overall statistics
        df_full = pd.concat([train, test], ignore_index=True)
        
        # Calculate statistics
        stats = self.calculate_statistics(df_full)
        
        # Save statistics
        output_path = Path("results")
        output_path.mkdir(exist_ok=True)
        
        with open(output_path / f"eda_stats_{self.dataset_name}.json", 'w') as f:
            json.dump(stats, f, indent=2)
        
        logger.info(f"\nDataset Statistics:")
        logger.info(f"  Users: {stats['n_users']:,}")
        logger.info(f"  Items: {stats['n_items']:,}")
        logger.info(f"  Interactions: {stats['n_interactions']:,}")
        logger.info(f"  Sparsity: {stats['sparsity']:.2f}%")
        logger.info(f"  Avg Rating: {stats['avg_rating']:.2f}")
        
        # Create visualizations
        self.create_visualizations(df_full)
        
        logger.info("\n✅ EDA Complete!")
        logger.info(f"Results saved to: {output_path}")
        
        return stats


def compare_datasets():
    """Compare statistics between Electronics and Books datasets"""
    
    logger.info("\n" + "=" * 60)
    logger.info("DATASET COMPARISON")
    logger.info("=" * 60)
    
    results = {}
    
    for dataset in ['electronics', 'books']:
        try:
            analyzer = EDAAnalyzer(dataset=dataset)
            stats = analyzer.run_full_analysis()
            results[dataset] = stats
        except Exception as e:
            logger.error(f"Error analyzing {dataset}: {e}")
    
    # Create comparison table
    if len(results) == 2:
        comparison = {
            'Metric': [],
            'Electronics': [],
            'Books': [],
            'Difference': []
        }
        
        metrics = [
            ('Users', 'n_users'),
            ('Items', 'n_items'),
            ('Interactions', 'n_interactions'),
            ('Sparsity (%)', 'sparsity'),
            ('Avg Rating', 'avg_rating')
        ]
        
        for label, key in metrics:
            comparison['Metric'].append(label)
            elec_val = results['electronics'][key]
            books_val = results['books'][key]
            comparison['Electronics'].append(elec_val)
            comparison['Books'].append(books_val)
            
            if isinstance(elec_val, (int, float)) and isinstance(books_val, (int, float)):
                diff = books_val - elec_val
                comparison['Difference'].append(f"{diff:+.2f}" if 'Sparsity' in label or 'Rating' in label else f"{diff:+,}")
            else:
                comparison['Difference'].append('N/A')
        
        df_comparison = pd.DataFrame(comparison)
        
        output_path = Path("results")
        df_comparison.to_csv(output_path / "dataset_comparison.csv", index=False)
        
        logger.info("\nComparison Summary:")
        logger.info(df_comparison.to_string(index=False))
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Run EDA on dataset')
    parser.add_argument('--dataset', type=str, choices=['electronics', 'books', 'both'], 
                       default='both', help='Dataset to analyze')
    
    args = parser.parse_args()
    
    if args.dataset == 'both':
        compare_datasets()
    else:
        analyzer = EDAAnalyzer(dataset=args.dataset)
        analyzer.run_full_analysis()
