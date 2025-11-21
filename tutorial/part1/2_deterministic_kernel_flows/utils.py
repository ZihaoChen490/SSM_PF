#!/usr/bin/env python3
"""
Utility functions for Part 1.2 Deterministic Kernel Flows
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional


def get_docs_path(part: str, subpart: str) -> str:
    """
    Get the docs directory path for saving figures.
    
    Args:
        part: Part number (e.g., "1", "2")
        subpart: Subpart letter (e.g., "a", "b", "c")
    
    Returns:
        Path to docs directory
    """
    # Get the project root directory
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(current_dir))))
    
    # Construct docs path
    docs_path = os.path.join(project_root, "docs", "part1", part, subpart)
    
    # Create directory if it doesn't exist
    os.makedirs(docs_path, exist_ok=True)
    
    return docs_path


def save_figure(fig, filename: str, part: str, subpart: str, 
                dpi: int = 300, bbox_inches: str = 'tight') -> str:
    """
    Save figure to docs directory with proper organization.
    
    Args:
        fig: Matplotlib figure object
        filename: Name of the file to save
        part: Part number (e.g., "2")
        subpart: Subpart letter (e.g., "a", "b", "c")
        dpi: Resolution for saving
        bbox_inches: Bounding box setting
    
    Returns:
        Full path to saved file
    """
    docs_path = get_docs_path(part, subpart)
    full_path = os.path.join(docs_path, filename)
    
    fig.savefig(full_path, dpi=dpi, bbox_inches=bbox_inches)
    print(f"Figure saved to: {full_path}")
    
    return full_path


def setup_matplotlib_style():
    """Setup consistent matplotlib style for all plots."""
    plt.style.use('default')
    plt.rcParams.update({
        'figure.figsize': (12, 10),
        'font.size': 12,
        'axes.labelsize': 14,
        'axes.titlesize': 16,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'legend.fontsize': 12,
        'grid.alpha': 0.3,
        'lines.linewidth': 2,
        'lines.markersize': 8
    })


def create_comparison_plot(data_dict: dict, title: str, xlabel: str, ylabel: str,
                          part: str, subpart: str, filename: str) -> str:
    """
    Create a comparison plot and save to docs directory.
    
    Args:
        data_dict: Dictionary with method names as keys and data as values
        title: Plot title
        xlabel: X-axis label
        ylabel: Y-axis label
        part: Part number
        subpart: Subpart letter
        filename: Filename to save
    
    Returns:
        Path to saved file
    """
    setup_matplotlib_style()
    
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    
    colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown']
    
    for i, (method, data) in enumerate(data_dict.items()):
        color = colors[i % len(colors)]
        ax.plot(data, label=method, color=color, linewidth=2)
    
    ax.set_title(title, fontsize=16, pad=20)
    ax.set_xlabel(xlabel, fontsize=14)
    ax.set_ylabel(ylabel, fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=12)
    
    return save_figure(fig, filename, part, subpart)


def create_heatmap_plot(data: np.ndarray, x_labels: list, y_labels: list,
                       title: str, part: str, subpart: str, filename: str) -> str:
    """
    Create a heatmap plot and save to docs directory.
    
    Args:
        data: 2D array for heatmap
        x_labels: X-axis labels
        y_labels: Y-axis labels
        title: Plot title
        part: Part number
        subpart: Subpart letter
        filename: Filename to save
    
    Returns:
        Path to saved file
    """
    setup_matplotlib_style()
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    
    im = ax.imshow(data, cmap='viridis', aspect='auto')
    
    # Set ticks and labels
    ax.set_xticks(range(len(x_labels)))
    ax.set_yticks(range(len(y_labels)))
    ax.set_xticklabels(x_labels)
    ax.set_yticklabels(y_labels)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Value', fontsize=12)
    
    ax.set_title(title, fontsize=16, pad=20)
    ax.set_xlabel('X Parameter', fontsize=14)
    ax.set_ylabel('Y Parameter', fontsize=14)
    
    return save_figure(fig, filename, part, subpart)


if __name__ == "__main__":
    # Test the utility functions
    print("Testing utility functions...")
    
    # Test path creation
    docs_path = get_docs_path("2", "a")
    print(f"Docs path: {docs_path}")
    
    # Test matplotlib style
    setup_matplotlib_style()
    print("Matplotlib style configured")
    
    print("Utility functions test completed!")
