"""
Streamlit app for exploratory data analysis of the Iris dataset.
This app allows users to explore the Iris dataset with visualizations and statistics.
"""

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Set page configuration for better UI
st.set_page_config(page_title="Iris EDA", layout="wide")

# Set style for better-looking plots
sns.set_style("darkgrid")

# ============================================================================
# Load Data
# ============================================================================
@st.cache_data
def load_data():
    """Load the Iris dataset from scikit-learn."""
    iris = load_iris()
    iris_df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    iris_df["Species"] = iris.target_names[iris.target]
    return iris_df


# Load the dataset
iris_data = load_data()

# ============================================================================
# App Title and Description
# ============================================================================
st.title("🌸 Iris Dataset Exploratory Data Analysis")
st.write("Explore the Iris dataset with interactive visualizations and statistics.")

# ============================================================================
# Section 1: Display Data
# ============================================================================
st.header("1. Dataset Overview")

# Display first few rows
st.subheader("First 10 Rows")
st.dataframe(iris_data.head(10), use_container_width=True)

# Display dataset info
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Number of Rows", len(iris_data))
with col2:
    st.metric("Number of Columns", len(iris_data.columns))
with col3:
    st.metric("Species Count", iris_data["Species"].nunique())

# ============================================================================
# Section 2: Summary Statistics
# ============================================================================
st.header("2. Summary Statistics")
st.subheader("Descriptive Statistics for Numeric Columns")
st.dataframe(iris_data.describe(), use_container_width=True)

# ============================================================================
# Section 3: Column Selection and Visualization
# ============================================================================
st.header("3. Interactive Visualizations")

# Get numeric columns
numeric_columns = iris_data.select_dtypes(include=["float64", "int64"]).columns.tolist()

# Create two columns for better layout
col_select1, col_select2 = st.columns(2)

# Select columns for visualization
with col_select1:
    selected_column_histogram = st.selectbox(
        "Select a column for Histogram",
        numeric_columns,
        key="histogram_select",
        help="Choose a numeric column to visualize its distribution"
    )

with col_select2:
    selected_column_scatter_x = st.selectbox(
        "Select X-axis column for Scatter Plot",
        numeric_columns,
        key="scatter_x_select",
        help="Choose a numeric column for the X-axis"
    )

selected_column_scatter_y = st.selectbox(
    "Select Y-axis column for Scatter Plot",
    numeric_columns,
    key="scatter_y_select",
    help="Choose a numeric column for the Y-axis"
)

# ============================================================================
# Histogram Visualization
# ============================================================================
st.subheader(f"Histogram: {selected_column_histogram}")

fig_histogram, ax_histogram = plt.subplots(figsize=(10, 5))
ax_histogram.hist(
    iris_data[selected_column_histogram],
    bins=20,
    color="skyblue",
    edgecolor="black",
    alpha=0.7
)
ax_histogram.set_xlabel(selected_column_histogram, fontsize=12)
ax_histogram.set_ylabel("Frequency", fontsize=12)
ax_histogram.set_title(f"Distribution of {selected_column_histogram}", fontsize=14, fontweight="bold")
ax_histogram.grid(axis="y", alpha=0.3)

st.pyplot(fig_histogram)

# ============================================================================
# Scatter Plot Visualization
# ============================================================================
st.subheader(f"Scatter Plot: {selected_column_scatter_x} vs {selected_column_scatter_y}")

fig_scatter, ax_scatter = plt.subplots(figsize=(10, 5))

# Create scatter plot with species as different colors
for species in iris_data["Species"].unique():
    species_data = iris_data[iris_data["Species"] == species]
    ax_scatter.scatter(
        species_data[selected_column_scatter_x],
        species_data[selected_column_scatter_y],
        label=species,
        alpha=0.7,
        s=100
    )

ax_scatter.set_xlabel(selected_column_scatter_x, fontsize=12)
ax_scatter.set_ylabel(selected_column_scatter_y, fontsize=12)
ax_scatter.set_title(
    f"{selected_column_scatter_x} vs {selected_column_scatter_y}",
    fontsize=14,
    fontweight="bold"
)
ax_scatter.legend(title="Species", loc="best")
ax_scatter.grid(alpha=0.3)

st.pyplot(fig_scatter)

# ============================================================================
# Section 4: Additional Insights
# ============================================================================
st.header("4. Additional Insights")

col_insight1, col_insight2 = st.columns(2)

with col_insight1:
    st.subheader("Species Distribution")
    species_counts = iris_data["Species"].value_counts()
    fig_species, ax_species = plt.subplots(figsize=(8, 5))
    ax_species.bar(species_counts.index, species_counts.values, color=["#FF6B6B", "#4ECDC4", "#45B7D1"])
    ax_species.set_xlabel("Species", fontsize=12)
    ax_species.set_ylabel("Count", fontsize=12)
    ax_species.set_title("Distribution of Species", fontsize=14, fontweight="bold")
    ax_species.grid(axis="y", alpha=0.3)
    st.pyplot(fig_species)

with col_insight2:
    st.subheader("Correlation Matrix")
    # Calculate correlation for numeric columns
    correlation_matrix = iris_data[numeric_columns].corr()
    fig_corr, ax_corr = plt.subplots(figsize=(8, 6))
    sns.heatmap(correlation_matrix, annot=True, fmt=".2f", cmap="coolwarm", ax=ax_corr, cbar_kws={"label": "Correlation"})
    ax_corr.set_title("Correlation Between Numeric Features", fontsize=14, fontweight="bold")
    st.pyplot(fig_corr)

# ============================================================================
# Footer
# ============================================================================
st.divider()
st.caption("This Streamlit app uses the Iris dataset from scikit-learn for exploratory data analysis.")
