import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

# TARGET DISTRIBUTION

def target_distribution(df):

    st.subheader("Target Variable Distribution")

    fig, ax = plt.subplots(figsize=(6,4))

    sns.countplot(
        x='Species',
        data=df,
        palette='Set2'
    )

    plt.title("Species Count")

    st.pyplot(fig)

# CORRELATION HEATMAP


def correlation_heatmap(df):

    st.subheader("Correlation Heatmap")

    fig, ax = plt.subplots(figsize=(8,6))

    sns.heatmap(
        df.drop('Species', axis=1).corr(),
        annot=True,
        cmap='coolwarm'
    )

    plt.title("Correlation Matrix")

    st.pyplot(fig)

# HISTOGRAMS


def histograms(df):

    st.subheader("Feature Distributions")

    df.hist(
        figsize=(12,8),
        bins=20,
        color='skyblue',
        edgecolor='black'
    )

    plt.tight_layout()

    st.pyplot(plt)


# BOXPLOTS


def boxplots(df):

    st.subheader("Boxplots")

    features = [
        'SepalLengthCm',
        'SepalWidthCm',
        'PetalLengthCm',
        'PetalWidthCm'
    ]

    for feature in features:

        fig, ax = plt.subplots(figsize=(7,3))

        sns.boxplot(
            x=df[feature],
            color='lightgreen'
        )

        plt.title(f"Boxplot of {feature}")

        st.pyplot(fig)

# PAIRPLOT


def pairplot_visual(df):

    st.subheader("Pairplot Analysis")

    pair_fig = sns.pairplot(
        df,
        hue='Species'
    )

    st.pyplot(pair_fig)

# SCATTERPLOT


def scatter_plot(df):

    st.subheader("Scatterplot Analysis")

    fig, ax = plt.subplots(figsize=(8,5))

    sns.scatterplot(
        x='SepalLengthCm',
        y='PetalLengthCm',
        hue='Species',
        data=df
    )

    plt.title("Sepal Length vs Petal Length")

    st.pyplot(fig)